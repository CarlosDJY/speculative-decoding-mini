from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from .config import DecodeConfig
from .schemas import GenerationResult, RoundTrace

LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE = "learned_round_controller_v1"
LearnedRoundControllerModelType = Literal["linear", "mlp"]
LEARNED_ROUND_CONTROLLER_MAX_ABS_GAP = 12.0

LEARNED_ROUND_CONTROLLER_FEATURE_NAMES = [
    "observed_count",
    "proposal_length_cap",
    "remaining_generation_budget",
    "last_gap",
    "mean_gap",
    "min_gap",
    "max_gap",
    "gap_std",
    "gap_span",
    "gap_trend",
    "prev_state_is_start",
    "prev_state_is_after_full_accept",
    "prev_state_is_after_zero_accept",
    "prev_state_is_after_low_accept",
    "prev_state_is_after_partial_accept",
    "prev_state_is_after_single_step",
    "prev_state_is_other",
]


@dataclass(frozen=True)
class LearnedRoundControllerExample:
    observed_count: int
    proposal_length_cap: int
    remaining_generation_budget: int
    previous_round_state_label: str
    prefix_logit_gaps: list[float]
    stop_candidate_utility_ms: float
    continue_candidate_utility_ms: float
    utility_delta_ms: float
    continue_label: bool
    accepted_count_full: int
    proposed_count_full: int
    features: dict[str, float]


@dataclass(frozen=True)
class LearnedRoundControllerArtifact:
    artifact_type: str
    model_type: LearnedRoundControllerModelType
    feature_names: list[str]
    feature_means: list[float]
    feature_stds: list[float]
    threshold: float
    training_summary: dict[str, Any]
    weights: dict[str, Any]

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> LearnedRoundControllerArtifact:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("artifact_type") != LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE:
            raise ValueError(
                "Unsupported learned round controller artifact type: "
                f"{payload.get('artifact_type')!r}"
            )
        return cls(
            artifact_type=str(payload["artifact_type"]),
            model_type=str(payload["model_type"]),
            feature_names=list(payload["feature_names"]),
            feature_means=[float(value) for value in payload["feature_means"]],
            feature_stds=[float(value) for value in payload["feature_stds"]],
            threshold=float(payload["threshold"]),
            training_summary=dict(payload.get("training_summary", {})),
            weights=dict(payload["weights"]),
        )

    def predict_continue_probability(self, feature_dict: dict[str, float]) -> float:
        inputs = [
            _normalize_feature_value(
                value=float(feature_dict.get(name, 0.0)),
                mean=self.feature_means[index],
                std=self.feature_stds[index],
            )
            for index, name in enumerate(self.feature_names)
        ]
        logit = _forward_model(
            model_type=self.model_type,
            inputs=inputs,
            weights=self.weights,
        )
        probability = 1.0 / (1.0 + math.exp(-logit))
        return min(1.0, max(0.0, probability))

    def should_continue(self, feature_dict: dict[str, float]) -> tuple[bool, float]:
        probability = self.predict_continue_probability(feature_dict)
        return probability >= self.threshold, probability

    def expected_utility_delta_ms(self, feature_dict: dict[str, float]) -> float:
        probability = self.predict_continue_probability(feature_dict)
        positive_mean = self.training_summary.get("positive_utility_delta_ms_mean")
        negative_mean = self.training_summary.get("negative_utility_delta_ms_mean")
        if positive_mean is None or negative_mean is None:
            return probability - self.threshold
        return (probability * float(positive_mean)) + (
            (1.0 - probability) * float(negative_mean)
        )


def build_learned_round_controller_feature_dict(
    *,
    observed_proposal_logit_gaps: list[float],
    observed_count: int,
    proposal_length_cap: int,
    remaining_generation_budget: int,
    previous_round_state_label: str,
) -> dict[str, float]:
    if observed_count <= 0:
        raise ValueError("observed_count must be > 0")
    if len(observed_proposal_logit_gaps) != observed_count:
        raise ValueError("Expected one observed proposal logit gap per observed step.")
    sanitized_gaps = [_sanitize_gap_value(gap) for gap in observed_proposal_logit_gaps]

    last_gap = float(sanitized_gaps[-1])
    mean_gap = sum(sanitized_gaps) / len(sanitized_gaps)
    min_gap = min(sanitized_gaps)
    max_gap = max(sanitized_gaps)
    gap_variance = (
        sum((gap - mean_gap) ** 2 for gap in sanitized_gaps)
        / len(sanitized_gaps)
    )
    gap_std = math.sqrt(gap_variance)
    gap_span = max_gap - min_gap
    gap_trend = last_gap - float(sanitized_gaps[0])

    state_features = _state_feature_flags(previous_round_state_label)
    return {
        "observed_count": float(observed_count),
        "proposal_length_cap": float(proposal_length_cap),
        "remaining_generation_budget": float(remaining_generation_budget),
        "last_gap": float(last_gap),
        "mean_gap": float(mean_gap),
        "min_gap": float(min_gap),
        "max_gap": float(max_gap),
        "gap_std": float(gap_std),
        "gap_span": float(gap_span),
        "gap_trend": float(gap_trend),
        **state_features,
    }


def build_learned_round_controller_examples(
    *,
    results: list[GenerationResult],
    decode_config: DecodeConfig,
    eos_token_id: int | None,
) -> list[LearnedRoundControllerExample]:
    examples: list[LearnedRoundControllerExample] = []
    for result in results:
        emitted_before_round = 0
        for trace in result.round_traces:
            remaining_generation_budget = decode_config.max_new_tokens - emitted_before_round
            if trace.round_mode != "speculative":
                emitted_before_round += _round_emitted_token_count(trace)
                continue

            proposal_length_cap = min(decode_config.gamma, remaining_generation_budget)
            proposed_count_full = len(trace.draft_token_ids)
            if proposed_count_full < 2:
                emitted_before_round += _round_emitted_token_count(trace)
                continue
            if eos_token_id is not None and any(
                int(token_id) == int(eos_token_id) for token_id in trace.draft_token_ids
            ):
                emitted_before_round += _round_emitted_token_count(trace)
                continue

            accepted_count_full = len(trace.accepted_token_ids)
            previous_round_state_label = trace.proposal_round_state or "start"
            for observed_count in range(1, proposed_count_full):
                prefix_gaps = trace.draft_token_logit_gaps[:observed_count]
                if any(gap is None for gap in prefix_gaps):
                    continue
                observed_proposal_logit_gaps = [
                    _sanitize_gap_value(float(gap))
                    for gap in prefix_gaps
                    if gap is not None
                ]
                stop_candidate_utility_ms = _realized_one_step_utility_ms(
                    candidate_total_length=observed_count,
                    accepted_count_full=accepted_count_full,
                    remaining_generation_budget=remaining_generation_budget,
                    decode_config=decode_config,
                )
                continue_candidate_utility_ms = _realized_one_step_utility_ms(
                    candidate_total_length=observed_count + 1,
                    accepted_count_full=accepted_count_full,
                    remaining_generation_budget=remaining_generation_budget,
                    decode_config=decode_config,
                )
                utility_delta_ms = (
                    continue_candidate_utility_ms - stop_candidate_utility_ms
                )
                examples.append(
                    LearnedRoundControllerExample(
                        observed_count=observed_count,
                        proposal_length_cap=proposal_length_cap,
                        remaining_generation_budget=remaining_generation_budget,
                        previous_round_state_label=previous_round_state_label,
                        prefix_logit_gaps=observed_proposal_logit_gaps,
                        stop_candidate_utility_ms=stop_candidate_utility_ms,
                        continue_candidate_utility_ms=continue_candidate_utility_ms,
                        utility_delta_ms=utility_delta_ms,
                        continue_label=utility_delta_ms > 0.0,
                        accepted_count_full=accepted_count_full,
                        proposed_count_full=proposed_count_full,
                        features=build_learned_round_controller_feature_dict(
                            observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                            observed_count=observed_count,
                            proposal_length_cap=proposal_length_cap,
                            remaining_generation_budget=remaining_generation_budget,
                            previous_round_state_label=previous_round_state_label,
                        ),
                    )
                )
            emitted_before_round += _round_emitted_token_count(trace)
    return examples


def fit_learned_round_controller(
    *,
    examples: list[LearnedRoundControllerExample],
    model_type: LearnedRoundControllerModelType,
    hidden_dim: int = 8,
    seed: int = 7,
    epochs: int = 200,
    learning_rate: float = 0.05,
    validation_fraction: float = 0.25,
) -> LearnedRoundControllerArtifact:
    if not examples:
        raise ValueError("Expected at least one learned round controller example.")
    if model_type not in {"linear", "mlp"}:
        raise ValueError(f"Unsupported learned round controller model type: {model_type}")
    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be > 0")
    if epochs <= 0:
        raise ValueError("epochs must be > 0")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be > 0")
    if not (0.0 <= validation_fraction < 1.0):
        raise ValueError("validation_fraction must lie in [0.0, 1.0).")

    feature_names = list(LEARNED_ROUND_CONTROLLER_FEATURE_NAMES)
    feature_rows = [
        [float(example.features[name]) for name in feature_names] for example in examples
    ]
    labels = [1.0 if example.continue_label else 0.0 for example in examples]
    utility_deltas = [float(example.utility_delta_ms) for example in examples]

    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    feature_rows = [feature_rows[index] for index in order]
    labels = [labels[index] for index in order]
    utility_deltas = [utility_deltas[index] for index in order]

    validation_count = 0
    if len(examples) >= 4 and validation_fraction > 0.0:
        validation_count = max(1, min(len(examples) - 1, int(len(examples) * validation_fraction)))
    train_count = len(examples) - validation_count
    train_rows = feature_rows[:train_count]
    train_labels = labels[:train_count]
    val_rows = feature_rows[train_count:]
    val_labels = labels[train_count:]
    val_utility_deltas = utility_deltas[train_count:]

    feature_means, feature_stds = _compute_feature_normalization(train_rows)
    train_tensor = _standardize_feature_rows(train_rows, feature_means, feature_stds)
    train_label_tensor = torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1)
    val_tensor = _standardize_feature_rows(val_rows, feature_means, feature_stds)
    val_label_tensor = (
        torch.tensor(val_labels, dtype=torch.float32).unsqueeze(1)
        if val_labels
        else None
    )

    torch.manual_seed(seed)
    model = _build_training_model(
        model_type=model_type,
        input_dim=len(feature_names),
        hidden_dim=hidden_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    best_state_dict = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    best_validation_loss = float("inf")
    final_train_loss = 0.0
    final_validation_loss: float | None = None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(train_tensor)
        loss = loss_fn(logits, train_label_tensor)
        loss.backward()
        optimizer.step()
        final_train_loss = float(loss.item())

        if val_label_tensor is None:
            continue
        model.eval()
        with torch.no_grad():
            validation_logits = model(val_tensor)
            validation_loss = float(loss_fn(validation_logits, val_label_tensor).item())
        final_validation_loss = validation_loss
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state_dict = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_state_dict)
    model.eval()

    train_probabilities = _predict_probabilities(model, train_tensor)
    validation_probabilities = (
        _predict_probabilities(model, val_tensor) if val_rows else []
    )
    threshold, validation_policy_gain_ms = _select_probability_threshold(
        probabilities=validation_probabilities or train_probabilities,
        utility_deltas=val_utility_deltas or utility_deltas[:train_count],
    )
    training_summary = {
        "example_count": len(examples),
        "train_example_count": train_count,
        "validation_example_count": validation_count,
        "positive_label_ratio": round(sum(labels) / len(labels), 6),
        "positive_utility_delta_ms_mean": round(
            _mean_or_default(
                [
                    float(example.utility_delta_ms)
                    for example in examples
                    if example.continue_label
                ],
                default=1.0,
            ),
            6,
        ),
        "negative_utility_delta_ms_mean": round(
            _mean_or_default(
                [
                    float(example.utility_delta_ms)
                    for example in examples
                    if not example.continue_label
                ],
                default=-1.0,
            ),
            6,
        ),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "hidden_dim": hidden_dim if model_type == "mlp" else None,
        "final_train_loss": round(final_train_loss, 6),
        "final_validation_loss": (
            None if final_validation_loss is None else round(final_validation_loss, 6)
        ),
        "train_accuracy": round(
            _classification_accuracy(train_probabilities, train_labels, threshold),
            6,
        ),
        "validation_accuracy": (
            None
            if not val_labels
            else round(
                _classification_accuracy(
                    validation_probabilities,
                    val_labels,
                    threshold,
                ),
                6,
            )
        ),
        "validation_policy_gain_ms": round(validation_policy_gain_ms, 6),
        "threshold": round(threshold, 6),
    }
    return LearnedRoundControllerArtifact(
        artifact_type=LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
        model_type=model_type,
        feature_names=feature_names,
        feature_means=feature_means,
        feature_stds=feature_stds,
        threshold=threshold,
        training_summary=training_summary,
        weights=_serialize_model_weights(
            model=model,
            model_type=model_type,
        ),
    )


def build_learned_round_controller_dataset_payload(
    *,
    examples: list[LearnedRoundControllerExample],
    model_type: LearnedRoundControllerModelType,
) -> dict[str, Any]:
    utility_deltas = [example.utility_delta_ms for example in examples]
    positive_count = sum(example.continue_label for example in examples)
    return {
        "artifact_type": LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
        "analysis_style": "learned_round_controller_training_examples",
        "model_type": model_type,
        "feature_names": list(LEARNED_ROUND_CONTROLLER_FEATURE_NAMES),
        "summary": {
            "example_count": len(examples),
            "positive_label_count": int(positive_count),
            "positive_label_ratio": (
                round(positive_count / len(examples), 6) if examples else None
            ),
            "utility_delta_ms_mean": (
                round(sum(utility_deltas) / len(utility_deltas), 6) if utility_deltas else None
            ),
            "utility_delta_ms_min": min(utility_deltas, default=None),
            "utility_delta_ms_max": max(utility_deltas, default=None),
        },
        "examples": [
            {
                "observed_count": example.observed_count,
                "proposal_length_cap": example.proposal_length_cap,
                "remaining_generation_budget": example.remaining_generation_budget,
                "previous_round_state_label": example.previous_round_state_label,
                "prefix_logit_gaps": example.prefix_logit_gaps,
                "stop_candidate_utility_ms": round(
                    example.stop_candidate_utility_ms,
                    6,
                ),
                "continue_candidate_utility_ms": round(
                    example.continue_candidate_utility_ms,
                    6,
                ),
                "utility_delta_ms": round(example.utility_delta_ms, 6),
                "continue_label": example.continue_label,
                "accepted_count_full": example.accepted_count_full,
                "proposed_count_full": example.proposed_count_full,
                "features": {
                    key: round(value, 6) for key, value in example.features.items()
                },
            }
            for example in examples
        ],
    }


def _state_feature_flags(previous_round_state_label: str) -> dict[str, float]:
    label = previous_round_state_label or "other"
    return {
        "prev_state_is_start": 1.0 if label == "start" else 0.0,
        "prev_state_is_after_full_accept": 1.0 if label == "after_full_accept" else 0.0,
        "prev_state_is_after_zero_accept": 1.0 if label == "after_zero_accept" else 0.0,
        "prev_state_is_after_low_accept": 1.0 if label == "after_low_accept" else 0.0,
        "prev_state_is_after_partial_accept": (
            1.0 if label == "after_partial_accept" else 0.0
        ),
        "prev_state_is_after_single_step": (
            1.0 if label == "after_single_step" else 0.0
        ),
        "prev_state_is_other": (
            1.0
            if label
            not in {
                "start",
                "after_full_accept",
                "after_zero_accept",
                "after_low_accept",
                "after_partial_accept",
                "after_single_step",
            }
            else 0.0
        ),
    }


def _round_emitted_token_count(trace: RoundTrace) -> int:
    return (
        len(trace.accepted_token_ids)
        + (1 if trace.correction_token_id is not None else 0)
        + (1 if trace.extra_token_id is not None else 0)
    )


def _realized_one_step_utility_ms(
    *,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
    decode_config: DecodeConfig,
) -> float:
    if candidate_total_length <= 0:
        raise ValueError("candidate_total_length must be > 0")
    future_token_value_ms = decode_config.proposal_cost_model_future_token_value_ms
    draft_append_ms = decode_config.proposal_cost_model_draft_append_ms
    if future_token_value_ms is None or draft_append_ms is None:
        raise RuntimeError(
            "Learned round controller example building requires round cost inputs."
        )
    emitted_tokens = _realized_emitted_tokens_for_candidate(
        candidate_total_length=candidate_total_length,
        accepted_count_full=accepted_count_full,
        remaining_generation_budget=remaining_generation_budget,
    )
    verify_cost_ms = _resolve_verify_cost_ms_for_candidate(
        candidate_total_length=candidate_total_length,
        decode_config=decode_config,
    )
    future_draft_append_calls = max(0, candidate_total_length - 1)
    return (emitted_tokens * float(future_token_value_ms)) - (
        verify_cost_ms + future_draft_append_calls * float(draft_append_ms)
    )


def _realized_emitted_tokens_for_candidate(
    *,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
) -> int:
    if accepted_count_full >= candidate_total_length:
        extra_bonus = 1 if remaining_generation_budget > candidate_total_length else 0
        return candidate_total_length + extra_bonus
    return accepted_count_full + 1


def _resolve_verify_cost_ms_for_candidate(
    *,
    candidate_total_length: int,
    decode_config: DecodeConfig,
) -> float:
    verify_ms_by_length = decode_config.proposal_cost_model_target_verify_ms_by_proposal_length
    if verify_ms_by_length:
        index = max(0, min(candidate_total_length - 1, len(verify_ms_by_length) - 1))
        return float(verify_ms_by_length[index])
    verify_ms = decode_config.proposal_cost_model_target_verify_ms
    if verify_ms is None:
        raise RuntimeError("Expected target verify cost inputs for learned controller.")
    return float(verify_ms)


def _compute_feature_normalization(
    feature_rows: list[list[float]],
) -> tuple[list[float], list[float]]:
    feature_count = len(feature_rows[0])
    means: list[float] = []
    stds: list[float] = []
    for feature_index in range(feature_count):
        column = [row[feature_index] for row in feature_rows]
        mean = sum(column) / len(column)
        variance = sum((value - mean) ** 2 for value in column) / len(column)
        std = math.sqrt(variance)
        means.append(float(mean))
        stds.append(1.0 if std <= 1e-8 else float(std))
    return means, stds


def _standardize_feature_rows(
    feature_rows: list[list[float]],
    means: list[float],
    stds: list[float],
) -> torch.Tensor:
    if not feature_rows:
        return torch.zeros((0, len(means)), dtype=torch.float32)
    standardized = [
        [
            _normalize_feature_value(
                value=value,
                mean=means[index],
                std=stds[index],
            )
            for index, value in enumerate(row)
        ]
        for row in feature_rows
    ]
    return torch.tensor(standardized, dtype=torch.float32)


def _normalize_feature_value(*, value: float, mean: float, std: float) -> float:
    return (value - mean) / std


def _mean_or_default(values: list[float], *, default: float) -> float:
    if not values:
        return default
    return sum(values) / len(values)


def _sanitize_gap_value(value: float) -> float:
    numeric = float(value)
    if math.isnan(numeric):
        return 0.0
    if math.isinf(numeric):
        return (
            LEARNED_ROUND_CONTROLLER_MAX_ABS_GAP
            if numeric > 0.0
            else -LEARNED_ROUND_CONTROLLER_MAX_ABS_GAP
        )
    return max(
        -LEARNED_ROUND_CONTROLLER_MAX_ABS_GAP,
        min(LEARNED_ROUND_CONTROLLER_MAX_ABS_GAP, numeric),
    )


def _build_training_model(
    *,
    model_type: LearnedRoundControllerModelType,
    input_dim: int,
    hidden_dim: int,
) -> nn.Module:
    if model_type == "linear":
        return nn.Linear(input_dim, 1)
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    )


def _predict_probabilities(model: nn.Module, features: torch.Tensor) -> list[float]:
    if features.shape[0] == 0:
        return []
    with torch.no_grad():
        logits = model(features).squeeze(-1)
        probabilities = torch.sigmoid(logits)
    return [float(value.item()) for value in probabilities]


def _select_probability_threshold(
    *,
    probabilities: list[float],
    utility_deltas: list[float],
) -> tuple[float, float]:
    candidate_thresholds = [round(step / 20, 2) for step in range(2, 19)]
    best_threshold = 0.5
    best_policy_gain_ms = float("-inf")
    for threshold in candidate_thresholds:
        policy_gain_ms = sum(
            utility_delta
            for probability, utility_delta in zip(probabilities, utility_deltas, strict=False)
            if probability >= threshold
        ) / max(1, len(utility_deltas))
        if policy_gain_ms > best_policy_gain_ms:
            best_threshold = threshold
            best_policy_gain_ms = policy_gain_ms
    return best_threshold, best_policy_gain_ms


def _classification_accuracy(
    probabilities: list[float],
    labels: list[float],
    threshold: float,
) -> float:
    if not labels:
        return 0.0
    correct = sum(
        (probability >= threshold) == bool(label)
        for probability, label in zip(probabilities, labels, strict=False)
    )
    return correct / len(labels)


def _serialize_model_weights(
    *,
    model: nn.Module,
    model_type: LearnedRoundControllerModelType,
) -> dict[str, Any]:
    state_dict = model.state_dict()
    if model_type == "linear":
        return {
            "weight": state_dict["weight"].detach().cpu().tolist()[0],
            "bias": float(state_dict["bias"].detach().cpu().item()),
        }
    return {
        "linear1_weight": state_dict["0.weight"].detach().cpu().tolist(),
        "linear1_bias": state_dict["0.bias"].detach().cpu().tolist(),
        "linear2_weight": state_dict["2.weight"].detach().cpu().tolist()[0],
        "linear2_bias": float(state_dict["2.bias"].detach().cpu().item()),
    }


def _forward_model(
    *,
    model_type: LearnedRoundControllerModelType,
    inputs: list[float],
    weights: dict[str, Any],
) -> float:
    if model_type == "linear":
        return float(
            sum(weight * value for weight, value in zip(weights["weight"], inputs, strict=False))
            + float(weights["bias"])
        )

    hidden: list[float] = []
    for row, bias in zip(
        weights["linear1_weight"],
        weights["linear1_bias"],
        strict=False,
    ):
        hidden_value = sum(weight * value for weight, value in zip(row, inputs, strict=False))
        hidden.append(max(0.0, float(hidden_value) + float(bias)))
    return float(
        sum(
            weight * value
            for weight, value in zip(weights["linear2_weight"], hidden, strict=False)
        )
        + float(weights["linear2_bias"])
    )
