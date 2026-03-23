from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from .acceptance import GapAcceptanceCalibrationModel
from .config import DecodeConfig
from .schemas import GenerationResult, RoundTrace

LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE = "learned_round_controller_v1"
LearnedRoundControllerModelType = Literal["linear", "mlp"]
LearnedRoundControllerPredictionMode = Literal[
    "binary_continue_probability",
    "candidate_utility_ms",
    "candidate_action_logit",
]
LearnedRoundControllerObjectiveType = Literal[
    "binary_continue",
    "total_length_utility",
    "total_length_gain_vs_stop",
    "total_length_runtime_aligned",
    "total_length_wall_clock_aligned",
    "total_length_action_selector",
    "total_length_action_selector_cost_sensitive",
    "total_length_action_selector_hybrid",
]
LearnedRoundControllerTotalLengthTargetMode = Literal[
    "utility_proxy",
    "gain_vs_stop",
    "runtime_aligned",
    "wall_clock_aligned",
]
LearnedRoundControllerTotalLengthTrainingStyle = Literal[
    "regression",
    "action_selector",
    "action_selector_cost_sensitive",
    "action_selector_hybrid",
]
LEARNED_ROUND_CONTROLLER_MAX_ABS_GAP = 12.0
LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT = 0.05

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

LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES = [
    "observed_count",
    "proposal_length_cap",
    "remaining_generation_budget",
    "round_start_gap",
    "candidate_total_length",
    "candidate_is_target_only",
    "candidate_future_append_calls",
    "candidate_verify_cost_ms",
    "candidate_baseline_expected_emitted_tokens",
    "candidate_baseline_expected_emitted_tokens_gain_vs_stop",
    "candidate_baseline_score_ms",
    "candidate_baseline_gain_vs_stop_ms",
    "last_gap",
    "mean_gap",
    "min_gap",
    "max_gap",
    "gap_std",
    "gap_span",
    "gap_trend",
    "observed_last_cumulative_accept_probability",
    "observed_mean_cumulative_accept_probability",
    "observed_min_cumulative_accept_probability",
    "observed_cumulative_accept_probability_trend",
    "observed_last_marginal_accept_probability",
    "observed_mean_marginal_accept_probability",
    "observed_min_marginal_accept_probability",
    "observed_quality_adjustment",
    "observed_last_accept_logit_residual",
    "observed_mean_accept_logit_residual",
    "observed_min_accept_logit_residual",
    "observed_accept_logit_residual_trend",
    "observed_last_accept_probability_residual",
    "observed_mean_accept_probability_residual",
    "observed_min_accept_probability_residual",
    "observed_accept_probability_residual_trend",
    "candidate_last_cumulative_accept_probability",
    "candidate_mean_cumulative_accept_probability",
    "candidate_last_marginal_accept_probability",
    "candidate_mean_marginal_accept_probability",
    "candidate_first_future_marginal_accept_probability",
    "candidate_min_future_marginal_accept_probability",
    "candidate_mean_future_marginal_accept_probability",
    "candidate_mean_future_cumulative_accept_probability",
    "candidate_future_accept_drop_from_observed_last",
    "candidate_verify_cost_delta_vs_stop_ms",
    "candidate_verify_cost_per_expected_token_ms",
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
class LearnedRoundControllerTotalLengthExample:
    decision_id: str
    observed_count: int
    proposal_length_cap: int
    remaining_generation_budget: int
    previous_round_state_label: str
    prefix_logit_gaps: list[float]
    observed_cumulative_accept_probabilities: list[float]
    observed_prior_cumulative_accept_probabilities: list[float]
    observed_marginal_accept_probabilities: list[float]
    quality_adjustment: float
    stop_candidate_total_length: int
    candidate_total_length: int
    candidate_realized_utility_ms: float
    candidate_realized_gain_vs_stop_ms: float
    candidate_realized_future_draft_runtime_ms: float
    candidate_realized_verify_runtime_ms: float
    candidate_realized_runtime_aligned_ms: float
    candidate_realized_runtime_aligned_gain_vs_stop_ms: float
    candidate_realized_target_only_baseline_ms: float
    candidate_realized_wall_clock_runtime_ms: float
    candidate_realized_wall_clock_gain_vs_target_only_ms: float
    candidate_baseline_score_ms: float
    candidate_baseline_gain_vs_stop_ms: float
    candidate_verify_cost_ms: float
    candidate_expected_emitted_tokens: float
    best_total_length_label: int
    candidate_is_best_label: bool
    accepted_count_full: int
    proposed_count_full: int
    features: dict[str, float]


@dataclass(frozen=True)
class LearnedRoundControllerCandidateInfo:
    total_length: int
    cumulative_accept_probabilities: list[float]
    expected_emitted_tokens: float
    verify_cost_ms: float
    baseline_score_ms: float


@dataclass(frozen=True)
class LearnedRoundControllerArtifact:
    artifact_type: str
    model_type: LearnedRoundControllerModelType
    feature_names: list[str]
    feature_means: list[float]
    feature_stds: list[float]
    prediction_mode: LearnedRoundControllerPredictionMode
    threshold: float | None
    target_mean: float | None
    target_std: float | None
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
            prediction_mode=str(
                payload.get("prediction_mode", "binary_continue_probability")
            ),
            threshold=(
                None
                if payload.get("threshold") is None
                else float(payload["threshold"])
            ),
            target_mean=(
                None
                if payload.get("target_mean") is None
                else float(payload["target_mean"])
            ),
            target_std=(
                None
                if payload.get("target_std") is None
                else float(payload["target_std"])
            ),
            training_summary=dict(payload.get("training_summary", {})),
            weights=dict(payload["weights"]),
        )

    def _predict_raw_output(self, feature_dict: dict[str, float]) -> float:
        inputs = [
            _normalize_feature_value(
                value=float(feature_dict.get(name, 0.0)),
                mean=self.feature_means[index],
                std=self.feature_stds[index],
            )
            for index, name in enumerate(self.feature_names)
        ]
        return float(
            _forward_model(
                model_type=self.model_type,
                inputs=inputs,
                weights=self.weights,
            )
        )

    def predict_continue_probability(self, feature_dict: dict[str, float]) -> float:
        if self.prediction_mode != "binary_continue_probability":
            raise RuntimeError(
                "predict_continue_probability requires a binary continue artifact."
            )
        logit = self._predict_raw_output(feature_dict)
        probability = 1.0 / (1.0 + math.exp(-logit))
        return min(1.0, max(0.0, probability))

    def should_continue(self, feature_dict: dict[str, float]) -> tuple[bool, float]:
        probability = self.predict_continue_probability(feature_dict)
        if self.threshold is None:
            raise RuntimeError("Binary continue artifacts require a threshold.")
        return probability >= self.threshold, probability

    def expected_utility_delta_ms(self, feature_dict: dict[str, float]) -> float:
        probability = self.predict_continue_probability(feature_dict)
        positive_mean = self.training_summary.get("positive_utility_delta_ms_mean")
        negative_mean = self.training_summary.get("negative_utility_delta_ms_mean")
        if positive_mean is None or negative_mean is None:
            if self.threshold is None:
                return probability
            return probability - self.threshold
        return (probability * float(positive_mean)) + (
            (1.0 - probability) * float(negative_mean)
        )

    def predict_candidate_utility_ms(self, feature_dict: dict[str, float]) -> float:
        if self.prediction_mode != "candidate_utility_ms":
            raise RuntimeError(
                "predict_candidate_utility_ms requires a candidate-utility artifact."
            )
        prediction = self._predict_raw_output(feature_dict)
        if self.target_mean is None or self.target_std is None:
            return prediction
        return prediction * float(self.target_std) + float(self.target_mean)

    def predict_candidate_action_logit(self, feature_dict: dict[str, float]) -> float:
        if self.prediction_mode != "candidate_action_logit":
            raise RuntimeError(
                "predict_candidate_action_logit requires an action-selector artifact."
            )
        return self._predict_raw_output(feature_dict)

    def score_total_length_candidate(self, feature_dict: dict[str, float]) -> float:
        if self.prediction_mode == "candidate_utility_ms":
            return self.predict_candidate_utility_ms(feature_dict)
        if self.prediction_mode == "candidate_action_logit":
            return self.predict_candidate_action_logit(feature_dict)
        raise RuntimeError(
            "score_total_length_candidate requires a learned total-length artifact."
        )

    def select_total_length_candidate(
        self,
        candidates: Sequence[tuple[int, dict[str, float]]],
    ) -> tuple[int, float, dict[int, float]]:
        if not candidates:
            raise ValueError("Expected at least one candidate to select from.")
        score_by_total_length = {
            int(total_length): self.score_total_length_candidate(feature_dict)
            for total_length, feature_dict in candidates
        }
        selected_total_length, best_score = max(
            score_by_total_length.items(),
            key=lambda item: (item[1], -item[0]),
        )
        return int(selected_total_length), float(best_score), score_by_total_length


@dataclass(frozen=True)
class _GroupedSelectionMetrics:
    decision_count: int
    selection_accuracy: float
    mean_policy_gain_ms: float
    mean_oracle_policy_gain_ms: float
    mean_regret_ms: float
    mean_selected_value_ms: float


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
    (
        last_gap,
        mean_gap,
        min_gap,
        max_gap,
        gap_std,
        gap_span,
        gap_trend,
    ) = _summarize_gap_features(sanitized_gaps)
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


def build_learned_round_controller_total_length_feature_dict(
    *,
    observed_proposal_logit_gaps: list[float],
    observed_count: int,
    proposal_length_cap: int,
    remaining_generation_budget: int,
    previous_round_state_label: str,
    observed_cumulative_accept_probabilities: list[float],
    observed_prior_cumulative_accept_probabilities: list[float],
    quality_adjustment: float,
    stop_candidate_total_length: int,
    candidate_total_length: int,
    candidate_cumulative_accept_probabilities: list[float],
    candidate_expected_emitted_tokens: float,
    stop_candidate_expected_emitted_tokens: float,
    candidate_verify_cost_ms: float,
    candidate_baseline_score_ms: float,
    stop_candidate_baseline_score_ms: float,
    stop_candidate_verify_cost_ms: float,
) -> dict[str, float]:
    if observed_count < 0:
        raise ValueError("observed_count must be >= 0")
    if len(observed_proposal_logit_gaps) != observed_count:
        raise ValueError("Expected one observed proposal logit gap per observed step.")
    if len(observed_cumulative_accept_probabilities) != observed_count:
        raise ValueError("Expected one observed cumulative acceptance probability per step.")
    if len(observed_prior_cumulative_accept_probabilities) != observed_count:
        raise ValueError(
            "Expected one observed prior cumulative acceptance probability per step."
        )
    if stop_candidate_total_length < 0:
        raise ValueError("stop_candidate_total_length must be >= 0.")
    candidate_is_target_only = candidate_total_length == 0
    if candidate_total_length < 0:
        raise ValueError("candidate_total_length must be >= 0.")
    if candidate_is_target_only:
        if candidate_cumulative_accept_probabilities:
            raise ValueError(
                "Target-only candidates must not provide speculative accept probabilities."
            )
    else:
        if candidate_total_length < observed_count:
            raise ValueError("candidate_total_length must be >= observed_count.")
        if len(candidate_cumulative_accept_probabilities) != candidate_total_length:
            raise ValueError(
                "Expected one cumulative acceptance probability per candidate step."
            )

    sanitized_gaps = [_sanitize_gap_value(gap) for gap in observed_proposal_logit_gaps]
    round_start_gap = (
        float(sanitized_gaps[0])
        if sanitized_gaps
        else 0.0
    )
    observed_marginal_accept_probabilities = _marginal_accept_probabilities_from_cumulative(
        observed_cumulative_accept_probabilities
    )
    candidate_marginal_accept_probabilities = (
        []
        if candidate_is_target_only
        else _marginal_accept_probabilities_from_cumulative(
            candidate_cumulative_accept_probabilities
        )
    )
    state_features = _state_feature_flags(previous_round_state_label)
    (
        last_gap,
        mean_gap,
        min_gap,
        max_gap,
        gap_std,
        gap_span,
        gap_trend,
    ) = _summarize_gap_features(sanitized_gaps)
    (
        observed_last_cumulative_accept_probability,
        observed_mean_cumulative_accept_probability,
        observed_min_cumulative_accept_probability,
        observed_cumulative_accept_probability_trend,
    ) = _summarize_probability_series(observed_cumulative_accept_probabilities)
    (
        observed_last_marginal_accept_probability,
        observed_mean_marginal_accept_probability,
        observed_min_marginal_accept_probability,
        _,
    ) = _summarize_probability_series(observed_marginal_accept_probabilities)
    (
        observed_last_accept_logit_residual,
        observed_mean_accept_logit_residual,
        observed_min_accept_logit_residual,
        observed_accept_logit_residual_trend,
    ) = _summarize_logit_residual_series(
        observed_cumulative_accept_probabilities,
        observed_prior_cumulative_accept_probabilities,
    )
    (
        observed_last_accept_probability_residual,
        observed_mean_accept_probability_residual,
        observed_min_accept_probability_residual,
        observed_accept_probability_residual_trend,
    ) = _summarize_probability_residual_series(
        observed_cumulative_accept_probabilities,
        observed_prior_cumulative_accept_probabilities,
    )
    (
        candidate_last_cumulative_accept_probability,
        candidate_mean_cumulative_accept_probability,
        _,
        _,
    ) = _summarize_probability_series(candidate_cumulative_accept_probabilities)
    (
        candidate_last_marginal_accept_probability,
        candidate_mean_marginal_accept_probability,
        _,
        _,
    ) = _summarize_probability_series(candidate_marginal_accept_probabilities)
    future_marginal_accept_probabilities = candidate_marginal_accept_probabilities[
        observed_count:
    ]
    candidate_first_future_marginal_accept_probability = (
        float(future_marginal_accept_probabilities[0])
        if future_marginal_accept_probabilities
        else 1.0
    )
    candidate_min_future_marginal_accept_probability = (
        float(min(future_marginal_accept_probabilities))
        if future_marginal_accept_probabilities
        else 1.0
    )
    candidate_mean_future_marginal_accept_probability = (
        float(
            sum(future_marginal_accept_probabilities)
            / len(future_marginal_accept_probabilities)
        )
        if future_marginal_accept_probabilities
        else 1.0
    )
    future_cumulative_accept_probabilities = candidate_cumulative_accept_probabilities[
        observed_count:
    ]
    candidate_mean_future_cumulative_accept_probability = (
        float(
            sum(future_cumulative_accept_probabilities)
            / len(future_cumulative_accept_probabilities)
        )
        if future_cumulative_accept_probabilities
        else float(observed_last_cumulative_accept_probability)
    )
    candidate_future_accept_drop_from_observed_last = max(
        0.0,
        float(observed_last_cumulative_accept_probability)
        - float(candidate_last_cumulative_accept_probability),
    )
    candidate_verify_cost_per_expected_token_ms = float(candidate_verify_cost_ms) / max(
        float(candidate_expected_emitted_tokens),
        1e-6,
    )

    return {
        "observed_count": float(observed_count),
        "proposal_length_cap": float(proposal_length_cap),
        "remaining_generation_budget": float(remaining_generation_budget),
        "round_start_gap": float(round_start_gap),
        "candidate_total_length": float(candidate_total_length),
        "candidate_is_target_only": 1.0 if candidate_is_target_only else 0.0,
        "candidate_future_append_calls": float(
            0 if candidate_is_target_only else (candidate_total_length - observed_count)
        ),
        "candidate_verify_cost_ms": float(candidate_verify_cost_ms),
        "candidate_baseline_expected_emitted_tokens": float(candidate_expected_emitted_tokens),
        "candidate_baseline_expected_emitted_tokens_gain_vs_stop": float(
            candidate_expected_emitted_tokens - stop_candidate_expected_emitted_tokens
        ),
        "candidate_baseline_score_ms": float(candidate_baseline_score_ms),
        "candidate_baseline_gain_vs_stop_ms": float(
            candidate_baseline_score_ms - stop_candidate_baseline_score_ms
        ),
        "last_gap": float(last_gap),
        "mean_gap": float(mean_gap),
        "min_gap": float(min_gap),
        "max_gap": float(max_gap),
        "gap_std": float(gap_std),
        "gap_span": float(gap_span),
        "gap_trend": float(gap_trend),
        "observed_last_cumulative_accept_probability": float(
            observed_last_cumulative_accept_probability
        ),
        "observed_mean_cumulative_accept_probability": float(
            observed_mean_cumulative_accept_probability
        ),
        "observed_min_cumulative_accept_probability": float(
            observed_min_cumulative_accept_probability
        ),
        "observed_cumulative_accept_probability_trend": float(
            observed_cumulative_accept_probability_trend
        ),
        "observed_last_marginal_accept_probability": float(
            observed_last_marginal_accept_probability
        ),
        "observed_mean_marginal_accept_probability": float(
            observed_mean_marginal_accept_probability
        ),
        "observed_min_marginal_accept_probability": float(
            observed_min_marginal_accept_probability
        ),
        "observed_quality_adjustment": float(quality_adjustment),
        "observed_last_accept_logit_residual": float(
            observed_last_accept_logit_residual
        ),
        "observed_mean_accept_logit_residual": float(
            observed_mean_accept_logit_residual
        ),
        "observed_min_accept_logit_residual": float(
            observed_min_accept_logit_residual
        ),
        "observed_accept_logit_residual_trend": float(
            observed_accept_logit_residual_trend
        ),
        "observed_last_accept_probability_residual": float(
            observed_last_accept_probability_residual
        ),
        "observed_mean_accept_probability_residual": float(
            observed_mean_accept_probability_residual
        ),
        "observed_min_accept_probability_residual": float(
            observed_min_accept_probability_residual
        ),
        "observed_accept_probability_residual_trend": float(
            observed_accept_probability_residual_trend
        ),
        "candidate_last_cumulative_accept_probability": float(
            candidate_last_cumulative_accept_probability
        ),
        "candidate_mean_cumulative_accept_probability": float(
            candidate_mean_cumulative_accept_probability
        ),
        "candidate_last_marginal_accept_probability": float(
            candidate_last_marginal_accept_probability
        ),
        "candidate_mean_marginal_accept_probability": float(
            candidate_mean_marginal_accept_probability
        ),
        "candidate_first_future_marginal_accept_probability": float(
            candidate_first_future_marginal_accept_probability
        ),
        "candidate_min_future_marginal_accept_probability": float(
            candidate_min_future_marginal_accept_probability
        ),
        "candidate_mean_future_marginal_accept_probability": float(
            candidate_mean_future_marginal_accept_probability
        ),
        "candidate_mean_future_cumulative_accept_probability": float(
            candidate_mean_future_cumulative_accept_probability
        ),
        "candidate_future_accept_drop_from_observed_last": float(
            candidate_future_accept_drop_from_observed_last
        ),
        "candidate_verify_cost_delta_vs_stop_ms": float(
            candidate_verify_cost_ms - stop_candidate_verify_cost_ms
        ),
        "candidate_verify_cost_per_expected_token_ms": float(
            candidate_verify_cost_per_expected_token_ms
        ),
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
                    observed_count=observed_count,
                    candidate_total_length=observed_count,
                    accepted_count_full=accepted_count_full,
                    remaining_generation_budget=remaining_generation_budget,
                    decode_config=decode_config,
                )
                continue_candidate_utility_ms = _realized_one_step_utility_ms(
                    observed_count=observed_count,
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


def build_learned_round_controller_total_length_examples(
    *,
    results: list[GenerationResult],
    decode_config: DecodeConfig,
    eos_token_id: int | None,
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    draft_layer_variant_label: str,
) -> list[LearnedRoundControllerTotalLengthExample]:
    examples: list[LearnedRoundControllerTotalLengthExample] = []
    for result_index, result in enumerate(results):
        emitted_before_round = 0
        for trace in result.round_traces:
            remaining_generation_budget = decode_config.max_new_tokens - emitted_before_round
            if trace.round_mode != "speculative":
                emitted_before_round += _round_emitted_token_count(trace)
                continue

            proposal_length_cap = min(decode_config.gamma, remaining_generation_budget)
            proposed_count_full = len(trace.draft_token_ids)
            if eos_token_id is not None and any(
                int(token_id) == int(eos_token_id) for token_id in trace.draft_token_ids
            ):
                emitted_before_round += _round_emitted_token_count(trace)
                continue

            accepted_count_full = len(trace.accepted_token_ids)
            previous_round_state_label = trace.proposal_round_state or "start"
            if (
                decode_config.proposal_cost_model_round_start_target_only_gate
                and proposed_count_full >= 1
            ):
                first_gap = trace.draft_token_logit_gaps[0]
                if first_gap is not None:
                    observed_count = 1
                    observed_proposal_logit_gaps = [
                        _sanitize_gap_value(float(first_gap))
                    ]
                    observed_cumulative_accept_probabilities = (
                        _estimate_observed_cumulative_accept_probabilities(
                            observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                            acceptance_calibration_model=acceptance_calibration_model,
                            draft_layer_variant_label=draft_layer_variant_label,
                            previous_round_state_label=previous_round_state_label,
                        )
                    )
                    observed_prior_cumulative_accept_probabilities = (
                        _estimate_prior_cumulative_accept_probabilities(
                            observed_count=observed_count,
                            acceptance_calibration_model=acceptance_calibration_model,
                            draft_layer_variant_label=draft_layer_variant_label,
                            previous_round_state_label=previous_round_state_label,
                        )
                    )
                    quality_adjustment = _resolve_round_level_quality_adjustment(
                        observed_cumulative_accept_probabilities=(
                            observed_cumulative_accept_probabilities
                        ),
                        acceptance_calibration_model=acceptance_calibration_model,
                        decode_config=decode_config,
                        draft_layer_variant_label=draft_layer_variant_label,
                        previous_round_state_label=previous_round_state_label,
                    )
                    candidate_infos = [
                        build_learned_round_controller_target_only_candidate_info(
                            decode_config=decode_config,
                        ),
                        *build_learned_round_controller_total_length_candidate_infos(
                            observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                            observed_cumulative_accept_probabilities=(
                                observed_cumulative_accept_probabilities
                            ),
                            proposal_length_cap=proposal_length_cap,
                            remaining_generation_budget=remaining_generation_budget,
                            previous_round_state_label=previous_round_state_label,
                            quality_adjustment=quality_adjustment,
                            acceptance_calibration_model=acceptance_calibration_model,
                            draft_layer_variant_label=draft_layer_variant_label,
                            decode_config=decode_config,
                        )[0],
                    ]
                    if candidate_infos:
                        stop_candidate_total_length = 0
                        candidate_realized_utilities = {
                            info.total_length: _realized_round_candidate_utility_ms(
                                observed_count=observed_count,
                                candidate_total_length=info.total_length,
                                accepted_count_full=accepted_count_full,
                                remaining_generation_budget=remaining_generation_budget,
                                decode_config=decode_config,
                            )
                            for info in candidate_infos
                        }
                        candidate_realized_future_draft_runtimes_ms = {
                            info.total_length: _resolve_realized_future_draft_runtime_ms(
                                trace=trace,
                                observed_count=observed_count,
                                candidate_total_length=info.total_length,
                                decode_config=decode_config,
                            )
                            for info in candidate_infos
                        }
                        candidate_realized_verify_runtimes_ms = {
                            info.total_length: _resolve_realized_verify_runtime_ms(
                                trace=trace,
                                candidate_total_length=info.total_length,
                                decode_config=decode_config,
                            )
                            for info in candidate_infos
                        }
                        candidate_realized_runtime_aligned_values = {
                            info.total_length: _realized_round_candidate_runtime_aligned_ms(
                                candidate_total_length=info.total_length,
                                accepted_count_full=accepted_count_full,
                                remaining_generation_budget=remaining_generation_budget,
                                realized_future_draft_runtime_ms=(
                                    candidate_realized_future_draft_runtimes_ms[
                                        info.total_length
                                    ]
                                ),
                                realized_verify_runtime_ms=(
                                    candidate_realized_verify_runtimes_ms[info.total_length]
                                ),
                                decode_config=decode_config,
                            )
                            for info in candidate_infos
                        }
                        candidate_realized_target_only_baselines_ms = {
                            info.total_length: _realized_round_candidate_target_only_baseline_ms(
                                candidate_total_length=info.total_length,
                                accepted_count_full=accepted_count_full,
                                remaining_generation_budget=remaining_generation_budget,
                                decode_config=decode_config,
                            )
                            for info in candidate_infos
                        }
                        candidate_realized_wall_clock_runtimes_ms = {
                            info.total_length: _realized_round_candidate_wall_clock_runtime_ms(
                                realized_future_draft_runtime_ms=(
                                    candidate_realized_future_draft_runtimes_ms[
                                        info.total_length
                                    ]
                                ),
                                realized_verify_runtime_ms=(
                                    candidate_realized_verify_runtimes_ms[info.total_length]
                                ),
                            )
                            for info in candidate_infos
                        }
                        candidate_realized_wall_clock_gains_vs_target_only_ms = {
                            info.total_length: (
                                _realized_round_candidate_wall_clock_gain_vs_target_only_ms(
                                    candidate_total_length=info.total_length,
                                    accepted_count_full=accepted_count_full,
                                    remaining_generation_budget=(
                                        remaining_generation_budget
                                    ),
                                    realized_future_draft_runtime_ms=(
                                        candidate_realized_future_draft_runtimes_ms[
                                            info.total_length
                                        ]
                                    ),
                                    realized_verify_runtime_ms=(
                                        candidate_realized_verify_runtimes_ms[
                                            info.total_length
                                        ]
                                    ),
                                    decode_config=decode_config,
                                )
                            )
                            for info in candidate_infos
                        }
                        best_total_length_label = max(
                            candidate_realized_utilities,
                            key=lambda total_length: (
                                candidate_realized_utilities[total_length],
                                -total_length,
                            ),
                        )
                        observed_marginal_accept_probabilities = (
                            _marginal_accept_probabilities_from_cumulative(
                                observed_cumulative_accept_probabilities
                            )
                        )
                        stop_candidate_info = next(
                            candidate_info
                            for candidate_info in candidate_infos
                            if candidate_info.total_length == stop_candidate_total_length
                        )
                        stop_candidate_realized_utility_ms = candidate_realized_utilities[
                            stop_candidate_total_length
                        ]
                        stop_candidate_runtime_aligned_ms = (
                            candidate_realized_runtime_aligned_values[
                                stop_candidate_total_length
                            ]
                        )
                        decision_id = f"{result_index}:{trace.round_index}:round_start"
                        for candidate_info in candidate_infos:
                            candidate_total_length = candidate_info.total_length
                            examples.append(
                                LearnedRoundControllerTotalLengthExample(
                                    decision_id=decision_id,
                                    observed_count=observed_count,
                                    proposal_length_cap=proposal_length_cap,
                                    remaining_generation_budget=remaining_generation_budget,
                                    previous_round_state_label=previous_round_state_label,
                                    prefix_logit_gaps=observed_proposal_logit_gaps,
                                    observed_cumulative_accept_probabilities=(
                                        observed_cumulative_accept_probabilities
                                    ),
                                    observed_prior_cumulative_accept_probabilities=(
                                        observed_prior_cumulative_accept_probabilities
                                    ),
                                    observed_marginal_accept_probabilities=(
                                        observed_marginal_accept_probabilities
                                    ),
                                    quality_adjustment=quality_adjustment,
                                    stop_candidate_total_length=stop_candidate_total_length,
                                    candidate_total_length=candidate_total_length,
                                    candidate_realized_utility_ms=(
                                        candidate_realized_utilities[candidate_total_length]
                                    ),
                                    candidate_realized_gain_vs_stop_ms=(
                                        candidate_realized_utilities[candidate_total_length]
                                        - stop_candidate_realized_utility_ms
                                    ),
                                    candidate_realized_future_draft_runtime_ms=(
                                        candidate_realized_future_draft_runtimes_ms[
                                            candidate_total_length
                                        ]
                                    ),
                                    candidate_realized_verify_runtime_ms=(
                                        candidate_realized_verify_runtimes_ms[
                                            candidate_total_length
                                        ]
                                    ),
                                    candidate_realized_runtime_aligned_ms=(
                                        candidate_realized_runtime_aligned_values[
                                            candidate_total_length
                                        ]
                                    ),
                                    candidate_realized_runtime_aligned_gain_vs_stop_ms=(
                                        candidate_realized_runtime_aligned_values[
                                            candidate_total_length
                                        ]
                                        - stop_candidate_runtime_aligned_ms
                                    ),
                                    candidate_realized_target_only_baseline_ms=(
                                        candidate_realized_target_only_baselines_ms[
                                            candidate_total_length
                                        ]
                                    ),
                                    candidate_realized_wall_clock_runtime_ms=(
                                        candidate_realized_wall_clock_runtimes_ms[
                                            candidate_total_length
                                        ]
                                    ),
                                    candidate_realized_wall_clock_gain_vs_target_only_ms=(
                                        candidate_realized_wall_clock_gains_vs_target_only_ms[
                                            candidate_total_length
                                        ]
                                    ),
                                    candidate_baseline_score_ms=(
                                        candidate_info.baseline_score_ms
                                    ),
                                    candidate_baseline_gain_vs_stop_ms=(
                                        candidate_info.baseline_score_ms
                                        - stop_candidate_info.baseline_score_ms
                                    ),
                                    candidate_verify_cost_ms=candidate_info.verify_cost_ms,
                                    candidate_expected_emitted_tokens=(
                                        candidate_info.expected_emitted_tokens
                                    ),
                                    best_total_length_label=best_total_length_label,
                                    candidate_is_best_label=(
                                        candidate_total_length == best_total_length_label
                                    ),
                                    accepted_count_full=accepted_count_full,
                                    proposed_count_full=proposed_count_full,
                                    features=build_learned_round_controller_total_length_feature_dict(
                                        observed_proposal_logit_gaps=(
                                            observed_proposal_logit_gaps
                                        ),
                                        observed_count=observed_count,
                                        proposal_length_cap=proposal_length_cap,
                                        remaining_generation_budget=(
                                            remaining_generation_budget
                                        ),
                                        previous_round_state_label=(
                                            previous_round_state_label
                                        ),
                                        observed_cumulative_accept_probabilities=(
                                            observed_cumulative_accept_probabilities
                                        ),
                                        observed_prior_cumulative_accept_probabilities=(
                                            observed_prior_cumulative_accept_probabilities
                                        ),
                                        quality_adjustment=quality_adjustment,
                                        stop_candidate_total_length=(
                                            stop_candidate_total_length
                                        ),
                                        candidate_total_length=(
                                            candidate_total_length
                                        ),
                                        candidate_cumulative_accept_probabilities=(
                                            candidate_info.cumulative_accept_probabilities
                                        ),
                                        candidate_expected_emitted_tokens=(
                                            candidate_info.expected_emitted_tokens
                                        ),
                                        stop_candidate_expected_emitted_tokens=(
                                            stop_candidate_info.expected_emitted_tokens
                                        ),
                                        candidate_verify_cost_ms=(
                                            candidate_info.verify_cost_ms
                                        ),
                                        candidate_baseline_score_ms=(
                                            candidate_info.baseline_score_ms
                                        ),
                                        stop_candidate_baseline_score_ms=(
                                            stop_candidate_info.baseline_score_ms
                                        ),
                                        stop_candidate_verify_cost_ms=(
                                            stop_candidate_info.verify_cost_ms
                                        ),
                                    ),
                                )
                            )
            if proposed_count_full < 2:
                emitted_before_round += _round_emitted_token_count(trace)
                continue
            for observed_count in range(1, proposed_count_full):
                prefix_gaps = trace.draft_token_logit_gaps[:observed_count]
                if any(gap is None for gap in prefix_gaps):
                    continue
                observed_proposal_logit_gaps = [
                    _sanitize_gap_value(float(gap))
                    for gap in prefix_gaps
                    if gap is not None
                ]
                observed_cumulative_accept_probabilities = (
                    _estimate_observed_cumulative_accept_probabilities(
                        observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                        acceptance_calibration_model=acceptance_calibration_model,
                        draft_layer_variant_label=draft_layer_variant_label,
                        previous_round_state_label=previous_round_state_label,
                    )
                )
                observed_prior_cumulative_accept_probabilities = (
                    _estimate_prior_cumulative_accept_probabilities(
                        observed_count=observed_count,
                        acceptance_calibration_model=acceptance_calibration_model,
                        draft_layer_variant_label=draft_layer_variant_label,
                        previous_round_state_label=previous_round_state_label,
                    )
                )
                quality_adjustment = _resolve_round_level_quality_adjustment(
                    observed_cumulative_accept_probabilities=(
                        observed_cumulative_accept_probabilities
                    ),
                    acceptance_calibration_model=acceptance_calibration_model,
                    decode_config=decode_config,
                    draft_layer_variant_label=draft_layer_variant_label,
                    previous_round_state_label=previous_round_state_label,
                )
                candidate_infos, _ = build_learned_round_controller_total_length_candidate_infos(
                    observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                    observed_cumulative_accept_probabilities=(
                        observed_cumulative_accept_probabilities
                    ),
                    proposal_length_cap=proposal_length_cap,
                    remaining_generation_budget=remaining_generation_budget,
                    previous_round_state_label=previous_round_state_label,
                    quality_adjustment=quality_adjustment,
                    acceptance_calibration_model=acceptance_calibration_model,
                    draft_layer_variant_label=draft_layer_variant_label,
                    decode_config=decode_config,
                )
                if not candidate_infos:
                    continue

                candidate_realized_utilities = {
                    info.total_length: _realized_round_candidate_utility_ms(
                        observed_count=observed_count,
                        candidate_total_length=info.total_length,
                        accepted_count_full=accepted_count_full,
                        remaining_generation_budget=remaining_generation_budget,
                        decode_config=decode_config,
                    )
                    for info in candidate_infos
                }
                candidate_realized_future_draft_runtimes_ms = {
                    info.total_length: _resolve_realized_future_draft_runtime_ms(
                        trace=trace,
                        observed_count=observed_count,
                        candidate_total_length=info.total_length,
                        decode_config=decode_config,
                    )
                    for info in candidate_infos
                }
                candidate_realized_verify_runtimes_ms = {
                    info.total_length: _resolve_realized_verify_runtime_ms(
                        trace=trace,
                        candidate_total_length=info.total_length,
                        decode_config=decode_config,
                    )
                    for info in candidate_infos
                }
                candidate_realized_runtime_aligned_values = {
                    info.total_length: _realized_round_candidate_runtime_aligned_ms(
                        candidate_total_length=info.total_length,
                        accepted_count_full=accepted_count_full,
                        remaining_generation_budget=remaining_generation_budget,
                        realized_future_draft_runtime_ms=(
                            candidate_realized_future_draft_runtimes_ms[info.total_length]
                        ),
                        realized_verify_runtime_ms=(
                            candidate_realized_verify_runtimes_ms[info.total_length]
                        ),
                        decode_config=decode_config,
                    )
                    for info in candidate_infos
                }
                candidate_realized_target_only_baselines_ms = {
                    info.total_length: _realized_round_candidate_target_only_baseline_ms(
                        candidate_total_length=info.total_length,
                        accepted_count_full=accepted_count_full,
                        remaining_generation_budget=remaining_generation_budget,
                        decode_config=decode_config,
                    )
                    for info in candidate_infos
                }
                candidate_realized_wall_clock_runtimes_ms = {
                    info.total_length: _realized_round_candidate_wall_clock_runtime_ms(
                        realized_future_draft_runtime_ms=(
                            candidate_realized_future_draft_runtimes_ms[info.total_length]
                        ),
                        realized_verify_runtime_ms=(
                            candidate_realized_verify_runtimes_ms[info.total_length]
                        ),
                    )
                    for info in candidate_infos
                }
                candidate_realized_wall_clock_gains_vs_target_only_ms = {
                    info.total_length: _realized_round_candidate_wall_clock_gain_vs_target_only_ms(
                        candidate_total_length=info.total_length,
                        accepted_count_full=accepted_count_full,
                        remaining_generation_budget=remaining_generation_budget,
                        realized_future_draft_runtime_ms=(
                            candidate_realized_future_draft_runtimes_ms[info.total_length]
                        ),
                        realized_verify_runtime_ms=(
                            candidate_realized_verify_runtimes_ms[info.total_length]
                        ),
                        decode_config=decode_config,
                    )
                    for info in candidate_infos
                }
                best_total_length_label = max(
                    candidate_realized_utilities,
                    key=lambda total_length: (
                        candidate_realized_utilities[total_length],
                        -total_length,
                    ),
                )
                observed_marginal_accept_probabilities = (
                    _marginal_accept_probabilities_from_cumulative(
                        observed_cumulative_accept_probabilities
                    )
                )
                stop_candidate_total_length = observed_count
                stop_candidate_info = next(
                    candidate_info
                    for candidate_info in candidate_infos
                    if candidate_info.total_length == stop_candidate_total_length
                )
                stop_candidate_baseline_score_ms = next(
                    candidate_info.baseline_score_ms
                    for candidate_info in candidate_infos
                    if candidate_info.total_length == stop_candidate_total_length
                )
                stop_candidate_expected_emitted_tokens = next(
                    candidate_info.expected_emitted_tokens
                    for candidate_info in candidate_infos
                    if candidate_info.total_length == stop_candidate_total_length
                )
                stop_candidate_realized_utility_ms = candidate_realized_utilities[
                    stop_candidate_total_length
                ]
                stop_candidate_runtime_aligned_ms = candidate_realized_runtime_aligned_values[
                    stop_candidate_total_length
                ]
                decision_id = f"{result_index}:{trace.round_index}:{observed_count}"
                for candidate_info in candidate_infos:
                    candidate_total_length = candidate_info.total_length
                    examples.append(
                        LearnedRoundControllerTotalLengthExample(
                            decision_id=decision_id,
                            observed_count=observed_count,
                            proposal_length_cap=proposal_length_cap,
                            remaining_generation_budget=remaining_generation_budget,
                            previous_round_state_label=previous_round_state_label,
                            prefix_logit_gaps=observed_proposal_logit_gaps,
                            observed_cumulative_accept_probabilities=(
                                observed_cumulative_accept_probabilities
                            ),
                            observed_prior_cumulative_accept_probabilities=(
                                observed_prior_cumulative_accept_probabilities
                            ),
                            observed_marginal_accept_probabilities=(
                                observed_marginal_accept_probabilities
                            ),
                            quality_adjustment=quality_adjustment,
                            stop_candidate_total_length=stop_candidate_total_length,
                            candidate_total_length=candidate_total_length,
                            candidate_realized_utility_ms=(
                                candidate_realized_utilities[candidate_total_length]
                            ),
                            candidate_realized_gain_vs_stop_ms=(
                                candidate_realized_utilities[candidate_total_length]
                                - stop_candidate_realized_utility_ms
                            ),
                            candidate_realized_future_draft_runtime_ms=(
                                candidate_realized_future_draft_runtimes_ms[
                                    candidate_total_length
                                ]
                            ),
                            candidate_realized_verify_runtime_ms=(
                                candidate_realized_verify_runtimes_ms[
                                    candidate_total_length
                                ]
                            ),
                            candidate_realized_runtime_aligned_ms=(
                                candidate_realized_runtime_aligned_values[
                                    candidate_total_length
                                ]
                            ),
                            candidate_realized_runtime_aligned_gain_vs_stop_ms=(
                                candidate_realized_runtime_aligned_values[
                                    candidate_total_length
                                ]
                                - stop_candidate_runtime_aligned_ms
                            ),
                            candidate_realized_target_only_baseline_ms=(
                                candidate_realized_target_only_baselines_ms[
                                    candidate_total_length
                                ]
                            ),
                            candidate_realized_wall_clock_runtime_ms=(
                                candidate_realized_wall_clock_runtimes_ms[
                                    candidate_total_length
                                ]
                            ),
                            candidate_realized_wall_clock_gain_vs_target_only_ms=(
                                candidate_realized_wall_clock_gains_vs_target_only_ms[
                                    candidate_total_length
                                ]
                            ),
                            candidate_baseline_score_ms=candidate_info.baseline_score_ms,
                            candidate_baseline_gain_vs_stop_ms=(
                                candidate_info.baseline_score_ms
                                - stop_candidate_baseline_score_ms
                            ),
                            candidate_verify_cost_ms=candidate_info.verify_cost_ms,
                            candidate_expected_emitted_tokens=(
                                candidate_info.expected_emitted_tokens
                            ),
                            best_total_length_label=best_total_length_label,
                            candidate_is_best_label=(
                                candidate_total_length == best_total_length_label
                            ),
                            accepted_count_full=accepted_count_full,
                            proposed_count_full=proposed_count_full,
                            features=build_learned_round_controller_total_length_feature_dict(
                                observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                                observed_count=observed_count,
                                proposal_length_cap=proposal_length_cap,
                                remaining_generation_budget=remaining_generation_budget,
                                previous_round_state_label=previous_round_state_label,
                                observed_cumulative_accept_probabilities=(
                                    observed_cumulative_accept_probabilities
                                ),
                                observed_prior_cumulative_accept_probabilities=(
                                    observed_prior_cumulative_accept_probabilities
                                ),
                                quality_adjustment=quality_adjustment,
                                stop_candidate_total_length=stop_candidate_total_length,
                                candidate_total_length=candidate_total_length,
                                candidate_cumulative_accept_probabilities=(
                                    candidate_info.cumulative_accept_probabilities
                                ),
                                candidate_expected_emitted_tokens=(
                                    candidate_info.expected_emitted_tokens
                                ),
                                stop_candidate_expected_emitted_tokens=(
                                    stop_candidate_expected_emitted_tokens
                                ),
                                candidate_verify_cost_ms=candidate_info.verify_cost_ms,
                                candidate_baseline_score_ms=(
                                    candidate_info.baseline_score_ms
                                ),
                                stop_candidate_baseline_score_ms=(
                                    stop_candidate_baseline_score_ms
                                ),
                                stop_candidate_verify_cost_ms=(
                                    stop_candidate_info.verify_cost_ms
                                ),
                            ),
                        )
                    )
            emitted_before_round += _round_emitted_token_count(trace)
    return examples


def build_learned_round_controller_total_length_candidate_infos(
    *,
    observed_proposal_logit_gaps: Sequence[float],
    observed_cumulative_accept_probabilities: Sequence[float],
    proposal_length_cap: int,
    remaining_generation_budget: int,
    previous_round_state_label: str,
    quality_adjustment: float,
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    draft_layer_variant_label: str,
    decode_config: DecodeConfig,
) -> tuple[list[LearnedRoundControllerCandidateInfo], str | None]:
    observed_count = len(observed_cumulative_accept_probabilities)
    if observed_count < 0:
        raise ValueError("observed_count must be >= 0.")
    if proposal_length_cap <= 0:
        return [], None

    acceptance_context_key: str | None = None
    candidate_infos: list[LearnedRoundControllerCandidateInfo] = []
    for total_length in range(max(1, observed_count), proposal_length_cap + 1):
        cumulative_accept_probabilities = list(observed_cumulative_accept_probabilities)
        for future_step_index in range(observed_count + 1, total_length + 1):
            if future_step_index == observed_count + 1 and observed_proposal_logit_gaps:
                future_accept_probability, future_context_key = (
                    _estimate_round_level_future_accept_probability_from_observed_gap(
                        previous_round_state_label=previous_round_state_label,
                        observed_step_index=observed_count,
                        observed_gap=float(observed_proposal_logit_gaps[-1]),
                        future_step_index=future_step_index,
                        quality_adjustment=quality_adjustment,
                        previous_cumulative_accept_probability=(
                            cumulative_accept_probabilities[-1]
                            if cumulative_accept_probabilities
                            else None
                        ),
                        acceptance_calibration_model=acceptance_calibration_model,
                        draft_layer_variant_label=draft_layer_variant_label,
                    )
                )
            else:
                future_accept_probability, future_context_key = (
                    _estimate_round_level_future_accept_probability(
                        previous_round_state_label=previous_round_state_label,
                        step_index=future_step_index,
                        quality_adjustment=quality_adjustment,
                        previous_cumulative_accept_probability=(
                            cumulative_accept_probabilities[-1]
                            if cumulative_accept_probabilities
                            else None
                        ),
                        acceptance_calibration_model=acceptance_calibration_model,
                        draft_layer_variant_label=draft_layer_variant_label,
                    )
                )
            cumulative_accept_probabilities.append(future_accept_probability)
            if acceptance_context_key is None:
                acceptance_context_key = future_context_key

        expected_emitted_tokens = _expected_round_emitted_tokens(
            cumulative_accept_probabilities=cumulative_accept_probabilities,
            total_length=total_length,
            remaining_generation_budget=remaining_generation_budget,
        )
        verify_cost_ms = _resolve_verify_cost_ms_for_candidate(
            candidate_total_length=total_length,
            decode_config=decode_config,
        )
        baseline_score_ms = _score_round_level_candidate(
            cumulative_accept_probabilities=cumulative_accept_probabilities,
            total_length=total_length,
            observed_count=observed_count,
            remaining_generation_budget=remaining_generation_budget,
            decode_config=decode_config,
        )
        candidate_infos.append(
            LearnedRoundControllerCandidateInfo(
                total_length=total_length,
                cumulative_accept_probabilities=cumulative_accept_probabilities,
                expected_emitted_tokens=expected_emitted_tokens,
                verify_cost_ms=verify_cost_ms,
                baseline_score_ms=baseline_score_ms,
            )
        )
    return candidate_infos, acceptance_context_key


def build_learned_round_controller_target_only_candidate_info(
    *,
    decode_config: DecodeConfig,
) -> LearnedRoundControllerCandidateInfo:
    verify_cost_ms = _resolve_target_only_step_ms_for_candidate(
        decode_config=decode_config,
    )
    future_token_value_ms = decode_config.proposal_cost_model_future_token_value_ms
    if future_token_value_ms is None:
        raise RuntimeError(
            "Target-only candidate construction requires future-token value inputs."
        )
    expected_emitted_tokens = 1.0
    baseline_score_ms = (expected_emitted_tokens * float(future_token_value_ms)) - float(
        verify_cost_ms
    )
    return LearnedRoundControllerCandidateInfo(
        total_length=0,
        cumulative_accept_probabilities=[],
        expected_emitted_tokens=expected_emitted_tokens,
        verify_cost_ms=float(verify_cost_ms),
        baseline_score_ms=float(baseline_score_ms),
    )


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
        validation_count = max(
            1,
            min(len(examples) - 1, int(len(examples) * validation_fraction)),
        )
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
        "objective_type": "binary_continue",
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
        prediction_mode="binary_continue_probability",
        threshold=threshold,
        target_mean=None,
        target_std=None,
        training_summary=training_summary,
        weights=_serialize_model_weights(
            model=model,
            model_type=model_type,
        ),
    )


def fit_learned_round_controller_total_length(
    *,
    examples: list[LearnedRoundControllerTotalLengthExample],
    model_type: LearnedRoundControllerModelType,
    target_mode: LearnedRoundControllerTotalLengthTargetMode = "gain_vs_stop",
    training_style: LearnedRoundControllerTotalLengthTrainingStyle = "regression",
    selector_regret_weight: float = LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT,
    hidden_dim: int = 8,
    seed: int = 7,
    epochs: int = 200,
    learning_rate: float = 0.05,
    validation_fraction: float = 0.25,
) -> LearnedRoundControllerArtifact:
    if not examples:
        raise ValueError("Expected at least one learned total-length controller example.")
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
    if selector_regret_weight < 0.0:
        raise ValueError("selector_regret_weight must be >= 0.")
    if target_mode not in {
        "utility_proxy",
        "gain_vs_stop",
        "runtime_aligned",
        "wall_clock_aligned",
    }:
        raise ValueError(f"Unsupported total-length target mode: {target_mode}")
    if training_style not in {
        "regression",
        "action_selector",
        "action_selector_cost_sensitive",
        "action_selector_hybrid",
    }:
        raise ValueError(
            f"Unsupported total-length training style: {training_style}"
        )

    feature_names = list(LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES)
    grouped_examples = _group_total_length_examples_by_decision(examples)
    decision_ids = list(grouped_examples)
    random.Random(seed).shuffle(decision_ids)

    validation_decision_count = 0
    if len(decision_ids) >= 4 and validation_fraction > 0.0:
        validation_decision_count = max(
            1,
            min(len(decision_ids) - 1, int(len(decision_ids) * validation_fraction)),
        )
    train_decision_ids = decision_ids[: len(decision_ids) - validation_decision_count]
    val_decision_ids = decision_ids[len(decision_ids) - validation_decision_count :]

    train_examples = [
        example
        for decision_id in train_decision_ids
        for example in grouped_examples[decision_id]
    ]
    val_examples = [
        example
        for decision_id in val_decision_ids
        for example in grouped_examples[decision_id]
    ]
    train_rows = [
        [float(example.features[name]) for name in feature_names] for example in train_examples
    ]
    val_rows = [
        [float(example.features[name]) for name in feature_names] for example in val_examples
    ]
    train_targets = [
        _resolve_total_length_target_value(example, target_mode=target_mode)
        for example in train_examples
    ]
    val_targets = [
        _resolve_total_length_target_value(example, target_mode=target_mode)
        for example in val_examples
    ]

    feature_means, feature_stds = _compute_feature_normalization(train_rows)
    train_tensor = _standardize_feature_rows(train_rows, feature_means, feature_stds)
    val_tensor = _standardize_feature_rows(val_rows, feature_means, feature_stds)
    target_mean: float | None = None
    target_std: float | None = None
    train_target_tensor: torch.Tensor | None = None
    val_target_tensor: torch.Tensor | None = None
    if training_style == "regression":
        target_mean, target_std = _compute_target_normalization(train_targets)
        train_target_tensor = _standardize_target_values(
            train_targets,
            target_mean=target_mean,
            target_std=target_std,
        )
        val_target_tensor = (
            _standardize_target_values(
                val_targets,
                target_mean=target_mean,
                target_std=target_std,
            )
            if val_targets
            else None
        )

    torch.manual_seed(seed)
    model = _build_training_model(
        model_type=model_type,
        input_dim=len(feature_names),
        hidden_dim=hidden_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_state_dict = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    best_validation_loss = float("inf")
    final_train_loss = 0.0
    final_validation_loss: float | None = None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        if training_style == "regression":
            if train_target_tensor is None:
                raise RuntimeError("Regression training requires target tensors.")
            predictions = model(train_tensor)
            loss = loss_fn(predictions, train_target_tensor)
            loss.backward()
            optimizer.step()
            final_train_loss = float(loss.item())
        else:
            train_loss = _compute_action_selector_group_loss(
                model=model,
                feature_names=feature_names,
                feature_means=feature_means,
                feature_stds=feature_stds,
                grouped_examples=[
                    grouped_examples[decision_id] for decision_id in train_decision_ids
                ],
                target_mode=target_mode,
                training_style=training_style,
                selector_regret_weight=selector_regret_weight,
            )
            train_loss.backward()
            optimizer.step()
            final_train_loss = float(train_loss.item())

        if training_style == "regression":
            if val_target_tensor is None:
                continue
            model.eval()
            with torch.no_grad():
                validation_predictions = model(val_tensor)
                validation_loss = float(
                    loss_fn(validation_predictions, val_target_tensor).item()
                )
            final_validation_loss = validation_loss
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_state_dict = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
        else:
            if not val_decision_ids:
                continue
            model.eval()
            with torch.no_grad():
                validation_loss_tensor = _compute_action_selector_group_loss(
                    model=model,
                    feature_names=feature_names,
                    feature_means=feature_means,
                    feature_stds=feature_stds,
                    grouped_examples=[
                        grouped_examples[decision_id] for decision_id in val_decision_ids
                    ],
                    target_mode=target_mode,
                    training_style=training_style,
                    selector_regret_weight=selector_regret_weight,
                )
            validation_loss = float(validation_loss_tensor.item())
            final_validation_loss = validation_loss
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_state_dict = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }

    model.load_state_dict(best_state_dict)
    model.eval()

    if training_style == "regression":
        if target_mean is None or target_std is None:
            raise RuntimeError("Regression training requires target normalization.")
        train_predictions = _predict_regression_values(
            model,
            train_tensor,
            target_mean=target_mean,
            target_std=target_std,
        )
        validation_predictions = _predict_regression_values(
            model,
            val_tensor,
            target_mean=target_mean,
            target_std=target_std,
        )
    else:
        train_predictions = _predict_scalar_outputs(model, train_tensor)
        validation_predictions = _predict_scalar_outputs(model, val_tensor)
    train_metrics = _evaluate_total_length_selection_metrics(
        examples=train_examples,
        predicted_scores=train_predictions,
        target_mode=target_mode,
    )
    validation_metrics = _evaluate_total_length_selection_metrics(
        examples=val_examples,
        predicted_scores=validation_predictions,
        target_mode=target_mode,
    )

    training_summary = {
        "objective_type": _resolve_total_length_objective_type(
            target_mode=target_mode,
            training_style=training_style,
        ),
        "target_mode": target_mode,
        "training_style": training_style,
        "selector_loss_type": _resolve_total_length_selector_loss_type(
            training_style
        ),
        "selector_regret_weight": (
            round(selector_regret_weight, 6)
            if training_style == "action_selector_hybrid"
            else None
        ),
        "example_count": len(examples),
        "decision_count": len(grouped_examples),
        "train_example_count": len(train_examples),
        "validation_example_count": len(val_examples),
        "train_decision_count": len(train_decision_ids),
        "validation_decision_count": len(val_decision_ids),
        "candidate_count_histogram": dict(
            sorted(
                Counter(len(group) for group in grouped_examples.values()).items(),
                key=lambda item: item[0],
            )
        ),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "hidden_dim": hidden_dim if model_type == "mlp" else None,
        "target_mean": (
            None if target_mean is None else round(target_mean, 6)
        ),
        "target_std": (
            None if target_std is None else round(target_std, 6)
        ),
        "final_train_loss": round(final_train_loss, 6),
        "final_validation_loss": (
            None if final_validation_loss is None else round(final_validation_loss, 6)
        ),
        "train_selection_accuracy": round(train_metrics.selection_accuracy, 6),
        "validation_selection_accuracy": (
            None
            if validation_metrics.decision_count == 0
            else round(validation_metrics.selection_accuracy, 6)
        ),
        "train_policy_gain_ms": round(train_metrics.mean_policy_gain_ms, 6),
        "validation_policy_gain_ms": (
            None
            if validation_metrics.decision_count == 0
            else round(validation_metrics.mean_policy_gain_ms, 6)
        ),
        "train_oracle_policy_gain_ms": round(
            train_metrics.mean_oracle_policy_gain_ms,
            6,
        ),
        "validation_oracle_policy_gain_ms": (
            None
            if validation_metrics.decision_count == 0
            else round(validation_metrics.mean_oracle_policy_gain_ms, 6)
        ),
        "train_regret_ms": round(train_metrics.mean_regret_ms, 6),
        "validation_regret_ms": (
            None
            if validation_metrics.decision_count == 0
            else round(validation_metrics.mean_regret_ms, 6)
        ),
        "train_selected_target_ms": round(train_metrics.mean_selected_value_ms, 6),
        "validation_selected_target_ms": (
            None
            if validation_metrics.decision_count == 0
            else round(validation_metrics.mean_selected_value_ms, 6)
        ),
    }
    return LearnedRoundControllerArtifact(
        artifact_type=LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
        model_type=model_type,
        feature_names=feature_names,
        feature_means=feature_means,
        feature_stds=feature_stds,
        prediction_mode=(
            "candidate_action_logit"
            if training_style
            in {
                "action_selector",
                "action_selector_cost_sensitive",
                "action_selector_hybrid",
            }
            else "candidate_utility_ms"
        ),
        threshold=None,
        target_mean=target_mean,
        target_std=target_std,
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
        "objective_type": "binary_continue",
        "model_type": model_type,
        "feature_names": list(LEARNED_ROUND_CONTROLLER_FEATURE_NAMES),
        "summary": {
            "example_count": len(examples),
            "positive_label_count": int(positive_count),
            "positive_label_ratio": (
                round(positive_count / len(examples), 6) if examples else None
            ),
            "utility_delta_ms_mean": (
                round(sum(utility_deltas) / len(utility_deltas), 6)
                if utility_deltas
                else None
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


def build_learned_round_controller_total_length_dataset_payload(
    *,
    examples: list[LearnedRoundControllerTotalLengthExample],
    model_type: LearnedRoundControllerModelType,
    target_mode: LearnedRoundControllerTotalLengthTargetMode = "utility_proxy",
    training_style: LearnedRoundControllerTotalLengthTrainingStyle = "regression",
    selector_regret_weight: float = LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT,
) -> dict[str, Any]:
    grouped_examples = _group_total_length_examples_by_decision(examples)
    oracle_total_length_by_decision = {
        decision_id: _resolve_total_length_oracle_example(
            group,
            target_mode=target_mode,
        ).candidate_total_length
        for decision_id, group in grouped_examples.items()
    }
    objective_type = _resolve_total_length_objective_type(
        target_mode=target_mode,
        training_style=training_style,
    )
    return {
        "artifact_type": LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
        "analysis_style": "learned_round_controller_total_length_training_examples",
        "objective_type": objective_type,
        "model_type": model_type,
        "feature_names": list(LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES),
        "summary": {
            "example_count": len(examples),
            "decision_count": len(grouped_examples),
            "target_mode": target_mode,
            "training_style": training_style,
            "selector_loss_type": _resolve_total_length_selector_loss_type(
                training_style
            ),
            "selector_regret_weight": (
                round(selector_regret_weight, 6)
                if training_style == "action_selector_hybrid"
                else None
            ),
            "candidate_count_histogram": dict(
                sorted(
                    Counter(len(group) for group in grouped_examples.values()).items(),
                    key=lambda item: item[0],
                )
            ),
            "best_total_length_histogram": dict(
                sorted(
                    Counter(
                        oracle_total_length_by_decision[decision_id]
                        for decision_id in grouped_examples
                    ).items(),
                    key=lambda item: item[0],
                )
            ),
            "candidate_realized_utility_ms_mean": (
                round(
                    sum(example.candidate_realized_utility_ms for example in examples)
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_gain_vs_stop_ms_mean": (
                round(
                    sum(example.candidate_realized_gain_vs_stop_ms for example in examples)
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_future_draft_runtime_ms_mean": (
                round(
                    sum(
                        example.candidate_realized_future_draft_runtime_ms
                        for example in examples
                    )
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_verify_runtime_ms_mean": (
                round(
                    sum(example.candidate_realized_verify_runtime_ms for example in examples)
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_runtime_aligned_ms_mean": (
                round(
                    sum(example.candidate_realized_runtime_aligned_ms for example in examples)
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_runtime_aligned_gain_vs_stop_ms_mean": (
                round(
                    sum(
                        example.candidate_realized_runtime_aligned_gain_vs_stop_ms
                        for example in examples
                    )
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_target_only_baseline_ms_mean": (
                round(
                    sum(
                        example.candidate_realized_target_only_baseline_ms
                        for example in examples
                    )
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_wall_clock_runtime_ms_mean": (
                round(
                    sum(
                        example.candidate_realized_wall_clock_runtime_ms
                        for example in examples
                    )
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_realized_wall_clock_gain_vs_target_only_ms_mean": (
                round(
                    sum(
                        example.candidate_realized_wall_clock_gain_vs_target_only_ms
                        for example in examples
                    )
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
            "candidate_baseline_score_ms_mean": (
                round(
                    sum(example.candidate_baseline_score_ms for example in examples)
                    / len(examples),
                    6,
                )
                if examples
                else None
            ),
        },
        "examples": [
            {
                "decision_id": example.decision_id,
                "observed_count": example.observed_count,
                "proposal_length_cap": example.proposal_length_cap,
                "remaining_generation_budget": example.remaining_generation_budget,
                "previous_round_state_label": example.previous_round_state_label,
                "prefix_logit_gaps": example.prefix_logit_gaps,
                "observed_cumulative_accept_probabilities": (
                    example.observed_cumulative_accept_probabilities
                ),
                "observed_prior_cumulative_accept_probabilities": (
                    example.observed_prior_cumulative_accept_probabilities
                ),
                "observed_marginal_accept_probabilities": (
                    example.observed_marginal_accept_probabilities
                ),
                "quality_adjustment": round(example.quality_adjustment, 6),
                "stop_candidate_total_length": example.stop_candidate_total_length,
                "candidate_total_length": example.candidate_total_length,
                "candidate_realized_utility_ms": round(
                    example.candidate_realized_utility_ms,
                    6,
                ),
                "candidate_realized_gain_vs_stop_ms": round(
                    example.candidate_realized_gain_vs_stop_ms,
                    6,
                ),
                "candidate_realized_future_draft_runtime_ms": round(
                    example.candidate_realized_future_draft_runtime_ms,
                    6,
                ),
                "candidate_realized_verify_runtime_ms": round(
                    example.candidate_realized_verify_runtime_ms,
                    6,
                ),
                "candidate_realized_runtime_aligned_ms": round(
                    example.candidate_realized_runtime_aligned_ms,
                    6,
                ),
                "candidate_realized_runtime_aligned_gain_vs_stop_ms": round(
                    example.candidate_realized_runtime_aligned_gain_vs_stop_ms,
                    6,
                ),
                "candidate_realized_target_only_baseline_ms": round(
                    example.candidate_realized_target_only_baseline_ms,
                    6,
                ),
                "candidate_realized_wall_clock_runtime_ms": round(
                    example.candidate_realized_wall_clock_runtime_ms,
                    6,
                ),
                "candidate_realized_wall_clock_gain_vs_target_only_ms": round(
                    example.candidate_realized_wall_clock_gain_vs_target_only_ms,
                    6,
                ),
                "candidate_baseline_score_ms": round(
                    example.candidate_baseline_score_ms,
                    6,
                ),
                "candidate_baseline_gain_vs_stop_ms": round(
                    example.candidate_baseline_gain_vs_stop_ms,
                    6,
                ),
                "candidate_verify_cost_ms": round(
                    example.candidate_verify_cost_ms,
                    6,
                ),
                "candidate_expected_emitted_tokens": round(
                    example.candidate_expected_emitted_tokens,
                    6,
                ),
                "best_total_length_label": oracle_total_length_by_decision[
                    example.decision_id
                ],
                "candidate_is_best_label": (
                    example.candidate_total_length
                    == oracle_total_length_by_decision[example.decision_id]
                ),
                "accepted_count_full": example.accepted_count_full,
                "proposed_count_full": example.proposed_count_full,
                "features": {
                    key: round(value, 6) for key, value in example.features.items()
                },
            }
            for example in examples
        ],
    }


def _group_total_length_examples_by_decision(
    examples: list[LearnedRoundControllerTotalLengthExample],
) -> dict[str, list[LearnedRoundControllerTotalLengthExample]]:
    grouped: dict[str, list[LearnedRoundControllerTotalLengthExample]] = defaultdict(list)
    for example in examples:
        grouped[example.decision_id].append(example)
    return grouped


def _resolve_total_length_target_value(
    example: LearnedRoundControllerTotalLengthExample,
    *,
    target_mode: LearnedRoundControllerTotalLengthTargetMode,
) -> float:
    if target_mode == "utility_proxy":
        return float(example.candidate_realized_utility_ms)
    if target_mode == "gain_vs_stop":
        return float(example.candidate_realized_gain_vs_stop_ms)
    if target_mode == "runtime_aligned":
        return float(example.candidate_realized_runtime_aligned_gain_vs_stop_ms)
    if target_mode == "wall_clock_aligned":
        return float(example.candidate_realized_wall_clock_gain_vs_target_only_ms)
    raise ValueError(f"Unsupported total-length target mode: {target_mode}")


def _resolve_total_length_oracle_example(
    examples: Sequence[LearnedRoundControllerTotalLengthExample],
    *,
    target_mode: LearnedRoundControllerTotalLengthTargetMode,
) -> LearnedRoundControllerTotalLengthExample:
    if not examples:
        raise ValueError("Expected at least one total-length example.")
    return max(
        examples,
        key=lambda example: (
            _resolve_total_length_target_value(example, target_mode=target_mode),
            -example.candidate_total_length,
        ),
    )


def _resolve_total_length_oracle_index(
    examples: Sequence[LearnedRoundControllerTotalLengthExample],
    *,
    target_mode: LearnedRoundControllerTotalLengthTargetMode,
) -> int:
    oracle_example = _resolve_total_length_oracle_example(
        examples,
        target_mode=target_mode,
    )
    for index, example in enumerate(examples):
        if example.candidate_total_length == oracle_example.candidate_total_length:
            return index
    raise RuntimeError("Oracle example was not found in the candidate sequence.")


def _evaluate_total_length_selection_metrics(
    *,
    examples: list[LearnedRoundControllerTotalLengthExample],
    predicted_scores: list[float],
    target_mode: LearnedRoundControllerTotalLengthTargetMode,
) -> _GroupedSelectionMetrics:
    if not examples:
        return _GroupedSelectionMetrics(
            decision_count=0,
            selection_accuracy=0.0,
            mean_policy_gain_ms=0.0,
            mean_oracle_policy_gain_ms=0.0,
            mean_regret_ms=0.0,
            mean_selected_value_ms=0.0,
        )

    grouped_predictions: dict[str, list[tuple[LearnedRoundControllerTotalLengthExample, float]]] = (
        defaultdict(list)
    )
    for example, predicted_score in zip(
        examples,
        predicted_scores,
        strict=False,
    ):
        grouped_predictions[example.decision_id].append((example, predicted_score))

    correct_count = 0
    policy_gains_ms: list[float] = []
    oracle_policy_gains_ms: list[float] = []
    regrets_ms: list[float] = []
    selected_utilities_ms: list[float] = []

    for group in grouped_predictions.values():
        selected_example, _ = max(
            group,
            key=lambda item: (item[1], -item[0].candidate_total_length),
        )
        oracle_example = _resolve_total_length_oracle_example(
            [item[0] for item in group],
            target_mode=target_mode,
        )
        stop_example = next(
            item[0]
            for item in group
            if item[0].candidate_total_length == item[0].stop_candidate_total_length
        )
        if selected_example.candidate_total_length == oracle_example.candidate_total_length:
            correct_count += 1
        selected_value_ms = _resolve_total_length_target_value(
            selected_example,
            target_mode=target_mode,
        )
        oracle_value_ms = _resolve_total_length_target_value(
            oracle_example,
            target_mode=target_mode,
        )
        stop_value_ms = _resolve_total_length_target_value(
            stop_example,
            target_mode=target_mode,
        )
        selected_utilities_ms.append(selected_value_ms)
        policy_gains_ms.append(selected_value_ms - stop_value_ms)
        oracle_policy_gains_ms.append(oracle_value_ms - stop_value_ms)
        regrets_ms.append(oracle_value_ms - selected_value_ms)

    decision_count = len(grouped_predictions)
    return _GroupedSelectionMetrics(
        decision_count=decision_count,
        selection_accuracy=correct_count / decision_count,
        mean_policy_gain_ms=_mean_or_default(policy_gains_ms, default=0.0),
        mean_oracle_policy_gain_ms=_mean_or_default(
            oracle_policy_gains_ms,
            default=0.0,
        ),
        mean_regret_ms=_mean_or_default(regrets_ms, default=0.0),
        mean_selected_value_ms=_mean_or_default(selected_utilities_ms, default=0.0),
    )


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
        + (1 if trace.target_only_token_id is not None else 0)
    )


def _estimate_observed_cumulative_accept_probabilities(
    *,
    observed_proposal_logit_gaps: Sequence[float],
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    draft_layer_variant_label: str,
    previous_round_state_label: str,
) -> list[float]:
    observed_probabilities: list[float] = []
    for step_index, proposal_logit_gap in enumerate(observed_proposal_logit_gaps, start=1):
        estimated_accept_probability = acceptance_calibration_model.estimate_accept_probability(
            gap=float(proposal_logit_gap),
            layer_variant_label=draft_layer_variant_label,
            previous_round_state_label=previous_round_state_label,
            step_index=step_index,
        )
        observed_probabilities.append(
            _clamp_cumulative_accept_probability(
                probability=estimated_accept_probability,
                previous_cumulative_accept_probability=(
                    observed_probabilities[-1] if observed_probabilities else None
                ),
            )
        )
    return observed_probabilities


def _estimate_prior_cumulative_accept_probabilities(
    *,
    observed_count: int,
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    draft_layer_variant_label: str,
    previous_round_state_label: str,
) -> list[float]:
    prior_probabilities: list[float] = []
    for step_index in range(1, observed_count + 1):
        prior_accept_probability = acceptance_calibration_model.prior_accept_probability(
            layer_variant_label=draft_layer_variant_label,
            previous_round_state_label=previous_round_state_label,
            step_index=step_index,
        )
        prior_probabilities.append(
            _clamp_cumulative_accept_probability(
                probability=prior_accept_probability,
                previous_cumulative_accept_probability=(
                    prior_probabilities[-1] if prior_probabilities else None
                ),
            )
        )
    return prior_probabilities


def _resolve_round_level_quality_adjustment(
    *,
    observed_cumulative_accept_probabilities: Sequence[float],
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    decode_config: DecodeConfig,
    draft_layer_variant_label: str,
    previous_round_state_label: str,
) -> float:
    quality_weight = decode_config.proposal_cost_model_observed_quality_weight
    if quality_weight <= 0.0:
        return 0.0
    if not observed_cumulative_accept_probabilities:
        return 0.0

    weighted_residual_total = 0.0
    total_weight = 0.0
    for step_index, observed_accept_probability in enumerate(
        observed_cumulative_accept_probabilities,
        start=1,
    ):
        prior_accept_probability = acceptance_calibration_model.prior_accept_probability(
            layer_variant_label=draft_layer_variant_label,
            previous_round_state_label=previous_round_state_label,
            step_index=step_index,
        )
        step_weight = float(step_index)
        weighted_residual_total += step_weight * (
            _probability_to_logit(observed_accept_probability)
            - _probability_to_logit(prior_accept_probability)
        )
        total_weight += step_weight
    if total_weight <= 0.0:
        return 0.0
    return float(quality_weight) * (weighted_residual_total / total_weight)


def _estimate_round_level_future_accept_probability(
    *,
    previous_round_state_label: str,
    step_index: int,
    quality_adjustment: float,
    previous_cumulative_accept_probability: float | None,
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    draft_layer_variant_label: str,
) -> tuple[float, str | None]:
    future_prior = acceptance_calibration_model.prior_accept_probability(
        layer_variant_label=draft_layer_variant_label,
        previous_round_state_label=previous_round_state_label,
        step_index=step_index,
    )
    adjusted_future_prior = _shift_probability_by_logit(
        probability=future_prior,
        logit_shift=quality_adjustment,
    )
    adjusted_future_prior = _clamp_cumulative_accept_probability(
        probability=adjusted_future_prior,
        previous_cumulative_accept_probability=previous_cumulative_accept_probability,
    )
    return adjusted_future_prior, None


def _estimate_round_level_future_accept_probability_from_observed_gap(
    *,
    previous_round_state_label: str,
    observed_step_index: int,
    observed_gap: float,
    future_step_index: int,
    quality_adjustment: float,
    previous_cumulative_accept_probability: float | None,
    acceptance_calibration_model: GapAcceptanceCalibrationModel,
    draft_layer_variant_label: str,
) -> tuple[float, str | None]:
    adjusted_future_prior, _ = _estimate_round_level_future_accept_probability(
        previous_round_state_label=previous_round_state_label,
        step_index=future_step_index,
        quality_adjustment=quality_adjustment,
        previous_cumulative_accept_probability=previous_cumulative_accept_probability,
        acceptance_calibration_model=acceptance_calibration_model,
        draft_layer_variant_label=draft_layer_variant_label,
    )
    direct_next_step_probability = (
        acceptance_calibration_model.estimate_next_step_accept_probability_from_observed_gap(
            gap=observed_gap,
            layer_variant_label=draft_layer_variant_label,
            previous_round_state_label=previous_round_state_label,
            observed_step_index=observed_step_index,
            fallback_prior_probability=adjusted_future_prior,
        )
    )
    return (
        _clamp_cumulative_accept_probability(
            probability=min(1.0, max(0.0, direct_next_step_probability)),
            previous_cumulative_accept_probability=previous_cumulative_accept_probability,
        ),
        None,
    )


def _expected_round_emitted_tokens(
    *,
    cumulative_accept_probabilities: Sequence[float],
    total_length: int,
    remaining_generation_budget: int,
) -> float:
    if total_length <= 0:
        return 0.0
    if len(cumulative_accept_probabilities) != total_length:
        raise ValueError("Expected one cumulative acceptance probability per position.")

    previous_cumulative_accept_probability = 1.0
    expected_emitted_tokens = 0.0
    for step_index, cumulative_accept_probability in enumerate(
        cumulative_accept_probabilities,
        start=1,
    ):
        rejection_probability = (
            previous_cumulative_accept_probability - cumulative_accept_probability
        )
        expected_emitted_tokens += rejection_probability * step_index
        previous_cumulative_accept_probability = cumulative_accept_probability
    extra_bonus = 1 if total_length < remaining_generation_budget else 0
    expected_emitted_tokens += previous_cumulative_accept_probability * (
        total_length + extra_bonus
    )
    return expected_emitted_tokens


def _score_round_level_candidate(
    *,
    cumulative_accept_probabilities: Sequence[float],
    total_length: int,
    observed_count: int,
    remaining_generation_budget: int,
    decode_config: DecodeConfig,
) -> float:
    draft_append_ms = decode_config.proposal_cost_model_draft_append_ms
    future_token_value_ms = decode_config.proposal_cost_model_future_token_value_ms
    if draft_append_ms is None or future_token_value_ms is None:
        raise RuntimeError(
            "Round-level cost-model controller is missing draft or token-value inputs."
        )
    expected_emitted_tokens = _expected_round_emitted_tokens(
        cumulative_accept_probabilities=cumulative_accept_probabilities,
        total_length=total_length,
        remaining_generation_budget=remaining_generation_budget,
    )
    future_draft_append_calls = max(0, total_length - observed_count)
    expected_round_cost_ms = (
        _resolve_verify_cost_ms_for_candidate(
            candidate_total_length=total_length,
            decode_config=decode_config,
        )
        + future_draft_append_calls * float(draft_append_ms)
    )
    return (expected_emitted_tokens * float(future_token_value_ms)) - expected_round_cost_ms


def _clamp_cumulative_accept_probability(
    *,
    probability: float,
    previous_cumulative_accept_probability: float | None,
) -> float:
    clamped_probability = min(1.0, max(0.0, float(probability)))
    if previous_cumulative_accept_probability is None:
        return clamped_probability
    return min(clamped_probability, float(previous_cumulative_accept_probability))


def _shift_probability_by_logit(
    *,
    probability: float,
    logit_shift: float,
) -> float:
    if logit_shift == 0.0:
        return min(1.0, max(0.0, float(probability)))
    shifted_logit = _probability_to_logit(probability) + float(logit_shift)
    return 1.0 / (1.0 + math.exp(-shifted_logit))


def _probability_to_logit(probability: float) -> float:
    epsilon = 1e-6
    clamped_probability = min(1.0 - epsilon, max(epsilon, float(probability)))
    return math.log(clamped_probability / (1.0 - clamped_probability))


def _marginal_accept_probabilities_from_cumulative(
    cumulative_accept_probabilities: Sequence[float],
) -> list[float]:
    marginal_probabilities: list[float] = []
    previous_cumulative = 1.0
    for cumulative_probability in cumulative_accept_probabilities:
        cumulative_probability = min(1.0, max(0.0, float(cumulative_probability)))
        if previous_cumulative <= 1e-12:
            marginal_probabilities.append(0.0)
        else:
            marginal_probabilities.append(
                min(1.0, max(0.0, cumulative_probability / previous_cumulative))
            )
        previous_cumulative = cumulative_probability
    return marginal_probabilities


def _summarize_gap_features(
    sanitized_gaps: Sequence[float],
) -> tuple[float, float, float, float, float, float, float]:
    if not sanitized_gaps:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    last_gap = float(sanitized_gaps[-1])
    mean_gap = sum(sanitized_gaps) / len(sanitized_gaps)
    min_gap = min(sanitized_gaps)
    max_gap = max(sanitized_gaps)
    gap_variance = sum((gap - mean_gap) ** 2 for gap in sanitized_gaps) / len(
        sanitized_gaps
    )
    gap_std = math.sqrt(gap_variance)
    gap_span = max_gap - min_gap
    gap_trend = last_gap - float(sanitized_gaps[0])
    return (
        float(last_gap),
        float(mean_gap),
        float(min_gap),
        float(max_gap),
        float(gap_std),
        float(gap_span),
        float(gap_trend),
    )


def _summarize_probability_series(
    probabilities: Sequence[float],
) -> tuple[float, float, float, float]:
    if not probabilities:
        return 0.0, 0.0, 0.0, 0.0
    sanitized = [min(1.0, max(0.0, float(value))) for value in probabilities]
    return (
        float(sanitized[-1]),
        float(sum(sanitized) / len(sanitized)),
        float(min(sanitized)),
        float(sanitized[-1] - sanitized[0]),
    )


def _summarize_logit_residual_series(
    observed_probabilities: Sequence[float],
    prior_probabilities: Sequence[float],
) -> tuple[float, float, float, float]:
    if len(observed_probabilities) != len(prior_probabilities):
        raise ValueError(
            "Expected observed and prior probability series to have the same length."
        )
    if not observed_probabilities:
        return 0.0, 0.0, 0.0, 0.0
    residuals = [
        _probability_to_logit(observed_probability)
        - _probability_to_logit(prior_probability)
        for observed_probability, prior_probability in zip(
            observed_probabilities,
            prior_probabilities,
            strict=False,
        )
    ]
    return (
        float(residuals[-1]),
        float(sum(residuals) / len(residuals)),
        float(min(residuals)),
        float(residuals[-1] - residuals[0]),
    )


def _summarize_probability_residual_series(
    observed_probabilities: Sequence[float],
    prior_probabilities: Sequence[float],
) -> tuple[float, float, float, float]:
    if len(observed_probabilities) != len(prior_probabilities):
        raise ValueError(
            "Expected observed and prior probability series to have the same length."
        )
    if not observed_probabilities:
        return 0.0, 0.0, 0.0, 0.0
    residuals = [
        min(1.0, max(0.0, float(observed_probability)))
        - min(1.0, max(0.0, float(prior_probability)))
        for observed_probability, prior_probability in zip(
            observed_probabilities,
            prior_probabilities,
            strict=False,
        )
    ]
    return (
        float(residuals[-1]),
        float(sum(residuals) / len(residuals)),
        float(min(residuals)),
        float(residuals[-1] - residuals[0]),
    )


def _realized_round_candidate_utility_ms(
    *,
    observed_count: int,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
    decode_config: DecodeConfig,
) -> float:
    if candidate_total_length == 0:
        future_token_value_ms = decode_config.proposal_cost_model_future_token_value_ms
        if future_token_value_ms is None:
            raise RuntimeError(
                "Learned round controller example building requires token-value inputs."
            )
        return float(future_token_value_ms) - _resolve_target_only_step_ms_for_candidate(
            decode_config=decode_config,
        )
    return _realized_one_step_utility_ms(
        observed_count=observed_count,
        candidate_total_length=candidate_total_length,
        accepted_count_full=accepted_count_full,
        remaining_generation_budget=remaining_generation_budget,
        decode_config=decode_config,
    )


def _realized_round_candidate_runtime_aligned_ms(
    *,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
    realized_future_draft_runtime_ms: float,
    realized_verify_runtime_ms: float,
    decode_config: DecodeConfig,
) -> float:
    future_token_value_ms = decode_config.proposal_cost_model_future_token_value_ms
    if future_token_value_ms is None:
        raise RuntimeError(
            "Learned round controller example building requires token-value inputs."
        )
    emitted_tokens = _realized_emitted_tokens_for_candidate(
        candidate_total_length=candidate_total_length,
        accepted_count_full=accepted_count_full,
        remaining_generation_budget=remaining_generation_budget,
    )
    return (emitted_tokens * float(future_token_value_ms)) - (
        float(realized_future_draft_runtime_ms) + float(realized_verify_runtime_ms)
    )


def _realized_round_candidate_target_only_baseline_ms(
    *,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
    decode_config: DecodeConfig,
) -> float:
    emitted_tokens = _realized_emitted_tokens_for_candidate(
        candidate_total_length=candidate_total_length,
        accepted_count_full=accepted_count_full,
        remaining_generation_budget=remaining_generation_budget,
    )
    return emitted_tokens * _resolve_target_only_step_ms_for_candidate(
        decode_config=decode_config,
    )


def _realized_round_candidate_wall_clock_runtime_ms(
    *,
    realized_future_draft_runtime_ms: float,
    realized_verify_runtime_ms: float,
) -> float:
    return float(realized_future_draft_runtime_ms) + float(realized_verify_runtime_ms)


def _realized_round_candidate_wall_clock_gain_vs_target_only_ms(
    *,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
    realized_future_draft_runtime_ms: float,
    realized_verify_runtime_ms: float,
    decode_config: DecodeConfig,
) -> float:
    return _realized_round_candidate_target_only_baseline_ms(
        candidate_total_length=candidate_total_length,
        accepted_count_full=accepted_count_full,
        remaining_generation_budget=remaining_generation_budget,
        decode_config=decode_config,
    ) - _realized_round_candidate_wall_clock_runtime_ms(
        realized_future_draft_runtime_ms=realized_future_draft_runtime_ms,
        realized_verify_runtime_ms=realized_verify_runtime_ms,
    )


def _realized_one_step_utility_ms(
    *,
    observed_count: int,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
    decode_config: DecodeConfig,
) -> float:
    if candidate_total_length == 0:
        future_token_value_ms = decode_config.proposal_cost_model_future_token_value_ms
        if future_token_value_ms is None:
            raise RuntimeError(
                "Learned round controller example building requires round cost inputs."
            )
        return float(future_token_value_ms) - _resolve_target_only_step_ms_for_candidate(
            decode_config=decode_config,
        )
    if candidate_total_length < 0:
        raise ValueError("candidate_total_length must be >= 0")
    if observed_count <= 0:
        raise ValueError("observed_count must be > 0")
    if candidate_total_length < observed_count:
        raise ValueError("candidate_total_length must be >= observed_count")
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
    future_draft_append_calls = max(0, candidate_total_length - observed_count)
    return (emitted_tokens * float(future_token_value_ms)) - (
        verify_cost_ms + future_draft_append_calls * float(draft_append_ms)
    )


def _resolve_realized_future_draft_runtime_ms(
    *,
    trace: RoundTrace,
    observed_count: int,
    candidate_total_length: int,
    decode_config: DecodeConfig,
) -> float:
    if candidate_total_length == 0:
        return 0.0
    if candidate_total_length < observed_count:
        raise ValueError("candidate_total_length must be >= observed_count")
    configured_append_ms = decode_config.proposal_cost_model_draft_append_ms
    continuation_runtimes_ms = trace.draft_token_continuation_runtimes_ms
    total_runtime_ms = 0.0
    for step_index in range(observed_count, candidate_total_length):
        runtime_index = step_index - 1
        measured_runtime_ms = (
            continuation_runtimes_ms[runtime_index]
            if runtime_index < len(continuation_runtimes_ms)
            else None
        )
        if measured_runtime_ms is None:
            if configured_append_ms is None:
                raise RuntimeError(
                    "Runtime-aligned total-length targets require draft append runtime inputs."
                )
            total_runtime_ms += float(configured_append_ms)
        else:
            total_runtime_ms += float(measured_runtime_ms)
    return total_runtime_ms


def _resolve_realized_verify_runtime_ms(
    *,
    trace: RoundTrace,
    candidate_total_length: int,
    decode_config: DecodeConfig,
) -> float:
    if candidate_total_length == 0:
        return _resolve_target_only_step_ms_for_candidate(decode_config=decode_config)
    if (
        candidate_total_length == len(trace.draft_token_ids)
        and trace.target_verify_runtime_ms is not None
    ):
        return float(trace.target_verify_runtime_ms)
    return _resolve_verify_cost_ms_for_candidate(
        candidate_total_length=candidate_total_length,
        decode_config=decode_config,
    )


def _realized_emitted_tokens_for_candidate(
    *,
    candidate_total_length: int,
    accepted_count_full: int,
    remaining_generation_budget: int,
) -> int:
    if candidate_total_length == 0:
        return 1
    if accepted_count_full >= candidate_total_length:
        extra_bonus = 1 if remaining_generation_budget > candidate_total_length else 0
        return candidate_total_length + extra_bonus
    return accepted_count_full + 1


def _resolve_verify_cost_ms_for_candidate(
    *,
    candidate_total_length: int,
    decode_config: DecodeConfig,
) -> float:
    if candidate_total_length == 0:
        return _resolve_target_only_step_ms_for_candidate(decode_config=decode_config)
    verify_ms_by_length = decode_config.proposal_cost_model_target_verify_ms_by_proposal_length
    if verify_ms_by_length:
        index = max(0, min(candidate_total_length - 1, len(verify_ms_by_length) - 1))
        return float(verify_ms_by_length[index])
    verify_ms = decode_config.proposal_cost_model_target_verify_ms
    if verify_ms is None:
        raise RuntimeError("Expected target verify cost inputs for learned controller.")
    return float(verify_ms)


def _resolve_target_only_step_ms_for_candidate(
    *,
    decode_config: DecodeConfig,
) -> float:
    if decode_config.proposal_cost_model_target_only_step_ms is not None:
        return float(decode_config.proposal_cost_model_target_only_step_ms)
    return _resolve_verify_cost_ms_for_candidate(
        candidate_total_length=1,
        decode_config=decode_config,
    )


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


def _compute_target_normalization(targets: list[float]) -> tuple[float, float]:
    mean = sum(targets) / len(targets)
    variance = sum((value - mean) ** 2 for value in targets) / len(targets)
    std = math.sqrt(variance)
    return float(mean), (1.0 if std <= 1e-8 else float(std))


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


def _standardize_target_values(
    values: list[float],
    *,
    target_mean: float,
    target_std: float,
) -> torch.Tensor:
    standardized = [
        [(float(value) - float(target_mean)) / float(target_std)] for value in values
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


def _predict_regression_values(
    model: nn.Module,
    features: torch.Tensor,
    *,
    target_mean: float,
    target_std: float,
) -> list[float]:
    if features.shape[0] == 0:
        return []
    with torch.no_grad():
        outputs = model(features).squeeze(-1)
    return [
        float(value.item()) * float(target_std) + float(target_mean) for value in outputs
    ]


def _predict_scalar_outputs(model: nn.Module, features: torch.Tensor) -> list[float]:
    if features.shape[0] == 0:
        return []
    with torch.no_grad():
        outputs = model(features).squeeze(-1)
    if outputs.ndim == 0:
        outputs = outputs.unsqueeze(0)
    return [float(value.item()) for value in outputs]


def _resolve_total_length_objective_type(
    *,
    target_mode: LearnedRoundControllerTotalLengthTargetMode,
    training_style: LearnedRoundControllerTotalLengthTrainingStyle,
) -> LearnedRoundControllerObjectiveType:
    if training_style == "action_selector":
        return "total_length_action_selector"
    if training_style == "action_selector_cost_sensitive":
        return "total_length_action_selector_cost_sensitive"
    if training_style == "action_selector_hybrid":
        return "total_length_action_selector_hybrid"
    if target_mode == "gain_vs_stop":
        return "total_length_gain_vs_stop"
    if target_mode == "runtime_aligned":
        return "total_length_runtime_aligned"
    if target_mode == "wall_clock_aligned":
        return "total_length_wall_clock_aligned"
    return "total_length_utility"


def _resolve_total_length_selector_loss_type(
    training_style: LearnedRoundControllerTotalLengthTrainingStyle,
) -> str | None:
    if training_style == "regression":
        return None
    if training_style == "action_selector":
        return "cross_entropy"
    if training_style == "action_selector_cost_sensitive":
        return "expected_regret"
    return "cross_entropy_plus_expected_regret"


def _compute_action_selector_group_loss(
    *,
    model: nn.Module,
    feature_names: Sequence[str],
    feature_means: Sequence[float],
    feature_stds: Sequence[float],
    grouped_examples: Sequence[Sequence[LearnedRoundControllerTotalLengthExample]],
    target_mode: LearnedRoundControllerTotalLengthTargetMode,
    training_style: LearnedRoundControllerTotalLengthTrainingStyle,
    selector_regret_weight: float = LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for examples in grouped_examples:
        if not examples:
            continue
        feature_rows = [
            [float(example.features[name]) for name in feature_names] for example in examples
        ]
        feature_tensor = _standardize_feature_rows(
            feature_rows,
            list(feature_means),
            list(feature_stds),
        )
        logits = model(feature_tensor).squeeze(-1)
        if logits.ndim == 0:
            logits = logits.unsqueeze(0)
        if training_style in {"action_selector", "action_selector_hybrid"}:
            oracle_index = _resolve_total_length_oracle_index(
                examples,
                target_mode=target_mode,
            )
            target_tensor = torch.tensor([oracle_index], dtype=torch.long)
            cross_entropy_loss = nn.functional.cross_entropy(
                logits.unsqueeze(0),
                target_tensor,
            )
            if training_style == "action_selector":
                losses.append(cross_entropy_loss)
                continue
        if training_style in {
            "action_selector_cost_sensitive",
            "action_selector_hybrid",
        }:
            target_values = torch.tensor(
                [
                    _resolve_total_length_target_value(
                        example,
                        target_mode=target_mode,
                    )
                    for example in examples
                ],
                dtype=logits.dtype,
                device=logits.device,
            )
            oracle_value = torch.max(target_values)
            regrets = oracle_value - target_values
            probabilities = torch.softmax(logits, dim=0)
            expected_regret_loss = torch.sum(probabilities * regrets)
            if training_style == "action_selector_cost_sensitive":
                losses.append(expected_regret_loss)
                continue
            losses.append(
                cross_entropy_loss + (selector_regret_weight * expected_regret_loss)
            )
            continue
        raise ValueError(
            "Action-selector group loss requires "
            "training_style to be action_selector, "
            "action_selector_cost_sensitive, or "
            "action_selector_hybrid."
        )
    if not losses:
        raise ValueError("Expected at least one non-empty action-selector training group.")
    return torch.stack(losses).mean()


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
