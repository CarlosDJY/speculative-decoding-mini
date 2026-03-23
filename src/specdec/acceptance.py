from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters.base import ModelAdapter
from .adapters.hf import HFModelAdapter
from .schemas import GenerationResult, RoundTrace

ACCEPTANCE_ARTIFACT_TYPE = "gap_acceptance_calibration_v2"
DEFAULT_ACCEPTANCE_CONTEXT_KEY = "default"
PROPOSAL_ROUND_STATE_START = "start"
PROPOSAL_ROUND_STATE_AFTER_FULL_ACCEPT = "after_full_accept"
PROPOSAL_ROUND_STATE_AFTER_ZERO_ACCEPT = "after_zero_accept"
PROPOSAL_ROUND_STATE_AFTER_LOW_ACCEPT = "after_low_accept"
PROPOSAL_ROUND_STATE_AFTER_PARTIAL_ACCEPT = "after_partial_accept"
PROPOSAL_ROUND_STATE_AFTER_SINGLE_STEP = "after_single_step"
_DEFAULT_BIN_PRIOR_PROBABILITY = 0.5


@dataclass(frozen=True)
class GapAcceptanceCalibrationContext:
    overall: dict[str, int]
    by_step: dict[str, dict[str, int]]
    bins_by_step: dict[str, dict[str, dict[str, int]]]
    next_step_by_observed_step: dict[str, dict[str, int]]
    next_step_bins_by_observed_step: dict[str, dict[str, dict[str, int]]]


@dataclass(frozen=True)
class GapAcceptanceCalibrationModel:
    artifact_type: str
    gap_bin_width: float
    max_gap: float
    smoothing_alpha: float
    min_bin_samples: int
    min_step_samples: int
    low_accept_max_accepted_tokens: int
    contexts: dict[str, GapAcceptanceCalibrationContext]

    @classmethod
    def load(cls, path: str | Path) -> GapAcceptanceCalibrationModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(payload)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> GapAcceptanceCalibrationModel:
        if "calibration" in payload and isinstance(payload["calibration"], dict):
            payload = payload["calibration"]
        artifact_type = str(payload.get("artifact_type", ""))
        if artifact_type != ACCEPTANCE_ARTIFACT_TYPE:
            raise ValueError(
                "Unsupported acceptance calibration artifact type: "
                f"{artifact_type!r}."
            )
        metadata = payload["metadata"]
        raw_contexts = payload.get("contexts")
        if not isinstance(raw_contexts, dict):
            raise ValueError("Acceptance calibration payload must contain `contexts`.")
        contexts: dict[str, GapAcceptanceCalibrationContext] = {}
        for context_key, raw_context in raw_contexts.items():
            contexts[str(context_key)] = GapAcceptanceCalibrationContext(
                overall=_normalize_count_payload(raw_context["overall"]),
                by_step=_normalize_step_count_payloads(raw_context.get("by_step", {})),
                bins_by_step=_normalize_step_bin_payloads(
                    raw_context.get("bins_by_step", {})
                ),
                next_step_by_observed_step=_normalize_step_count_payloads(
                    raw_context.get("next_step_by_observed_step", {})
                ),
                next_step_bins_by_observed_step=_normalize_step_bin_payloads(
                    raw_context.get("next_step_bins_by_observed_step", {})
                ),
            )
        if DEFAULT_ACCEPTANCE_CONTEXT_KEY not in contexts:
            raise ValueError(
                "Acceptance calibration payload must include the default context."
            )
        return cls(
            artifact_type=artifact_type,
            gap_bin_width=float(metadata["gap_bin_width"]),
            max_gap=float(metadata["max_gap"]),
            smoothing_alpha=float(metadata["smoothing_alpha"]),
            min_bin_samples=int(metadata["min_bin_samples"]),
            min_step_samples=int(metadata["min_step_samples"]),
            low_accept_max_accepted_tokens=int(
                metadata["low_accept_max_accepted_tokens"]
            ),
            contexts=contexts,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "artifact_type": self.artifact_type,
            "metadata": {
                "gap_bin_width": self.gap_bin_width,
                "max_gap": self.max_gap,
                "smoothing_alpha": self.smoothing_alpha,
                "min_bin_samples": self.min_bin_samples,
                "min_step_samples": self.min_step_samples,
                "low_accept_max_accepted_tokens": (
                    self.low_accept_max_accepted_tokens
                ),
            },
            "contexts": {
                context_key: {
                    "overall": dict(context.overall),
                    "by_step": json.loads(json.dumps(context.by_step)),
                    "bins_by_step": json.loads(json.dumps(context.bins_by_step)),
                    "next_step_by_observed_step": json.loads(
                        json.dumps(context.next_step_by_observed_step)
                    ),
                    "next_step_bins_by_observed_step": json.loads(
                        json.dumps(context.next_step_bins_by_observed_step)
                    ),
                }
                for context_key, context in self.contexts.items()
            },
        }

    def estimate_accept_probability(
        self,
        *,
        gap: float,
        layer_variant_label: str,
        previous_round_state_label: str,
        step_index: int,
    ) -> float:
        bin_key = str(self._gap_bin_index(gap))
        default_context = self.contexts[DEFAULT_ACCEPTANCE_CONTEXT_KEY]
        default_prior = self._smoothed_rate(
            default_context.overall,
            prior_probability=_DEFAULT_BIN_PRIOR_PROBABILITY,
        )
        for context_key in build_acceptance_context_lookup_order(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ):
            context = self.contexts.get(context_key)
            if context is None:
                continue
            step_prior = self._resolve_step_prior(
                context=context,
                step_index=step_index,
                fallback_prior=default_prior,
            )
            bin_payload = context.bins_by_step.get(str(int(step_index)), {}).get(bin_key)
            if (
                bin_payload is not None
                and int(bin_payload["sample_count"]) >= self.min_bin_samples
            ):
                return self._smoothed_rate(
                    bin_payload,
                    prior_probability=step_prior,
                )
            step_payload = context.by_step.get(str(int(step_index)))
            if (
                step_payload is not None
                and int(step_payload["sample_count"]) >= self.min_step_samples
            ):
                return step_prior
            return step_prior
        return default_prior

    def prior_accept_probability(
        self,
        *,
        layer_variant_label: str,
        previous_round_state_label: str,
        step_index: int,
    ) -> float:
        default_context = self.contexts[DEFAULT_ACCEPTANCE_CONTEXT_KEY]
        default_prior = self._smoothed_rate(
            default_context.overall,
            prior_probability=_DEFAULT_BIN_PRIOR_PROBABILITY,
        )
        for context_key in build_acceptance_context_lookup_order(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ):
            context = self.contexts.get(context_key)
            if context is None:
                continue
            context_prior = self._smoothed_rate(
                context.overall,
                prior_probability=default_prior,
            )
            step_payload = context.by_step.get(str(int(step_index)))
            if (
                step_payload is not None
                and int(step_payload["sample_count"]) >= self.min_step_samples
            ):
                return self._resolve_step_prior(
                    context=context,
                    step_index=step_index,
                    fallback_prior=default_prior,
                )
            return context_prior
        return default_prior

    def estimate_next_step_accept_probability_from_observed_gap(
        self,
        *,
        gap: float,
        layer_variant_label: str,
        previous_round_state_label: str,
        observed_step_index: int,
        fallback_prior_probability: float,
    ) -> float:
        bin_key = str(self._gap_bin_index(gap))
        step_key = str(int(observed_step_index))
        default_prior = float(fallback_prior_probability)
        for context_key in build_acceptance_context_lookup_order(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ):
            context = self.contexts.get(context_key)
            if context is None:
                continue
            step_payload = context.next_step_by_observed_step.get(step_key)
            bin_payload = context.next_step_bins_by_observed_step.get(step_key, {}).get(bin_key)
            if (
                bin_payload is not None
                and int(bin_payload["sample_count"]) >= self.min_bin_samples
            ):
                return self._smoothed_rate(
                    bin_payload,
                    prior_probability=default_prior,
                )
            if (
                step_payload is not None
                and int(step_payload["sample_count"]) >= self.min_step_samples
            ):
                return self._smoothed_rate(
                    step_payload,
                    prior_probability=default_prior,
                )
            return default_prior
        return default_prior

    def _resolve_step_prior(
        self,
        *,
        context: GapAcceptanceCalibrationContext,
        step_index: int,
        fallback_prior: float,
    ) -> float:
        context_prior = self._smoothed_rate(
            context.overall,
            prior_probability=fallback_prior,
        )
        step_payload = context.by_step.get(str(int(step_index)))
        if step_payload is None:
            return context_prior
        return self._smoothed_rate(step_payload, prior_probability=context_prior)

    def _gap_bin_index(self, gap: float) -> int:
        clamped_gap = max(0.0, min(float(gap), self.max_gap))
        raw_index = math.floor(clamped_gap / self.gap_bin_width)
        max_index = max(0, math.floor(self.max_gap / self.gap_bin_width))
        return max(0, min(raw_index, max_index))

    def _smoothed_rate(
        self,
        count_payload: dict[str, int] | None,
        *,
        prior_probability: float,
    ) -> float:
        if count_payload is None:
            return prior_probability
        sample_count = int(count_payload["sample_count"])
        accepted_count = int(count_payload["accepted_count"])
        return (
            accepted_count + self.smoothing_alpha * prior_probability
        ) / (sample_count + self.smoothing_alpha)


@dataclass
class GapAcceptanceCalibrationBuilder:
    gap_bin_width: float = 0.5
    max_gap: float = 8.0
    smoothing_alpha: float = 2.0
    min_bin_samples: int = 4
    min_step_samples: int = 4
    low_accept_max_accepted_tokens: int = 1

    def __post_init__(self) -> None:
        if self.gap_bin_width <= 0.0:
            raise ValueError("gap_bin_width must be > 0.")
        if self.max_gap <= 0.0:
            raise ValueError("max_gap must be > 0.")
        if self.smoothing_alpha <= 0.0:
            raise ValueError("smoothing_alpha must be > 0.")
        if self.min_bin_samples <= 0:
            raise ValueError("min_bin_samples must be > 0.")
        if self.min_step_samples <= 0:
            raise ValueError("min_step_samples must be > 0.")
        if self.low_accept_max_accepted_tokens < 0:
            raise ValueError("low_accept_max_accepted_tokens must be >= 0.")
        self._contexts: dict[str, dict[str, Any]] = {
            DEFAULT_ACCEPTANCE_CONTEXT_KEY: _empty_context_payload()
        }

    def add_generation_result(
        self,
        result: GenerationResult,
        *,
        layer_variant_label: str,
    ) -> None:
        previous_trace: RoundTrace | None = None
        for trace in result.round_traces:
            previous_round_state_label = (
                trace.proposal_round_state
                if getattr(trace, "proposal_round_state", None) is not None
                else resolve_previous_round_state_label_from_trace(
                    previous_trace,
                    low_accept_max_accepted_tokens=self.low_accept_max_accepted_tokens,
                )
            )
            previous_trace = trace
            if trace.round_mode != "speculative":
                continue
            verified_step_count = min(
                len(trace.draft_token_logit_gaps),
                len(trace.acceptance_probabilities),
            )
            for step_offset in range(verified_step_count):
                gap = trace.draft_token_logit_gaps[step_offset]
                if gap is None:
                    continue
                self.add_example(
                    gap=float(gap),
                    accepted=(step_offset < len(trace.accepted_token_ids)),
                    layer_variant_label=layer_variant_label,
                    previous_round_state_label=previous_round_state_label,
                    step_index=step_offset + 1,
                )
                if step_offset + 1 >= verified_step_count:
                    continue
                self.add_next_step_example(
                    observed_gap=float(gap),
                    next_step_accepted=len(trace.accepted_token_ids) >= (step_offset + 2),
                    layer_variant_label=layer_variant_label,
                    previous_round_state_label=previous_round_state_label,
                    observed_step_index=step_offset + 1,
                )

    def add_example(
        self,
        *,
        gap: float,
        accepted: bool,
        layer_variant_label: str,
        previous_round_state_label: str,
        step_index: int,
    ) -> None:
        bin_key = str(self._gap_bin_index(gap))
        step_key = str(int(step_index))
        for context_key in _expanded_context_keys(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ):
            context = self._contexts.setdefault(context_key, _empty_context_payload())
            _increment_count(context["overall"], accepted=accepted)
            _increment_count(
                context["by_step"].setdefault(step_key, _empty_count_payload()),
                accepted=accepted,
            )
            _increment_count(
                context["bins_by_step"]
                .setdefault(step_key, {})
                .setdefault(bin_key, _empty_count_payload()),
                accepted=accepted,
            )

    def add_next_step_example(
        self,
        *,
        observed_gap: float,
        next_step_accepted: bool,
        layer_variant_label: str,
        previous_round_state_label: str,
        observed_step_index: int,
    ) -> None:
        bin_key = str(self._gap_bin_index(observed_gap))
        step_key = str(int(observed_step_index))
        for context_key in _expanded_context_keys(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ):
            context = self._contexts.setdefault(context_key, _empty_context_payload())
            _increment_count(
                context["next_step_by_observed_step"].setdefault(
                    step_key,
                    _empty_count_payload(),
                ),
                accepted=next_step_accepted,
            )
            _increment_count(
                context["next_step_bins_by_observed_step"]
                .setdefault(step_key, {})
                .setdefault(bin_key, _empty_count_payload()),
                accepted=next_step_accepted,
            )

    def build_model(self) -> GapAcceptanceCalibrationModel:
        contexts = {
            context_key: GapAcceptanceCalibrationContext(
                overall=dict(context["overall"]),
                by_step=json.loads(json.dumps(context["by_step"])),
                bins_by_step=json.loads(json.dumps(context["bins_by_step"])),
                next_step_by_observed_step=json.loads(
                    json.dumps(context["next_step_by_observed_step"])
                ),
                next_step_bins_by_observed_step=json.loads(
                    json.dumps(context["next_step_bins_by_observed_step"])
                ),
            )
            for context_key, context in self._contexts.items()
        }
        return GapAcceptanceCalibrationModel(
            artifact_type=ACCEPTANCE_ARTIFACT_TYPE,
            gap_bin_width=self.gap_bin_width,
            max_gap=self.max_gap,
            smoothing_alpha=self.smoothing_alpha,
            min_bin_samples=self.min_bin_samples,
            min_step_samples=self.min_step_samples,
            low_accept_max_accepted_tokens=self.low_accept_max_accepted_tokens,
            contexts=contexts,
        )

    def build_payload(self) -> dict[str, Any]:
        return self.build_model().to_payload()

    def _gap_bin_index(self, gap: float) -> int:
        clamped_gap = max(0.0, min(float(gap), self.max_gap))
        raw_index = math.floor(clamped_gap / self.gap_bin_width)
        max_index = max(0, math.floor(self.max_gap / self.gap_bin_width))
        return max(0, min(raw_index, max_index))


def build_acceptance_context_key(
    *,
    layer_variant_label: str | None = None,
    previous_round_state_label: str | None = None,
) -> str:
    parts: list[str] = []
    if layer_variant_label:
        parts.append(f"layer_variant={layer_variant_label}")
    if previous_round_state_label:
        parts.append(f"previous_round_state={previous_round_state_label}")
    if not parts:
        return DEFAULT_ACCEPTANCE_CONTEXT_KEY
    return "|".join(parts)


def build_acceptance_context_lookup_order(
    *,
    layer_variant_label: str,
    previous_round_state_label: str,
) -> list[str]:
    ordered = [
        build_acceptance_context_key(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ),
        build_acceptance_context_key(layer_variant_label=layer_variant_label),
        build_acceptance_context_key(
            previous_round_state_label=previous_round_state_label
        ),
        DEFAULT_ACCEPTANCE_CONTEXT_KEY,
    ]
    return list(dict.fromkeys(ordered))


def resolve_draft_layer_variant_label(draft_model: ModelAdapter) -> str:
    if isinstance(draft_model, HFModelAdapter):
        if getattr(draft_model, "max_decoder_layers", None) is None:
            return "base"
        return f"layers_{draft_model.max_decoder_layers}"
    model_name = draft_model.model_name.strip()
    return model_name if model_name else type(draft_model).__name__


def resolve_previous_round_state_label_from_trace(
    previous_trace: RoundTrace | None,
    *,
    low_accept_max_accepted_tokens: int,
) -> str:
    if previous_trace is None:
        return PROPOSAL_ROUND_STATE_START
    if getattr(previous_trace, "next_round_proposal_state", None):
        return str(previous_trace.next_round_proposal_state)
    return resolve_previous_round_state_label_from_summary(
        previous_round_mode=previous_trace.round_mode,
        previous_round_accepted_count=len(previous_trace.accepted_token_ids),
        previous_round_had_rejection=previous_trace.correction_token_id is not None,
        low_accept_max_accepted_tokens=low_accept_max_accepted_tokens,
    )


def resolve_previous_round_state_label_from_summary(
    *,
    previous_round_mode: str | None,
    previous_round_accepted_count: int | None,
    previous_round_had_rejection: bool | None,
    low_accept_max_accepted_tokens: int,
) -> str:
    if previous_round_mode is None:
        return PROPOSAL_ROUND_STATE_START
    if previous_round_mode in {"single_step", "target_only"}:
        return PROPOSAL_ROUND_STATE_AFTER_SINGLE_STEP
    if not previous_round_had_rejection:
        return PROPOSAL_ROUND_STATE_AFTER_FULL_ACCEPT
    if previous_round_accepted_count == 0:
        return PROPOSAL_ROUND_STATE_AFTER_ZERO_ACCEPT
    if (
        previous_round_accepted_count is not None
        and previous_round_accepted_count <= low_accept_max_accepted_tokens
    ):
        return PROPOSAL_ROUND_STATE_AFTER_LOW_ACCEPT
    return PROPOSAL_ROUND_STATE_AFTER_PARTIAL_ACCEPT


def resolve_next_round_proposal_state_label(
    *,
    round_mode: str,
    accepted_count: int,
    draft_token_count: int,
    correction_token_id: int | None,
    low_accept_max_accepted_tokens: int,
) -> str:
    if round_mode in {"single_step", "target_only"}:
        return PROPOSAL_ROUND_STATE_AFTER_SINGLE_STEP
    if correction_token_id is None and accepted_count >= draft_token_count:
        return PROPOSAL_ROUND_STATE_AFTER_FULL_ACCEPT
    if correction_token_id is None:
        return PROPOSAL_ROUND_STATE_AFTER_FULL_ACCEPT
    if accepted_count == 0:
        return PROPOSAL_ROUND_STATE_AFTER_ZERO_ACCEPT
    if accepted_count <= low_accept_max_accepted_tokens:
        return PROPOSAL_ROUND_STATE_AFTER_LOW_ACCEPT
    return PROPOSAL_ROUND_STATE_AFTER_PARTIAL_ACCEPT


def _expanded_context_keys(
    *,
    layer_variant_label: str,
    previous_round_state_label: str,
) -> tuple[str, ...]:
    return tuple(
        build_acceptance_context_lookup_order(
            layer_variant_label=layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        )
    )


def _empty_context_payload() -> dict[str, Any]:
    return {
        "overall": _empty_count_payload(),
        "by_step": {},
        "bins_by_step": {},
        "next_step_by_observed_step": {},
        "next_step_bins_by_observed_step": {},
    }


def _empty_count_payload() -> dict[str, int]:
    return {"sample_count": 0, "accepted_count": 0}


def _increment_count(payload: dict[str, int], *, accepted: bool) -> None:
    payload["sample_count"] = int(payload.get("sample_count", 0)) + 1
    payload["accepted_count"] = int(payload.get("accepted_count", 0)) + int(accepted)


def _normalize_count_payload(payload: dict[str, Any]) -> dict[str, int]:
    return {
        "sample_count": int(payload["sample_count"]),
        "accepted_count": int(payload["accepted_count"]),
    }


def _normalize_step_count_payloads(
    payload: dict[str, dict[str, Any]],
) -> dict[str, dict[str, int]]:
    return {
        str(step_key): _normalize_count_payload(step_payload)
        for step_key, step_payload in payload.items()
    }


def _normalize_step_bin_payloads(
    payload: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, dict[str, int]]]:
    return {
        str(step_key): {
            str(bin_key): _normalize_count_payload(bin_payload)
            for bin_key, bin_payload in bin_payloads.items()
        }
        for step_key, bin_payloads in payload.items()
    }
