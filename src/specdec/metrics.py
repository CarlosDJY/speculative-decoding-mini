from __future__ import annotations

from dataclasses import dataclass

from .schemas import DecodingMetrics


@dataclass
class MetricsTracker:
    draft_model_calls: int = 0
    target_model_calls: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    corrected_tokens: int = 0
    extra_target_tokens: int = 0
    target_only_tokens: int = 0
    single_step_rounds: int = 0
    target_only_rounds: int = 0
    single_step_rounds_after_correction: int = 0
    single_step_rounds_from_logit_gap: int = 0
    single_step_rounds_from_zero_accept_cooldown: int = 0
    single_step_rounds_from_low_accept_cooldown: int = 0
    emitted_tokens: int = 0

    def record_draft_call(self, count: int = 1) -> None:
        self.draft_model_calls += count

    def record_target_call(self, count: int = 1) -> None:
        self.target_model_calls += count

    def record_drafted_tokens(self, count: int) -> None:
        self.drafted_tokens += count

    def record_accepted_token(self) -> None:
        self.accepted_tokens += 1
        self.emitted_tokens += 1

    def record_corrected_token(self) -> None:
        self.corrected_tokens += 1
        self.emitted_tokens += 1

    def record_extra_target_token(self) -> None:
        self.extra_target_tokens += 1
        self.emitted_tokens += 1

    def record_target_only_token(self) -> None:
        self.target_only_tokens += 1
        self.emitted_tokens += 1

    def record_round(self, *, round_mode: str, gating_reason: str | None) -> None:
        if round_mode == "target_only":
            self.target_only_rounds += 1
            return
        if round_mode != "single_step":
            return
        self.single_step_rounds += 1
        if gating_reason == "after_correction":
            self.single_step_rounds_after_correction += 1
        elif gating_reason == "round_start_logit_gap":
            self.single_step_rounds_from_logit_gap += 1
        elif gating_reason == "zero_accept_cooldown":
            self.single_step_rounds_from_zero_accept_cooldown += 1
        elif gating_reason == "low_accept_cooldown":
            self.single_step_rounds_from_low_accept_cooldown += 1

    def snapshot(self, *, stopped_by_eos: bool) -> DecodingMetrics:
        return DecodingMetrics(
            draft_model_calls=self.draft_model_calls,
            target_model_calls=self.target_model_calls,
            drafted_tokens=self.drafted_tokens,
            accepted_tokens=self.accepted_tokens,
            corrected_tokens=self.corrected_tokens,
            extra_target_tokens=self.extra_target_tokens,
            target_only_tokens=self.target_only_tokens,
            single_step_rounds=self.single_step_rounds,
            target_only_rounds=self.target_only_rounds,
            single_step_rounds_after_correction=self.single_step_rounds_after_correction,
            single_step_rounds_from_logit_gap=self.single_step_rounds_from_logit_gap,
            single_step_rounds_from_zero_accept_cooldown=(
                self.single_step_rounds_from_zero_accept_cooldown
            ),
            single_step_rounds_from_low_accept_cooldown=(
                self.single_step_rounds_from_low_accept_cooldown
            ),
            emitted_tokens=self.emitted_tokens,
            stopped_by_eos=stopped_by_eos,
        )
