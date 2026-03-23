from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProposalStep:
    token_id: int
    token_probability: float
    proposal_logit_gap: float | None = None
    continuation_runtime_ms: float | None = None
    estimated_accept_probability: float | None = None
    expected_continue_value_ms: float | None = None
    continued_by_cost_model: bool | None = None
    cost_model_continue_probability: float | None = None
    cost_model_selected_total_length: int | None = None
    cost_model_best_score_ms: float | None = None
    cost_model_stop_score_ms: float | None = None
    cost_model_quality_adjustment: float | None = None
    cost_model_acceptance_context_key: str | None = None
    cost_model_guardrail_reason: str | None = None
    cost_model_round_selection_mode: str | None = None
    cost_model_marginal_future_accept_probability: float | None = None


@dataclass
class RoundTrace:
    round_index: int
    draft_token_ids: list[int]
    draft_token_probabilities: list[float]
    draft_token_logit_gaps: list[float | None] = field(default_factory=list)
    draft_token_continuation_runtimes_ms: list[float | None] = field(
        default_factory=list
    )
    draft_token_estimated_accept_probabilities: list[float | None] = field(
        default_factory=list
    )
    draft_token_expected_continue_values_ms: list[float | None] = field(
        default_factory=list
    )
    draft_token_cost_model_continue_decisions: list[bool | None] = field(
        default_factory=list
    )
    draft_token_cost_model_continue_probabilities: list[float | None] = field(
        default_factory=list
    )
    draft_token_cost_model_selected_total_lengths: list[int | None] = field(
        default_factory=list
    )
    draft_token_cost_model_best_scores_ms: list[float | None] = field(
        default_factory=list
    )
    draft_token_cost_model_stop_scores_ms: list[float | None] = field(
        default_factory=list
    )
    draft_token_cost_model_quality_adjustments: list[float | None] = field(
        default_factory=list
    )
    draft_token_cost_model_acceptance_context_keys: list[str | None] = field(
        default_factory=list
    )
    draft_token_cost_model_guardrail_reasons: list[str | None] = field(
        default_factory=list
    )
    draft_token_cost_model_round_selection_modes: list[str | None] = field(
        default_factory=list
    )
    draft_token_cost_model_marginal_future_accept_probabilities: list[float | None] = (
        field(default_factory=list)
    )
    round_mode: str = "speculative"
    gating_reason: str | None = None
    proposal_round_state: str | None = None
    next_round_proposal_state: str | None = None
    target_verify_runtime_ms: float | None = None
    round_controller_selected_total_length: int | None = None
    acceptance_probabilities: list[float] = field(default_factory=list)
    uniform_draws: list[float | None] = field(default_factory=list)
    accepted_token_ids: list[int] = field(default_factory=list)
    rejection_index: int | None = None
    correction_token_id: int | None = None
    extra_token_id: int | None = None
    target_only_token_id: int | None = None
    used_correction_fallback: bool = False


@dataclass(frozen=True)
class DecodingMetrics:
    draft_model_calls: int
    target_model_calls: int
    drafted_tokens: int
    accepted_tokens: int
    corrected_tokens: int
    extra_target_tokens: int
    emitted_tokens: int
    stopped_by_eos: bool
    single_step_rounds: int = 0
    target_only_tokens: int = 0
    target_only_rounds: int = 0
    single_step_rounds_after_correction: int = 0
    single_step_rounds_from_logit_gap: int = 0
    single_step_rounds_from_zero_accept_cooldown: int = 0
    single_step_rounds_from_low_accept_cooldown: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.drafted_tokens == 0:
            return 0.0
        return self.accepted_tokens / self.drafted_tokens

    @property
    def tokens_per_target_call(self) -> float:
        if self.target_model_calls == 0:
            return 0.0
        return self.emitted_tokens / self.target_model_calls


@dataclass(frozen=True)
class GenerationResult:
    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    full_token_ids: list[int]
    text: str
    round_traces: list[RoundTrace]
    metrics: DecodingMetrics


@dataclass(frozen=True)
class BenchmarkRunResult:
    mode: str
    generated_tokens: int
    wall_time_sec: float
    tokens_per_sec: float
    target_model_calls: int
    draft_model_calls: int
    acceptance_rate: float | None
    tokens_per_target_call: float
    peak_gpu_memory_gb: float | None
    generated_text_preview: str


@dataclass(frozen=True)
class BenchmarkComparison:
    speedup_vs_target_only: float
    tokens_per_sec_ratio: float
    target_call_reduction_ratio: float
    extra_peak_gpu_memory_gb: float | None


@dataclass(frozen=True)
class BenchmarkCorrectness:
    token_ids_match: bool
    generated_text_match: bool
    full_text_match: bool


@dataclass(frozen=True)
class BenchmarkCorrectnessReport:
    reference_kernel: str
    token_ids_match: bool
    generated_text_match: bool
    full_text_match: bool
    by_reference_kernel: dict[str, BenchmarkCorrectness]


@dataclass(frozen=True)
class BenchmarkReport:
    config: dict
    target_only: BenchmarkRunResult
    speculative: BenchmarkRunResult
    comparison: BenchmarkComparison
    correctness: BenchmarkCorrectnessReport
