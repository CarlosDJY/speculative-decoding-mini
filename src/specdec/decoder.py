from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .acceptance import (
    PROPOSAL_ROUND_STATE_AFTER_FULL_ACCEPT,
    GapAcceptanceCalibrationModel,
    build_acceptance_context_lookup_order,
    resolve_draft_layer_variant_label,
    resolve_next_round_proposal_state_label,
    resolve_previous_round_state_label_from_summary,
)
from .adapters.base import ModelAdapter, ModelSession, ensure_tokenizer_compatible
from .adapters.hf import HFModelAdapter, HFModelSession
from .config import DecodeConfig, SamplingConfig
from .exceptions import InvalidProbabilityError
from .forward_breakdown import forward_breakdown_scope
from .learned_controller import (
    LearnedRoundControllerArtifact,
    build_learned_round_controller_feature_dict,
    build_learned_round_controller_target_only_candidate_info,
    build_learned_round_controller_total_length_candidate_infos,
    build_learned_round_controller_total_length_feature_dict,
)
from .metrics import MetricsTracker
from .profiling import profile_block, profiled
from .sampling import Sampler, correction_distribution
from .schemas import GenerationResult, ProposalStep, RoundTrace


@dataclass(frozen=True)
class _RoundCostModelPlan:
    selected_total_length: int
    best_score_ms: float
    stop_score_ms: float
    score_improvement_ms: float
    selected_accept_probability: float
    quality_adjustment: float
    acceptance_context_key: str | None
    guardrail_reason: str | None
    round_selection_mode: str
    continue_probability: float | None = None
    marginal_future_accept_probability: float | None = None


class SpeculativeDecoder:
    def __init__(
        self,
        draft_model: ModelAdapter,
        target_model: ModelAdapter,
        *,
        decode_config: DecodeConfig,
        sampling_config: SamplingConfig,
        seed: int | None = None,
    ) -> None:
        ensure_tokenizer_compatible(draft_model, target_model)
        self.draft_model = draft_model
        self.target_model = target_model
        self.decode_config = decode_config
        self.sampling_config = sampling_config
        self.sampler = Sampler(sampling_config, seed=seed)
        self._draft_layer_variant_label = resolve_draft_layer_variant_label(draft_model)
        self._acceptance_calibration_model: GapAcceptanceCalibrationModel | None = None
        self._learned_round_controller_artifact: LearnedRoundControllerArtifact | None = None
        if (
            self.decode_config.proposal_logit_gap_threshold is not None
            and self.sampling_config.strategy != "greedy"
        ):
            raise ValueError(
                "decode.proposal_logit_gap_threshold currently supports only greedy sampling."
            )
        if (
            self._uses_cost_model_proposal_controller()
            and self.sampling_config.strategy != "greedy"
        ):
            raise ValueError(
                "decode.proposal_cost_model_controller currently supports only greedy "
                "sampling."
            )
        if (
            self._uses_round_level_cost_model_controller()
            and self.decode_config.proposal_cost_model_acceptance_calibration_path is None
        ):
            raise ValueError(
                "decode.proposal_cost_model_mode='round' requires an acceptance "
                "calibration path."
            )
        if self._uses_round_level_cost_model_controller():
            calibration_path = Path(
                self.decode_config.proposal_cost_model_acceptance_calibration_path
            )
            self._acceptance_calibration_model = GapAcceptanceCalibrationModel.load(
                calibration_path
            )
        if self._uses_learned_round_level_cost_model_controller():
            artifact_path = self.decode_config.proposal_cost_model_learned_controller_path
            if artifact_path is None:
                raise ValueError(
                    "decode.proposal_cost_model_round_selection_mode in "
                    "{'learned_binary', 'learned_total_length'} "
                    "requires a learned controller artifact path."
                )
            self._learned_round_controller_artifact = LearnedRoundControllerArtifact.load(
                artifact_path
            )
            selection_mode = self.decode_config.proposal_cost_model_round_selection_mode
            prediction_mode = self._learned_round_controller_artifact.prediction_mode
            if (
                selection_mode == "learned_binary"
                and prediction_mode != "binary_continue_probability"
            ):
                raise ValueError(
                    "decode.proposal_cost_model_round_selection_mode='learned_binary' "
                    "requires a binary continue artifact."
                )
            if (
                selection_mode == "learned_total_length"
                and prediction_mode != "candidate_utility_ms"
            ):
                raise ValueError(
                    "decode.proposal_cost_model_round_selection_mode="
                    "'learned_total_length' requires a candidate-utility artifact."
                )
        if (
            self.decode_config.round_single_step_logit_gap_threshold is not None
            and self.sampling_config.strategy != "greedy"
        ):
            raise ValueError(
                "decode.round_single_step_logit_gap_threshold currently supports only "
                "greedy sampling."
            )
        if (
            self.decode_config.round_single_step_logit_gap_threshold is not None
            and self.decode_config.target_verify_mode == "cached_batched"
            and isinstance(self.target_model, HFModelAdapter)
        ):
            raise ValueError(
                "decode.round_single_step_logit_gap_threshold is currently not "
                "correctness-safe on the maintained HF cached-batched path. Use "
                "`round_single_step_after_correction` first on real-model runs."
            )
        if (
            self.decode_config.round_single_step_after_zero_accept_rounds is not None
            and self.sampling_config.strategy != "greedy"
        ):
            raise ValueError(
                "decode.round_single_step_after_zero_accept_rounds currently supports only "
                "greedy sampling."
            )
        if (
            self.decode_config.round_single_step_after_low_accept_rounds is not None
            and self.sampling_config.strategy != "greedy"
        ):
            raise ValueError(
                "decode.round_single_step_after_low_accept_rounds currently supports only "
                "greedy sampling."
            )

    @profiled("decoder.generate")
    def generate(
        self,
        prompt_token_ids: Sequence[int],
        *,
        collect_traces: bool = True,
        collect_greedy_proposal_logit_gaps: bool = False,
        collect_controller_training_timings: bool = False,
    ) -> GenerationResult:
        prompt = list(prompt_token_ids)
        full_ids = list(prompt)
        generated_ids: list[int] = []
        traces: list[RoundTrace] = []
        metrics = MetricsTracker()
        stopped_by_eos = False
        round_index = 0
        current_round_gamma = self._initial_round_gamma()
        deferred_target_token_id: int | None = None
        force_single_step_next_round = False
        single_step_cooldown_remaining = 0
        single_step_cooldown_reason: str | None = None
        consecutive_zero_accept_rounds = 0
        consecutive_low_accept_rounds = 0
        previous_round_mode: str | None = None
        previous_round_accepted_count: int | None = None
        previous_round_had_rejection: bool | None = None
        draft_session = self.draft_model.start_session(full_ids)
        target_session = self.target_model.start_session(full_ids)
        metrics.record_draft_call()
        metrics.record_target_call()
        if (
            self.decode_config.target_verify_mode == "cached_batched"
            and not target_session.supports_rewind
            and not self._uses_deterministic_greedy_verify()
        ):
            raise ValueError(
                "decode.target_verify_mode='cached_batched' requires a rewindable target "
                "session unless deterministic greedy verify is in use."
            )

        while len(generated_ids) < self.decode_config.max_new_tokens:
            remaining = self.decode_config.max_new_tokens - len(generated_ids)
            draft_round_prefix_length = draft_session.prefix_length
            previous_round_state_label = resolve_previous_round_state_label_from_summary(
                previous_round_mode=previous_round_mode,
                previous_round_accepted_count=previous_round_accepted_count,
                previous_round_had_rejection=previous_round_had_rejection,
                low_accept_max_accepted_tokens=self._proposal_cost_model_low_accept_max(),
            )
            round_mode, gating_reason = self._resolve_round_mode(
                draft_session=draft_session,
                remaining=remaining,
                proposal_length_cap=min(current_round_gamma, remaining),
                previous_round_state_label=previous_round_state_label,
                force_single_step_next_round=force_single_step_next_round,
                single_step_cooldown_remaining=single_step_cooldown_remaining,
                single_step_cooldown_reason=single_step_cooldown_reason,
            )
            force_single_step_next_round = False
            if (
                gating_reason in {"zero_accept_cooldown", "low_accept_cooldown"}
                and single_step_cooldown_remaining > 0
            ):
                single_step_cooldown_remaining -= 1
                if single_step_cooldown_remaining <= 0:
                    single_step_cooldown_reason = None
            metrics.record_round(round_mode=round_mode, gating_reason=gating_reason)
            if round_mode == "target_only":
                trace = self._create_round_trace(
                    round_index=round_index,
                    proposal_steps=[],
                    collect_traces=collect_traces,
                    round_mode=round_mode,
                    gating_reason=gating_reason,
                    proposal_round_state=previous_round_state_label,
                )
                (
                    draft_session,
                    target_session,
                    deferred_target_token_id,
                    stopped_by_eos,
                ) = self._execute_target_only_round(
                    draft_session=draft_session,
                    target_session=target_session,
                    deferred_target_token_id=deferred_target_token_id,
                    full_ids=full_ids,
                    generated_ids=generated_ids,
                    trace=trace,
                    metrics=metrics,
                )
                if trace is not None:
                    trace.next_round_proposal_state = resolve_next_round_proposal_state_label(
                        round_mode=round_mode,
                        accepted_count=0,
                        draft_token_count=0,
                        correction_token_id=None,
                        low_accept_max_accepted_tokens=(
                            self._proposal_cost_model_low_accept_max()
                        ),
                    )
                    traces.append(trace)
                previous_round_mode = round_mode
                previous_round_accepted_count = 0
                previous_round_had_rejection = False
                round_index += 1
                if stopped_by_eos:
                    break
                continue
            proposal_length = (
                1 if round_mode == "single_step" else min(current_round_gamma, remaining)
            )
            allow_extra_target_token = round_mode != "single_step"
            (
                proposal_steps,
                proposal_distributions,
                proposal_session,
                proposal_logits_history,
            ) = self._propose(
                draft_session=draft_session,
                proposal_length=proposal_length,
                remaining_generation_budget=remaining,
                previous_round_state_label=previous_round_state_label,
                collect_traces=collect_traces,
                collect_greedy_proposal_logit_gaps=collect_greedy_proposal_logit_gaps,
                collect_controller_training_timings=collect_controller_training_timings,
                metrics=metrics,
            )
            proposed_ids = [step.token_id for step in proposal_steps]
            trace = self._create_round_trace(
                round_index=round_index,
                proposal_steps=proposal_steps,
                collect_traces=collect_traces,
                round_mode=round_mode,
                gating_reason=gating_reason,
                proposal_round_state=previous_round_state_label,
            )

            target_round_logits: list[torch.Tensor] | None = None
            target_round_greedy_token_ids: list[int] | None = None
            target_distributions: list[torch.Tensor] | None = None
            target_verification_session = target_session
            target_verification_leading_token_ids: list[int] = []
            target_verify_runtime_ms: float | None = None
            if self.decode_config.target_verify_mode == "cached_batched":
                if collect_controller_training_timings and trace is not None:
                    (
                        (
                            target_round_logits,
                            round_prefix_length,
                            deferred_target_token_id,
                            target_verification_session,
                            target_verification_leading_token_ids,
                        ),
                        target_verify_runtime_ms,
                    ) = self._measure_runtime_ms(
                        lambda target_session=target_session, proposed_ids=proposed_ids,
                        deferred_target_token_id=deferred_target_token_id, metrics=metrics: (
                            self._prepare_target_cached_batched_round(
                                target_session=target_session,
                                proposed_ids=proposed_ids,
                                deferred_target_token_id=deferred_target_token_id,
                                metrics=metrics,
                            )
                        )
                    )
                else:
                    (
                        target_round_logits,
                        round_prefix_length,
                        deferred_target_token_id,
                        target_verification_session,
                        target_verification_leading_token_ids,
                    ) = self._prepare_target_cached_batched_round(
                        target_session=target_session,
                        proposed_ids=proposed_ids,
                        deferred_target_token_id=deferred_target_token_id,
                        metrics=metrics,
                    )
                if self._uses_deterministic_greedy_verify():
                    target_round_greedy_token_ids = [
                        self._greedy_token_id_from_logits(logits)
                        for logits in target_round_logits
                    ]
                else:
                    target_distributions = [
                        self.sampler.distribution_from_logits(logits)
                        for logits in target_round_logits
                    ]
            else:
                round_prefix_length = target_session.prefix_length
            if trace is not None:
                trace.target_verify_runtime_ms = (
                    None
                    if target_verify_runtime_ms is None
                    else round(target_verify_runtime_ms, 6)
                )

            all_accepted = True
            accepted_count = 0
            for index, step in enumerate(proposal_steps):
                proposed_id = step.token_id
                target_token_id: int | None = None
                if self._uses_deterministic_greedy_verify():
                    if target_round_greedy_token_ids is not None:
                        target_token_id = target_round_greedy_token_ids[index]
                    else:
                        target_token_id = self._greedy_token_id_from_logits(
                            target_session.current_logits
                        )
                    accepted = proposed_id == target_token_id
                    acceptance_probability = 1.0 if accepted else 0.0
                    uniform_draw = None
                else:
                    if target_distributions is not None:
                        target_distribution = target_distributions[index]
                    else:
                        target_distribution = self.sampler.distribution_from_logits(
                            target_session.current_logits
                        )
                    if proposal_distributions is None:
                        raise RuntimeError("Non-greedy proposal path requires draft distributions.")
                    draft_distribution = proposal_distributions[index]
                    q_value = float(draft_distribution[proposed_id].item())
                    p_value = float(target_distribution[proposed_id].item())
                    if q_value <= 0:
                        raise InvalidProbabilityError(
                            "Draft proposed a token with zero probability in its own distribution."
                        )

                    acceptance_probability = min(1.0, p_value / q_value)
                    if acceptance_probability >= 1.0 - 1e-12:
                        uniform_draw = None
                        accepted = True
                    else:
                        uniform_draw = self.sampler.uniform()
                        accepted = uniform_draw <= acceptance_probability

                if trace is not None:
                    trace.acceptance_probabilities.append(acceptance_probability)
                    trace.uniform_draws.append(uniform_draw)

                if accepted:
                    self._append_token(
                        token_id=proposed_id,
                        full_ids=full_ids,
                        generated_ids=generated_ids,
                        metrics=metrics,
                        trace=trace,
                        event="accepted",
                    )
                    accepted_count += 1
                    if self._is_eos(proposed_id):
                        stopped_by_eos = True
                        break
                    if len(generated_ids) >= self.decode_config.max_new_tokens:
                        break
                    if target_round_logits is None:
                        target_session.append_token(proposed_id)
                        metrics.record_target_call()
                    continue

                all_accepted = False
                if trace is not None:
                    trace.rejection_index = index
                if self._uses_deterministic_greedy_verify():
                    corrected_token_id = int(target_token_id)
                    if trace is not None:
                        trace.used_correction_fallback = False
                else:
                    corrected_distribution, used_fallback = correction_distribution(
                        target_distribution,
                        draft_distribution,
                    )
                    if trace is not None:
                        trace.used_correction_fallback = used_fallback
                    corrected_token_id = self.sampler.sample_token(corrected_distribution)
                if target_round_logits is not None:
                    if target_session.supports_rewind:
                        target_session.rewind(
                            prefix_length=round_prefix_length + accepted_count,
                            current_logits=target_round_logits[accepted_count],
                        )
                    else:
                        target_session = self._commit_target_prefix_after_nonrewind_rejection(
                            target_session=target_session,
                            verification_session=target_verification_session,
                            verification_leading_token_ids=target_verification_leading_token_ids,
                            accepted_token_ids=proposed_ids[:accepted_count],
                            metrics=metrics,
                        )
                self._append_token(
                    token_id=corrected_token_id,
                    full_ids=full_ids,
                    generated_ids=generated_ids,
                    metrics=metrics,
                    trace=trace,
                    event="corrected",
                )
                if trace is not None:
                    trace.correction_token_id = corrected_token_id
                if self._is_eos(corrected_token_id):
                    stopped_by_eos = True
                if not stopped_by_eos and len(generated_ids) < self.decode_config.max_new_tokens:
                    draft_session = self._advance_draft_session_after_rejection(
                        draft_session=draft_session,
                        proposal_session=proposal_session,
                        proposal_start_prefix_length=draft_round_prefix_length,
                        proposal_logits_history=proposal_logits_history,
                        accepted_token_ids=proposed_ids[:accepted_count],
                        correction_token_id=corrected_token_id,
                        metrics=metrics,
                    )
                    (
                        target_session,
                        deferred_target_token_id,
                    ) = self._advance_target_session_after_commit(
                        target_session=target_session,
                        token_id=corrected_token_id,
                        deferred_target_token_id=deferred_target_token_id,
                        metrics=metrics,
                    )
                    current_round_gamma = self._gamma_after_rejection(
                        current_round_gamma=current_round_gamma,
                        accepted_count=accepted_count,
                    )
                    force_single_step_next_round = (
                        self.decode_config.round_single_step_after_correction
                    )
                break

            if all_accepted and not stopped_by_eos:
                if not allow_extra_target_token:
                    if (
                        len(generated_ids) < self.decode_config.max_new_tokens
                        and not stopped_by_eos
                    ):
                        draft_session = self._advance_draft_session_after_single_step_accept(
                            proposal_session=proposal_session,
                            accepted_token_id=proposal_steps[-1].token_id,
                            metrics=metrics,
                        )
                        if not target_session.supports_rewind:
                            target_session = target_verification_session
                        (
                            target_session,
                            deferred_target_token_id,
                        ) = self._advance_target_session_after_single_step_accept(
                            target_session=target_session,
                            verification_session=target_verification_session,
                            round_prefix_length=round_prefix_length,
                            target_round_logits=target_round_logits,
                            accepted_token_id=proposal_steps[-1].token_id,
                            deferred_target_token_id=deferred_target_token_id,
                            metrics=metrics,
                        )
                elif len(generated_ids) < self.decode_config.max_new_tokens:
                    if self._uses_deterministic_greedy_verify():
                        if target_round_greedy_token_ids is not None:
                            extra_token_id = target_round_greedy_token_ids[len(proposal_steps)]
                        else:
                            extra_token_id = self._greedy_token_id_from_logits(
                                target_session.current_logits
                            )
                    else:
                        if target_distributions is not None:
                            extra_distribution = target_distributions[len(proposal_steps)]
                        else:
                            extra_distribution = self.sampler.distribution_from_logits(
                                target_session.current_logits
                            )
                        extra_token_id = self.sampler.sample_token(extra_distribution)
                    self._append_token(
                        token_id=extra_token_id,
                        full_ids=full_ids,
                        generated_ids=generated_ids,
                        metrics=metrics,
                        trace=trace,
                        event="extra",
                    )
                    if trace is not None:
                        trace.extra_token_id = extra_token_id
                    if self._is_eos(extra_token_id):
                        stopped_by_eos = True
                    if (
                        not stopped_by_eos
                        and len(generated_ids) < self.decode_config.max_new_tokens
                    ):
                        draft_session = self._advance_draft_session_after_all_accepted(
                            proposal_session=proposal_session,
                            final_proposal_token_id=proposal_steps[-1].token_id,
                            extra_token_id=extra_token_id,
                            metrics=metrics,
                        )
                        if not target_session.supports_rewind:
                            target_session = target_verification_session
                        (
                            target_session,
                            deferred_target_token_id,
                        ) = self._advance_target_session_after_commit(
                            target_session=target_session,
                            token_id=extra_token_id,
                            deferred_target_token_id=deferred_target_token_id,
                            metrics=metrics,
                        )
                    else:
                        draft_session = proposal_session
                    current_round_gamma = self._gamma_after_all_accepted(
                        current_round_gamma=current_round_gamma
                    )

            if trace is not None:
                trace.next_round_proposal_state = resolve_next_round_proposal_state_label(
                    round_mode=round_mode,
                    accepted_count=accepted_count,
                    draft_token_count=len(proposal_steps),
                    correction_token_id=trace.correction_token_id,
                    low_accept_max_accepted_tokens=self._proposal_cost_model_low_accept_max(),
                )
                traces.append(trace)
            previous_round_mode = round_mode
            previous_round_accepted_count = accepted_count
            previous_round_had_rejection = not all_accepted
            if round_mode == "speculative":
                if not all_accepted and accepted_count == 0:
                    consecutive_zero_accept_rounds += 1
                else:
                    consecutive_zero_accept_rounds = 0
                if self._is_low_accept_round(
                    all_accepted=all_accepted,
                    accepted_count=accepted_count,
                ):
                    consecutive_low_accept_rounds += 1
                else:
                    consecutive_low_accept_rounds = 0
                cooldown_reason = self._resolve_round_end_single_step_cooldown_reason(
                    consecutive_zero_accept_rounds=consecutive_zero_accept_rounds,
                    consecutive_low_accept_rounds=consecutive_low_accept_rounds,
                )
                if cooldown_reason is not None:
                    single_step_cooldown_remaining = (
                        self.decode_config.round_single_step_cooldown_rounds
                    )
                    single_step_cooldown_reason = cooldown_reason
                    if cooldown_reason == "zero_accept_cooldown":
                        consecutive_zero_accept_rounds = 0
                    elif cooldown_reason == "low_accept_cooldown":
                        consecutive_low_accept_rounds = 0
            round_index += 1

            if stopped_by_eos:
                break

        text = self.target_model.decode(full_ids)
        return GenerationResult(
            prompt_token_ids=prompt,
            generated_token_ids=generated_ids,
            full_token_ids=full_ids,
            text=text,
            round_traces=traces,
            metrics=metrics.snapshot(stopped_by_eos=stopped_by_eos),
        )

    def generate_from_text(
        self,
        prompt: str,
        *,
        collect_traces: bool = True,
        collect_greedy_proposal_logit_gaps: bool = False,
        collect_controller_training_timings: bool = False,
    ) -> GenerationResult:
        prompt_ids = self.target_model.encode(prompt)
        return self.generate(
            prompt_ids,
            collect_traces=collect_traces,
            collect_greedy_proposal_logit_gaps=collect_greedy_proposal_logit_gaps,
            collect_controller_training_timings=collect_controller_training_timings,
        )

    @profiled("decoder.propose")
    def _propose(
        self,
        draft_session: ModelSession,
        proposal_length: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
        collect_traces: bool,
        collect_greedy_proposal_logit_gaps: bool,
        collect_controller_training_timings: bool,
        metrics: MetricsTracker,
    ) -> tuple[list[ProposalStep], list[torch.Tensor] | None, ModelSession, list[torch.Tensor]]:
        proposal_session = draft_session if draft_session.supports_rewind else draft_session.fork()
        steps: list[ProposalStep] = []
        distributions: list[torch.Tensor] | None = (
            None if self._uses_deterministic_greedy_verify() else []
        )
        logits_history = [proposal_session.current_logits]
        compute_greedy_probability = collect_traces
        cumulative_survival_probability = 1.0
        observed_proposal_logit_gaps: list[float] = []
        for step_index in range(proposal_length):
            is_last_proposal_token = step_index == proposal_length - 1
            proposal_logit_gap: float | None = None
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
            continuation_runtime_ms: float | None = None
            if self._uses_deterministic_greedy_verify():
                if self._should_compute_greedy_proposal_logit_gap(
                    step_index=step_index,
                    is_last_proposal_token=is_last_proposal_token,
                    collect_greedy_proposal_logit_gaps=collect_greedy_proposal_logit_gaps,
                ):
                    token_id, proposal_logit_gap = self._greedy_token_id_and_logit_gap_from_logits(
                        proposal_session.current_logits,
                    )
                else:
                    token_id = self._greedy_token_id_from_logits(proposal_session.current_logits)
                if compute_greedy_probability:
                    token_probability = self._greedy_token_probability_from_logits(
                        proposal_session.current_logits,
                        token_id=token_id,
                    )
                else:
                    token_probability = 1.0
            else:
                if distributions is None:
                    raise RuntimeError("Non-greedy proposal path requires draft distributions.")
                distribution = self.sampler.distribution_from_logits(
                    proposal_session.current_logits
                )
                token_id = self.sampler.sample_token(distribution)
                token_probability = float(distribution[token_id].item())
            if proposal_logit_gap is not None:
                observed_proposal_logit_gaps.append(proposal_logit_gap)
            if self._uses_round_level_cost_model_controller() and proposal_logit_gap is not None:
                round_plan = self._select_round_level_cost_model_plan(
                    observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                    proposal_length_cap=proposal_length,
                    remaining_generation_budget=remaining_generation_budget,
                    previous_round_state_label=previous_round_state_label,
                )
                estimated_accept_probability = round_plan.selected_accept_probability
                cost_model_continue_probability = round_plan.continue_probability
                cost_model_acceptance_context_key = round_plan.acceptance_context_key
                cost_model_selected_total_length = round_plan.selected_total_length
                cost_model_best_score_ms = round(
                    round_plan.best_score_ms,
                    6,
                )
                cost_model_stop_score_ms = round(
                    round_plan.stop_score_ms,
                    6,
                )
                cost_model_quality_adjustment = round(
                    round_plan.quality_adjustment,
                    6,
                )
                expected_continue_value_ms = round(
                    round_plan.score_improvement_ms,
                    6,
                )
                if round_plan.round_selection_mode == "learned_binary":
                    continued_by_cost_model = (
                        round_plan.selected_total_length > len(observed_proposal_logit_gaps)
                    )
                else:
                    continued_by_cost_model = (
                        round_plan.selected_total_length > len(observed_proposal_logit_gaps)
                        and round_plan.score_improvement_ms
                        >= self.decode_config.proposal_cost_model_margin_ms
                    )
                cost_model_guardrail_reason = round_plan.guardrail_reason
                cost_model_round_selection_mode = round_plan.round_selection_mode
                cost_model_marginal_future_accept_probability = (
                    round_plan.marginal_future_accept_probability
                )
            elif self._uses_step_level_cost_model_controller() and proposal_logit_gap is not None:
                (
                    continued_by_cost_model,
                    estimated_accept_probability,
                    expected_continue_value_ms,
                ) = self._should_continue_cost_model_proposal(
                    proposal_logit_gap=proposal_logit_gap,
                    cumulative_survival_probability=cumulative_survival_probability,
                )
            metrics.record_drafted_tokens(1)
            if distributions is not None:
                distributions.append(distribution)
            should_stop = (
                self._is_eos(token_id)
                or is_last_proposal_token
                or continued_by_cost_model is False
                or self._should_stop_greedy_proposal_early(
                    proposal_logit_gap=proposal_logit_gap
                )
            )
            if not should_stop:
                if (
                    estimated_accept_probability is not None
                    and self._uses_step_level_cost_model_controller()
                ):
                    cumulative_survival_probability *= estimated_accept_probability
                if collect_controller_training_timings and collect_traces:
                    (
                        logits_after_append,
                        continuation_runtime_ms,
                    ) = self._measure_runtime_ms(
                        lambda proposal_session=proposal_session, token_id=token_id: (
                            proposal_session.append_token(token_id)
                        ),
                        breakdown_scope_name="draft.proposal_append_token",
                    )
                    continuation_runtime_ms = round(continuation_runtime_ms, 6)
                else:
                    with forward_breakdown_scope("draft.proposal_append_token"):
                        logits_after_append = proposal_session.append_token(token_id)
                metrics.record_draft_call()
                logits_history.append(logits_after_append)
            steps.append(
                ProposalStep(
                    token_id=token_id,
                    token_probability=token_probability,
                    proposal_logit_gap=proposal_logit_gap,
                    continuation_runtime_ms=continuation_runtime_ms,
                    estimated_accept_probability=estimated_accept_probability,
                    expected_continue_value_ms=expected_continue_value_ms,
                    continued_by_cost_model=continued_by_cost_model,
                    cost_model_continue_probability=cost_model_continue_probability,
                    cost_model_selected_total_length=cost_model_selected_total_length,
                    cost_model_best_score_ms=cost_model_best_score_ms,
                    cost_model_stop_score_ms=cost_model_stop_score_ms,
                    cost_model_quality_adjustment=cost_model_quality_adjustment,
                    cost_model_acceptance_context_key=cost_model_acceptance_context_key,
                    cost_model_guardrail_reason=cost_model_guardrail_reason,
                    cost_model_round_selection_mode=cost_model_round_selection_mode,
                    cost_model_marginal_future_accept_probability=(
                        cost_model_marginal_future_accept_probability
                    ),
                )
            )
            if should_stop:
                break
        return steps, distributions, proposal_session, logits_history

    @profiled("decoder.advance_draft_after_rejection")
    def _advance_draft_session_after_rejection(
        self,
        *,
        draft_session: ModelSession,
        proposal_session: ModelSession,
        proposal_start_prefix_length: int,
        proposal_logits_history: Sequence[torch.Tensor],
        accepted_token_ids: Sequence[int],
        correction_token_id: int,
        metrics: MetricsTracker,
    ) -> ModelSession:
        accepted_count = len(accepted_token_ids)
        if proposal_session.supports_rewind:
            proposal_session.rewind(
                prefix_length=proposal_start_prefix_length + accepted_count,
                current_logits=proposal_logits_history[accepted_count],
            )
            with forward_breakdown_scope("draft.rejection_recovery_append_token"):
                proposal_session.append_token(int(correction_token_id))
            metrics.record_draft_call()
            return proposal_session

        replay_token_ids = [*map(int, accepted_token_ids), int(correction_token_id)]
        with (
            profile_block("decoder.draft_rejection_replay_batched_call"),
            forward_breakdown_scope("draft.rejection_replay_append_tokens"),
        ):
            draft_session.append_tokens(replay_token_ids)
        metrics.record_draft_call(
            draft_session.append_tokens_call_count(replay_token_ids)
        )
        return draft_session

    def _advance_draft_session_after_all_accepted(
        self,
        *,
        proposal_session: ModelSession,
        final_proposal_token_id: int,
        extra_token_id: int,
        metrics: MetricsTracker,
    ) -> ModelSession:
        catchup_token_ids = [int(final_proposal_token_id), int(extra_token_id)]
        if self._uses_deterministic_greedy_verify():
            with (
                profile_block("decoder.draft_all_accepted_catchup_batched_call"),
                forward_breakdown_scope("draft.all_accepted_catchup_append_tokens"),
            ):
                proposal_session.append_tokens(catchup_token_ids)
            metrics.record_draft_call(
                proposal_session.append_tokens_call_count(catchup_token_ids)
            )
            return proposal_session

        with forward_breakdown_scope("draft.all_accepted_catchup_append_token"):
            proposal_session.append_token(catchup_token_ids[0])
        with forward_breakdown_scope("draft.all_accepted_catchup_append_token"):
            proposal_session.append_token(catchup_token_ids[1])
        metrics.record_draft_call(2)
        return proposal_session

    def _append_token(
        self,
        *,
        token_id: int,
        full_ids: list[int],
        generated_ids: list[int],
        metrics: MetricsTracker,
        trace: RoundTrace | None,
        event: str,
    ) -> None:
        full_ids.append(token_id)
        generated_ids.append(token_id)
        if event == "accepted":
            metrics.record_accepted_token()
            if trace is not None:
                trace.accepted_token_ids.append(token_id)
            return
        if event == "corrected":
            metrics.record_corrected_token()
            return
        if event == "extra":
            metrics.record_extra_target_token()
            return
        if event == "target_only":
            metrics.record_target_only_token()
            if trace is not None:
                trace.target_only_token_id = token_id
            return
        raise ValueError(f"Unsupported append event: {event}")

    def _create_round_trace(
        self,
        *,
        round_index: int,
        proposal_steps: Sequence[ProposalStep],
        collect_traces: bool,
        round_mode: str,
        gating_reason: str | None,
        proposal_round_state: str | None,
    ) -> RoundTrace | None:
        if not collect_traces:
            return None
        return RoundTrace(
            round_index=round_index,
            draft_token_ids=[step.token_id for step in proposal_steps],
            draft_token_probabilities=[step.token_probability for step in proposal_steps],
            draft_token_logit_gaps=[step.proposal_logit_gap for step in proposal_steps],
            draft_token_continuation_runtimes_ms=[
                step.continuation_runtime_ms for step in proposal_steps
            ],
            draft_token_estimated_accept_probabilities=[
                step.estimated_accept_probability for step in proposal_steps
            ],
            draft_token_expected_continue_values_ms=[
                step.expected_continue_value_ms for step in proposal_steps
            ],
            draft_token_cost_model_continue_decisions=[
                step.continued_by_cost_model for step in proposal_steps
            ],
            draft_token_cost_model_continue_probabilities=[
                step.cost_model_continue_probability for step in proposal_steps
            ],
            draft_token_cost_model_selected_total_lengths=[
                step.cost_model_selected_total_length for step in proposal_steps
            ],
            draft_token_cost_model_best_scores_ms=[
                step.cost_model_best_score_ms for step in proposal_steps
            ],
            draft_token_cost_model_stop_scores_ms=[
                step.cost_model_stop_score_ms for step in proposal_steps
            ],
            draft_token_cost_model_quality_adjustments=[
                step.cost_model_quality_adjustment for step in proposal_steps
            ],
            draft_token_cost_model_acceptance_context_keys=[
                step.cost_model_acceptance_context_key for step in proposal_steps
            ],
            draft_token_cost_model_guardrail_reasons=[
                step.cost_model_guardrail_reason for step in proposal_steps
            ],
            draft_token_cost_model_round_selection_modes=[
                step.cost_model_round_selection_mode for step in proposal_steps
            ],
            draft_token_cost_model_marginal_future_accept_probabilities=[
                step.cost_model_marginal_future_accept_probability
                for step in proposal_steps
            ],
            round_mode=round_mode,
            gating_reason=gating_reason,
            proposal_round_state=proposal_round_state,
        )

    def _measure_runtime_ms(
        self,
        operation,
        *,
        breakdown_scope_name: str | None = None,
    ):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        if breakdown_scope_name is None:
            result = operation()
        else:
            with forward_breakdown_scope(breakdown_scope_name):
                result = operation()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return result, float(elapsed_ms)

    def _is_eos(self, token_id: int) -> bool:
        if not self.decode_config.stop_on_eos:
            return False
        eos_token_id = self.target_model.eos_token_id
        return eos_token_id is not None and token_id == eos_token_id

    def _uses_deterministic_greedy_verify(self) -> bool:
        return self.sampling_config.strategy == "greedy"

    def _uses_cost_model_proposal_controller(self) -> bool:
        return bool(self.decode_config.proposal_cost_model_controller)

    def _uses_step_level_cost_model_controller(self) -> bool:
        return self._uses_cost_model_proposal_controller() and (
            self.decode_config.proposal_cost_model_mode == "step"
        )

    def _uses_round_level_cost_model_controller(self) -> bool:
        return self._uses_cost_model_proposal_controller() and (
            self.decode_config.proposal_cost_model_mode == "round"
        )

    def _uses_learned_round_level_cost_model_controller(self) -> bool:
        return self._uses_round_level_cost_model_controller() and (
            self.decode_config.proposal_cost_model_round_selection_mode
            in {"learned_binary", "learned_total_length"}
        )

    def _uses_round_start_target_only_gate(self) -> bool:
        return (
            self._uses_round_level_cost_model_controller()
            and self.decode_config.proposal_cost_model_round_selection_mode
            == "learned_total_length"
            and bool(self.decode_config.proposal_cost_model_round_start_target_only_gate)
        )

    def _proposal_cost_model_low_accept_max(self) -> int:
        if self._acceptance_calibration_model is None:
            return 1
        return self._acceptance_calibration_model.low_accept_max_accepted_tokens

    def _greedy_token_id_from_logits(self, logits: torch.Tensor) -> int:
        return int(torch.argmax(logits).item())

    @profiled("decoder.greedy_proposal_logit_gap")
    def _greedy_token_id_and_logit_gap_from_logits(
        self,
        logits: torch.Tensor,
    ) -> tuple[int, float]:
        vector = logits.detach().flatten().to(dtype=torch.float32)
        if vector.numel() == 0:
            raise ValueError("Cannot decode greedy proposal token from an empty logits vector.")
        if vector.numel() == 1:
            return 0, 0.0
        top_values, top_indices = torch.topk(vector, k=2)
        top_logit_gap = float((top_values[0] - top_values[1]).item())
        return int(top_indices[0].item()), top_logit_gap

    @profiled("decoder.greedy_proposal_trace_probability")
    def _greedy_token_probability_from_logits(
        self,
        logits: torch.Tensor,
        *,
        token_id: int,
    ) -> float:
        vector = logits.detach().flatten().to(dtype=torch.float32)
        if vector.numel() == 0:
            raise ValueError(
                "Cannot decode greedy proposal probability from an empty logits vector."
            )
        if not (0 <= token_id < vector.numel()):
            raise ValueError(f"Greedy proposal token_id {token_id} is out of bounds.")
        token_logit = vector[token_id]
        log_normalizer = torch.logsumexp(vector, dim=0)
        return float(torch.exp(token_logit - log_normalizer).item())

    @profiled("decoder.cost_model_accept_probability")
    def _estimate_cost_model_accept_probability_from_logit_gap(
        self,
        *,
        proposal_logit_gap: float,
        previous_round_state_label: str | None = None,
        step_index: int | None = None,
    ) -> float:
        probability, _ = self._estimate_cost_model_accept_probability_and_context_from_logit_gap(
            proposal_logit_gap=proposal_logit_gap,
            previous_round_state_label=previous_round_state_label,
            step_index=step_index,
        )
        return probability

    def _estimate_cost_model_accept_probability_and_context_from_logit_gap(
        self,
        *,
        proposal_logit_gap: float,
        previous_round_state_label: str | None = None,
        step_index: int | None = None,
    ) -> tuple[float, str | None]:
        if self._uses_round_level_cost_model_controller():
            if self._acceptance_calibration_model is None:
                raise RuntimeError(
                    "Round-level cost-model controller requires a loaded acceptance calibration."
                )
            if previous_round_state_label is None or step_index is None:
                raise RuntimeError(
                    "Round-level cost-model controller requires round-state and step-index inputs."
                )
            return (
                self._acceptance_calibration_model.estimate_accept_probability(
                    gap=proposal_logit_gap,
                    layer_variant_label=self._draft_layer_variant_label,
                    previous_round_state_label=previous_round_state_label,
                    step_index=step_index,
                ),
                self._resolve_acceptance_context_key(
                    previous_round_state_label=previous_round_state_label,
                ),
            )
        midpoint = self.decode_config.proposal_cost_model_gap_logit_midpoint
        scale = self.decode_config.proposal_cost_model_gap_logit_scale
        normalized_gap = (proposal_logit_gap - midpoint) / scale
        if normalized_gap >= 0.0:
            exponent = math.exp(-normalized_gap)
            probability = 1.0 / (1.0 + exponent)
        else:
            exponent = math.exp(normalized_gap)
            probability = exponent / (1.0 + exponent)
        return min(1.0, max(0.0, probability)), None

    @profiled("decoder.cost_model_proposal_decision")
    def _should_continue_cost_model_proposal(
        self,
        *,
        proposal_logit_gap: float,
        cumulative_survival_probability: float,
    ) -> tuple[bool, float, float]:
        estimated_accept_probability = self._estimate_cost_model_accept_probability_from_logit_gap(
            proposal_logit_gap=proposal_logit_gap,
        )
        draft_append_ms = self.decode_config.proposal_cost_model_draft_append_ms
        future_token_value_ms = (
            self.decode_config.proposal_cost_model_future_token_value_ms
        )
        if draft_append_ms is None or future_token_value_ms is None:
            raise RuntimeError(
                "Cost-model proposal controller is enabled without the required cost inputs."
            )
        expected_continue_value_ms = (
            cumulative_survival_probability
            * estimated_accept_probability
            * future_token_value_ms
        ) - draft_append_ms
        should_continue = (
            expected_continue_value_ms >= self.decode_config.proposal_cost_model_margin_ms
        )
        return should_continue, estimated_accept_probability, expected_continue_value_ms

    def _estimate_round_level_future_accept_probability(
        self,
        *,
        previous_round_state_label: str,
        step_index: int,
        quality_adjustment: float = 0.0,
        previous_cumulative_accept_probability: float | None = None,
    ) -> tuple[float, str | None]:
        if self._acceptance_calibration_model is None:
            raise RuntimeError(
                "Round-level cost-model controller requires a loaded acceptance calibration."
            )
        future_prior = self._acceptance_calibration_model.prior_accept_probability(
            layer_variant_label=self._draft_layer_variant_label,
            previous_round_state_label=previous_round_state_label,
            step_index=step_index,
        )
        adjusted_future_prior = self._shift_probability_by_logit(
            probability=future_prior,
            logit_shift=quality_adjustment,
        )
        adjusted_future_prior = self._clamp_cumulative_accept_probability(
            probability=adjusted_future_prior,
            previous_cumulative_accept_probability=previous_cumulative_accept_probability,
        )
        return (
            adjusted_future_prior,
            self._resolve_acceptance_context_key(
                previous_round_state_label=previous_round_state_label,
            ),
        )

    def _resolve_round_level_guardrail_reason(
        self,
        *,
        observed_proposal_logit_gaps: Sequence[float],
        proposal_length_cap: int,
        previous_round_state_label: str,
    ) -> str | None:
        threshold = (
            self.decode_config.proposal_cost_model_after_full_accept_logit_gap_threshold
        )
        if threshold is None:
            return None
        if previous_round_state_label != PROPOSAL_ROUND_STATE_AFTER_FULL_ACCEPT:
            return None
        if proposal_length_cap <= len(observed_proposal_logit_gaps):
            return None
        if len(observed_proposal_logit_gaps) != 1:
            return None
        proposal_logit_gap = observed_proposal_logit_gaps[0]
        if proposal_logit_gap >= threshold:
            return None
        return "after_full_accept_logit_gap_guardrail"

    def _resolve_round_level_quality_adjustment(
        self,
        *,
        observed_accept_probabilities: Sequence[float],
        previous_round_state_label: str,
    ) -> float:
        quality_weight = self.decode_config.proposal_cost_model_observed_quality_weight
        if quality_weight <= 0.0:
            return 0.0
        if self._acceptance_calibration_model is None:
            raise RuntimeError(
                "Round-level cost-model controller requires a loaded acceptance calibration."
            )
        if not observed_accept_probabilities:
            return 0.0
        weighted_residual_total = 0.0
        total_weight = 0.0
        for step_index, observed_accept_probability in enumerate(
            observed_accept_probabilities,
            start=1,
        ):
            prior_accept_probability = (
                self._acceptance_calibration_model.prior_accept_probability(
                    layer_variant_label=self._draft_layer_variant_label,
                    previous_round_state_label=previous_round_state_label,
                    step_index=step_index,
                )
            )
            step_weight = float(step_index)
            weighted_residual_total += (
                step_weight
                * (
                    self._probability_to_logit(observed_accept_probability)
                    - self._probability_to_logit(prior_accept_probability)
                )
            )
            total_weight += step_weight
        if total_weight <= 0.0:
            return 0.0
        return quality_weight * (weighted_residual_total / total_weight)

    def _estimate_round_controller_prior_cumulative_accept_probabilities(
        self,
        *,
        observed_count: int,
        previous_round_state_label: str,
    ) -> list[float]:
        if observed_count <= 0:
            return []
        if self._acceptance_calibration_model is None:
            raise RuntimeError(
                "Round-level cost-model controller requires a loaded acceptance calibration."
            )

        prior_probabilities: list[float] = []
        for step_index in range(1, observed_count + 1):
            prior_accept_probability = self._acceptance_calibration_model.prior_accept_probability(
                layer_variant_label=self._draft_layer_variant_label,
                previous_round_state_label=previous_round_state_label,
                step_index=step_index,
            )
            prior_probabilities.append(
                self._clamp_cumulative_accept_probability(
                    probability=prior_accept_probability,
                    previous_cumulative_accept_probability=(
                        prior_probabilities[-1] if prior_probabilities else None
                    ),
                )
            )
        return prior_probabilities

    def _score_round_level_candidate(
        self,
        *,
        cumulative_accept_probabilities: Sequence[float],
        total_length: int,
        observed_count: int,
        remaining_generation_budget: int,
    ) -> float:
        draft_append_ms = self.decode_config.proposal_cost_model_draft_append_ms
        future_token_value_ms = self.decode_config.proposal_cost_model_future_token_value_ms
        if draft_append_ms is None or future_token_value_ms is None:
            raise RuntimeError(
                "Round-level cost-model controller is missing draft or token-value inputs."
            )
        expected_emitted_tokens = self._expected_round_emitted_tokens(
            cumulative_accept_probabilities=cumulative_accept_probabilities,
            total_length=total_length,
            remaining_generation_budget=remaining_generation_budget,
        )
        future_draft_append_calls = max(0, total_length - observed_count)
        expected_round_cost_ms = (
            self._resolve_round_level_target_verify_ms(total_length)
            + future_draft_append_calls * draft_append_ms
        )
        return (expected_emitted_tokens * future_token_value_ms) - expected_round_cost_ms

    def _select_best_total_score_round_level_cost_model_plan(
        self,
        *,
        observed_proposal_logit_gaps: Sequence[float],
        observed_cumulative_accept_probabilities: Sequence[float],
        proposal_length_cap: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
        quality_adjustment: float,
    ) -> tuple[int, float, str | None]:
        observed_count = len(observed_cumulative_accept_probabilities)
        acceptance_context_key: str | None = None
        candidate_scores: list[tuple[int, float]] = []
        for total_length in range(observed_count, proposal_length_cap + 1):
            cumulative_accept_probabilities = list(observed_cumulative_accept_probabilities)
            for future_step_index in range(observed_count + 1, total_length + 1):
                if future_step_index == observed_count + 1 and observed_proposal_logit_gaps:
                    future_accept_probability, future_context_key = (
                        self._estimate_round_level_future_accept_probability_from_observed_gap(
                            previous_round_state_label=previous_round_state_label,
                            observed_step_index=observed_count,
                            observed_gap=observed_proposal_logit_gaps[-1],
                            future_step_index=future_step_index,
                            quality_adjustment=quality_adjustment,
                            previous_cumulative_accept_probability=(
                                cumulative_accept_probabilities[-1]
                                if cumulative_accept_probabilities
                                else None
                            ),
                        )
                    )
                else:
                    future_accept_probability, future_context_key = (
                        self._estimate_round_level_future_accept_probability(
                            previous_round_state_label=previous_round_state_label,
                            step_index=future_step_index,
                            quality_adjustment=quality_adjustment,
                            previous_cumulative_accept_probability=(
                                cumulative_accept_probabilities[-1]
                                if cumulative_accept_probabilities
                                else None
                            ),
                        )
                    )
                cumulative_accept_probabilities.append(future_accept_probability)
                if acceptance_context_key is None:
                    acceptance_context_key = future_context_key
            candidate_scores.append(
                (
                    total_length,
                    self._score_round_level_candidate(
                        cumulative_accept_probabilities=cumulative_accept_probabilities,
                        total_length=total_length,
                        observed_count=observed_count,
                        remaining_generation_budget=remaining_generation_budget,
                    ),
                )
            )
        selected_total_length, best_score_ms = max(
            candidate_scores,
            key=lambda item: (item[1], -item[0]),
        )
        return selected_total_length, best_score_ms, acceptance_context_key

    def _select_greedy_marginal_round_level_cost_model_plan(
        self,
        *,
        observed_proposal_logit_gaps: Sequence[float],
        observed_cumulative_accept_probabilities: Sequence[float],
        proposal_length_cap: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
        quality_adjustment: float,
        stop_score_ms: float,
    ) -> tuple[int, float, str | None, float | None]:
        observed_count = len(observed_cumulative_accept_probabilities)
        acceptance_context_key: str | None = None
        current_cumulative_accept_probabilities = list(observed_cumulative_accept_probabilities)
        current_score_ms = stop_score_ms
        selected_total_length = observed_count
        best_score_ms = stop_score_ms
        margin_ms = self.decode_config.proposal_cost_model_margin_ms
        first_marginal_future_accept_probability: float | None = None

        for future_step_index in range(observed_count + 1, proposal_length_cap + 1):
            if future_step_index == observed_count + 1 and observed_proposal_logit_gaps:
                future_accept_probability, future_context_key = (
                    self._estimate_round_level_future_accept_probability_from_observed_gap(
                        previous_round_state_label=previous_round_state_label,
                        observed_step_index=observed_count,
                        observed_gap=observed_proposal_logit_gaps[-1],
                        future_step_index=future_step_index,
                        quality_adjustment=quality_adjustment,
                        previous_cumulative_accept_probability=(
                            current_cumulative_accept_probabilities[-1]
                            if current_cumulative_accept_probabilities
                            else None
                        ),
                    )
                )
                if first_marginal_future_accept_probability is None:
                    first_marginal_future_accept_probability = future_accept_probability
            else:
                future_accept_probability, future_context_key = (
                    self._estimate_round_level_future_accept_probability(
                        previous_round_state_label=previous_round_state_label,
                        step_index=future_step_index,
                        quality_adjustment=quality_adjustment,
                        previous_cumulative_accept_probability=(
                            current_cumulative_accept_probabilities[-1]
                            if current_cumulative_accept_probabilities
                            else None
                        ),
                    )
                )
            if acceptance_context_key is None:
                acceptance_context_key = future_context_key
            candidate_cumulative_accept_probabilities = [
                *current_cumulative_accept_probabilities,
                future_accept_probability,
            ]
            candidate_total_length = len(candidate_cumulative_accept_probabilities)
            candidate_score_ms = self._score_round_level_candidate(
                cumulative_accept_probabilities=candidate_cumulative_accept_probabilities,
                total_length=candidate_total_length,
                observed_count=observed_count,
                remaining_generation_budget=remaining_generation_budget,
            )
            marginal_gain_ms = candidate_score_ms - current_score_ms
            if marginal_gain_ms < margin_ms:
                break
            current_cumulative_accept_probabilities = candidate_cumulative_accept_probabilities
            current_score_ms = candidate_score_ms
            selected_total_length = candidate_total_length
            best_score_ms = candidate_score_ms
        return (
            selected_total_length,
            best_score_ms,
            acceptance_context_key,
            first_marginal_future_accept_probability,
        )

    def _select_learned_binary_round_level_cost_model_plan(
        self,
        *,
        observed_proposal_logit_gaps: Sequence[float],
        proposal_length_cap: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
        stop_score_ms: float,
    ) -> tuple[int, float, float]:
        artifact = self._learned_round_controller_artifact
        if artifact is None:
            raise RuntimeError(
                "Round-level learned controller is missing a loaded artifact."
            )
        observed_count = len(observed_proposal_logit_gaps)
        if observed_count >= proposal_length_cap:
            return observed_count, stop_score_ms, 0.0

        feature_dict = build_learned_round_controller_feature_dict(
            observed_proposal_logit_gaps=[float(gap) for gap in observed_proposal_logit_gaps],
            observed_count=observed_count,
            proposal_length_cap=proposal_length_cap,
            remaining_generation_budget=remaining_generation_budget,
            previous_round_state_label=previous_round_state_label,
        )
        should_continue, continue_probability = artifact.should_continue(feature_dict)
        expected_utility_delta_ms = artifact.expected_utility_delta_ms(feature_dict)
        if not should_continue:
            return observed_count, stop_score_ms, continue_probability
        return (
            observed_count + 1,
            stop_score_ms + expected_utility_delta_ms,
            continue_probability,
        )

    def _select_learned_total_length_round_level_cost_model_plan(
        self,
        *,
        observed_proposal_logit_gaps: Sequence[float],
        observed_cumulative_accept_probabilities: Sequence[float],
        proposal_length_cap: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
        quality_adjustment: float,
    ) -> tuple[int, float, float, str | None]:
        artifact = self._learned_round_controller_artifact
        if artifact is None:
            raise RuntimeError(
                "Round-level learned controller is missing a loaded artifact."
            )
        if self._acceptance_calibration_model is None:
            raise RuntimeError(
                "Round-level learned total-length controller requires a loaded "
                "acceptance calibration."
            )

        observed_count = len(observed_cumulative_accept_probabilities)
        observed_prior_cumulative_accept_probabilities = (
            self._estimate_round_controller_prior_cumulative_accept_probabilities(
                observed_count=observed_count,
                previous_round_state_label=previous_round_state_label,
            )
        )
        candidate_infos, _ = build_learned_round_controller_total_length_candidate_infos(
            observed_proposal_logit_gaps=observed_proposal_logit_gaps,
            observed_cumulative_accept_probabilities=observed_cumulative_accept_probabilities,
            proposal_length_cap=proposal_length_cap,
            remaining_generation_budget=remaining_generation_budget,
            previous_round_state_label=previous_round_state_label,
            quality_adjustment=quality_adjustment,
            acceptance_calibration_model=self._acceptance_calibration_model,
            draft_layer_variant_label=self._draft_layer_variant_label,
            decode_config=self.decode_config,
        )
        if not candidate_infos:
            raise RuntimeError(
                "Expected at least one candidate when selecting learned total length."
            )

        stop_candidate_baseline_score_ms = next(
            candidate_info.baseline_score_ms
            for candidate_info in candidate_infos
            if candidate_info.total_length == observed_count
        )
        stop_candidate_verify_cost_ms = next(
            candidate_info.verify_cost_ms
            for candidate_info in candidate_infos
            if candidate_info.total_length == observed_count
        )
        stop_candidate_expected_emitted_tokens = next(
            candidate_info.expected_emitted_tokens
            for candidate_info in candidate_infos
            if candidate_info.total_length == observed_count
        )
        acceptance_context_key = self._resolve_acceptance_context_key(
            previous_round_state_label=previous_round_state_label,
        )
        scored_candidates: list[tuple[int, float]] = []
        stop_score_ms: float | None = None
        for candidate_info in candidate_infos:
            feature_dict = build_learned_round_controller_total_length_feature_dict(
                observed_proposal_logit_gaps=[float(gap) for gap in observed_proposal_logit_gaps],
                observed_count=observed_count,
                proposal_length_cap=proposal_length_cap,
                remaining_generation_budget=remaining_generation_budget,
                previous_round_state_label=previous_round_state_label,
                observed_cumulative_accept_probabilities=list(
                    observed_cumulative_accept_probabilities
                ),
                observed_prior_cumulative_accept_probabilities=list(
                    observed_prior_cumulative_accept_probabilities
                ),
                quality_adjustment=quality_adjustment,
                stop_candidate_total_length=observed_count,
                candidate_total_length=candidate_info.total_length,
                candidate_cumulative_accept_probabilities=(
                    candidate_info.cumulative_accept_probabilities
                ),
                candidate_expected_emitted_tokens=candidate_info.expected_emitted_tokens,
                stop_candidate_expected_emitted_tokens=(
                    stop_candidate_expected_emitted_tokens
                ),
                candidate_verify_cost_ms=candidate_info.verify_cost_ms,
                candidate_baseline_score_ms=candidate_info.baseline_score_ms,
                stop_candidate_baseline_score_ms=stop_candidate_baseline_score_ms,
                stop_candidate_verify_cost_ms=stop_candidate_verify_cost_ms,
            )
            predicted_utility_ms = artifact.predict_candidate_utility_ms(feature_dict)
            scored_candidates.append((candidate_info.total_length, predicted_utility_ms))
            if candidate_info.total_length == observed_count:
                stop_score_ms = predicted_utility_ms

        if stop_score_ms is None:
            raise RuntimeError("Learned total-length candidates must include stop length.")

        selected_total_length, best_score_ms = max(
            scored_candidates,
            key=lambda item: (item[1], -item[0]),
        )
        return (
            selected_total_length,
            best_score_ms,
            stop_score_ms,
            acceptance_context_key,
        )

    def _estimate_round_level_future_accept_probability_from_observed_gap(
        self,
        *,
        previous_round_state_label: str,
        observed_step_index: int,
        observed_gap: float,
        future_step_index: int,
        quality_adjustment: float = 0.0,
        previous_cumulative_accept_probability: float | None = None,
    ) -> tuple[float, str | None]:
        if self._acceptance_calibration_model is None:
            raise RuntimeError(
                "Round-level cost-model controller requires a loaded acceptance calibration."
            )
        adjusted_future_prior, acceptance_context_key = (
            self._estimate_round_level_future_accept_probability(
                previous_round_state_label=previous_round_state_label,
                step_index=future_step_index,
                quality_adjustment=quality_adjustment,
                previous_cumulative_accept_probability=previous_cumulative_accept_probability,
            )
        )
        direct_next_step_probability = (
            self._acceptance_calibration_model.estimate_next_step_accept_probability_from_observed_gap(
                gap=observed_gap,
                layer_variant_label=self._draft_layer_variant_label,
                previous_round_state_label=previous_round_state_label,
                observed_step_index=observed_step_index,
                fallback_prior_probability=adjusted_future_prior,
            )
        )
        return (
            self._clamp_cumulative_accept_probability(
                probability=min(1.0, max(0.0, direct_next_step_probability)),
                previous_cumulative_accept_probability=previous_cumulative_accept_probability,
            ),
            acceptance_context_key,
        )

    @profiled("decoder.round_level_cost_model_plan")
    def _select_round_level_cost_model_plan(
        self,
        *,
        observed_proposal_logit_gaps: Sequence[float],
        proposal_length_cap: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
    ) -> _RoundCostModelPlan:
        observed_count = len(observed_proposal_logit_gaps)
        if observed_count <= 0:
            raise ValueError("Round-level cost model requires at least one observed proposal gap.")
        draft_append_ms = self.decode_config.proposal_cost_model_draft_append_ms
        future_token_value_ms = self.decode_config.proposal_cost_model_future_token_value_ms
        if draft_append_ms is None or future_token_value_ms is None:
            raise RuntimeError(
                "Round-level cost-model controller is missing draft or token-value inputs."
            )
        observed_cumulative_accept_probabilities: list[float] = []
        acceptance_context_key: str | None = None
        for step_offset, proposal_logit_gap in enumerate(observed_proposal_logit_gaps):
            estimated_accept_probability, acceptance_context_key = (
                self._estimate_cost_model_accept_probability_and_context_from_logit_gap(
                    proposal_logit_gap=proposal_logit_gap,
                    previous_round_state_label=previous_round_state_label,
                    step_index=step_offset + 1,
                )
            )
            observed_cumulative_accept_probabilities.append(
                self._clamp_cumulative_accept_probability(
                    probability=estimated_accept_probability,
                    previous_cumulative_accept_probability=(
                        observed_cumulative_accept_probabilities[-1]
                        if observed_cumulative_accept_probabilities
                        else None
                    ),
                )
            )
        quality_adjustment = self._resolve_round_level_quality_adjustment(
            observed_accept_probabilities=observed_cumulative_accept_probabilities,
            previous_round_state_label=previous_round_state_label,
        )
        stop_score_ms = self._score_round_level_candidate(
            cumulative_accept_probabilities=observed_cumulative_accept_probabilities,
            total_length=observed_count,
            observed_count=observed_count,
            remaining_generation_budget=remaining_generation_budget,
        )
        guardrail_reason = self._resolve_round_level_guardrail_reason(
            observed_proposal_logit_gaps=observed_proposal_logit_gaps,
            proposal_length_cap=proposal_length_cap,
            previous_round_state_label=previous_round_state_label,
        )
        round_selection_mode = self.decode_config.proposal_cost_model_round_selection_mode
        marginal_future_accept_probability: float | None = None
        continue_probability: float | None = None
        if guardrail_reason is not None:
            best_score_ms = stop_score_ms
            selected_total_length = observed_count
        elif round_selection_mode == "learned_binary":
            (
                selected_total_length,
                best_score_ms,
                continue_probability,
            ) = self._select_learned_binary_round_level_cost_model_plan(
                observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                proposal_length_cap=proposal_length_cap,
                remaining_generation_budget=remaining_generation_budget,
                previous_round_state_label=previous_round_state_label,
                stop_score_ms=stop_score_ms,
            )
        elif round_selection_mode == "learned_total_length":
            (
                selected_total_length,
                best_score_ms,
                stop_score_ms,
                future_acceptance_context_key,
            ) = self._select_learned_total_length_round_level_cost_model_plan(
                observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                observed_cumulative_accept_probabilities=observed_cumulative_accept_probabilities,
                proposal_length_cap=proposal_length_cap,
                remaining_generation_budget=remaining_generation_budget,
                previous_round_state_label=previous_round_state_label,
                quality_adjustment=quality_adjustment,
            )
            if acceptance_context_key is None:
                acceptance_context_key = future_acceptance_context_key
        elif round_selection_mode == "greedy_marginal":
            (
                selected_total_length,
                best_score_ms,
                future_acceptance_context_key,
                marginal_future_accept_probability,
            ) = self._select_greedy_marginal_round_level_cost_model_plan(
                observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                observed_cumulative_accept_probabilities=observed_cumulative_accept_probabilities,
                proposal_length_cap=proposal_length_cap,
                remaining_generation_budget=remaining_generation_budget,
                previous_round_state_label=previous_round_state_label,
                quality_adjustment=quality_adjustment,
                stop_score_ms=stop_score_ms,
            )
            if acceptance_context_key is None:
                acceptance_context_key = future_acceptance_context_key
        else:
            (
                selected_total_length,
                best_score_ms,
                future_acceptance_context_key,
            ) = self._select_best_total_score_round_level_cost_model_plan(
                observed_proposal_logit_gaps=observed_proposal_logit_gaps,
                observed_cumulative_accept_probabilities=observed_cumulative_accept_probabilities,
                proposal_length_cap=proposal_length_cap,
                remaining_generation_budget=remaining_generation_budget,
                previous_round_state_label=previous_round_state_label,
                quality_adjustment=quality_adjustment,
            )
            if acceptance_context_key is None:
                acceptance_context_key = future_acceptance_context_key
        return _RoundCostModelPlan(
            selected_total_length=selected_total_length,
            best_score_ms=best_score_ms,
            stop_score_ms=stop_score_ms,
            score_improvement_ms=(best_score_ms - stop_score_ms),
            selected_accept_probability=observed_cumulative_accept_probabilities[-1],
            quality_adjustment=quality_adjustment,
            acceptance_context_key=acceptance_context_key,
            guardrail_reason=guardrail_reason,
            round_selection_mode=round_selection_mode,
            continue_probability=continue_probability,
            marginal_future_accept_probability=marginal_future_accept_probability,
        )

    def _expected_round_emitted_tokens(
        self,
        *,
        cumulative_accept_probabilities: Sequence[float],
        total_length: int,
        remaining_generation_budget: int,
    ) -> float:
        if total_length <= 0:
            return 0.0
        if len(cumulative_accept_probabilities) != total_length:
            raise ValueError(
                "Expected one cumulative acceptance probability per proposal position."
            )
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

    def _clamp_cumulative_accept_probability(
        self,
        *,
        probability: float,
        previous_cumulative_accept_probability: float | None,
    ) -> float:
        clamped_probability = min(1.0, max(0.0, float(probability)))
        if previous_cumulative_accept_probability is None:
            return clamped_probability
        return min(clamped_probability, float(previous_cumulative_accept_probability))

    def _shift_probability_by_logit(
        self,
        *,
        probability: float,
        logit_shift: float,
    ) -> float:
        if logit_shift == 0.0:
            return min(1.0, max(0.0, float(probability)))
        shifted_logit = self._probability_to_logit(probability) + float(logit_shift)
        return 1.0 / (1.0 + math.exp(-shifted_logit))

    def _probability_to_logit(self, probability: float) -> float:
        epsilon = 1e-6
        clamped_probability = min(1.0 - epsilon, max(epsilon, float(probability)))
        return math.log(clamped_probability / (1.0 - clamped_probability))

    def _resolve_round_level_target_verify_ms(self, proposal_length: int) -> float:
        verify_ms_by_length = (
            self.decode_config.proposal_cost_model_target_verify_ms_by_proposal_length
        )
        if verify_ms_by_length:
            index = max(0, min(int(proposal_length) - 1, len(verify_ms_by_length) - 1))
            return float(verify_ms_by_length[index])
        verify_ms = self.decode_config.proposal_cost_model_target_verify_ms
        if verify_ms is None:
            raise RuntimeError(
                "Round-level cost-model controller requires target verify cost inputs."
            )
        return float(verify_ms)

    def _resolve_acceptance_context_key(
        self,
        *,
        previous_round_state_label: str,
    ) -> str | None:
        if self._acceptance_calibration_model is None:
            return None
        for context_key in build_acceptance_context_lookup_order(
            layer_variant_label=self._draft_layer_variant_label,
            previous_round_state_label=previous_round_state_label,
        ):
            if context_key in self._acceptance_calibration_model.contexts:
                return context_key
        return "default"

    def _should_stop_greedy_proposal_early(self, *, proposal_logit_gap: float | None) -> bool:
        if not self._uses_deterministic_greedy_verify():
            return False
        if self._uses_step_level_cost_model_controller():
            return False
        threshold = self.decode_config.proposal_logit_gap_threshold
        if threshold is None:
            return False
        if proposal_logit_gap is None:
            return False
        return proposal_logit_gap < threshold

    def _should_compute_greedy_proposal_logit_gap(
        self,
        *,
        step_index: int,
        is_last_proposal_token: bool,
        collect_greedy_proposal_logit_gaps: bool = False,
    ) -> bool:
        if not self._uses_deterministic_greedy_verify():
            return False
        if (
            self.decode_config.proposal_logit_gap_threshold is None
            and not self._uses_cost_model_proposal_controller()
            and not collect_greedy_proposal_logit_gaps
        ):
            return False
        if is_last_proposal_token and not self._uses_round_level_cost_model_controller():
            return False
        if is_last_proposal_token and self._uses_round_level_cost_model_controller():
            return False
        return (step_index + 1) >= self.decode_config.proposal_logit_gap_start_step

    def _resolve_round_mode(
        self,
        *,
        draft_session: ModelSession,
        remaining: int,
        proposal_length_cap: int,
        previous_round_state_label: str,
        force_single_step_next_round: bool,
        single_step_cooldown_remaining: int,
        single_step_cooldown_reason: str | None,
    ) -> tuple[str, str | None]:
        if remaining <= 1:
            return "speculative", None
        if force_single_step_next_round:
            return "single_step", "after_correction"
        if single_step_cooldown_remaining > 0:
            return "single_step", single_step_cooldown_reason
        if self._should_use_round_start_single_step_logit_gap(draft_session.current_logits):
            return "single_step", "round_start_logit_gap"
        if self._should_use_round_start_target_only(
            logits=draft_session.current_logits,
            proposal_length_cap=proposal_length_cap,
            remaining_generation_budget=remaining,
            previous_round_state_label=previous_round_state_label,
        ):
            return "target_only", "learned_round_start_target_only"
        return "speculative", None

    @profiled("decoder.round_start_logit_gap")
    def _should_use_round_start_single_step_logit_gap(self, logits: torch.Tensor) -> bool:
        if not self._uses_deterministic_greedy_verify():
            return False
        threshold = self.decode_config.round_single_step_logit_gap_threshold
        if threshold is None:
            return False
        _, proposal_logit_gap = self._greedy_token_id_and_logit_gap_from_logits(logits)
        return proposal_logit_gap < threshold

    @profiled("decoder.round_start_target_only")
    def _should_use_round_start_target_only(
        self,
        *,
        logits: torch.Tensor,
        proposal_length_cap: int,
        remaining_generation_budget: int,
        previous_round_state_label: str,
    ) -> bool:
        if not self._uses_round_start_target_only_gate():
            return False
        if not self._uses_deterministic_greedy_verify():
            return False
        if proposal_length_cap <= 0:
            return False
        artifact = self._learned_round_controller_artifact
        if artifact is None:
            raise RuntimeError(
                "Round-start target-only gating requires a loaded learned controller."
            )
        if self._acceptance_calibration_model is None:
            raise RuntimeError(
                "Round-start target-only gating requires a loaded acceptance calibration."
            )

        _, proposal_logit_gap = self._greedy_token_id_and_logit_gap_from_logits(logits)
        observed_proposal_logit_gaps = [proposal_logit_gap]
        observed_count = 1
        observed_cumulative_accept_probabilities: list[float] = []
        estimated_accept_probability, _ = (
            self._estimate_cost_model_accept_probability_and_context_from_logit_gap(
                proposal_logit_gap=proposal_logit_gap,
                previous_round_state_label=previous_round_state_label,
                step_index=1,
            )
        )
        observed_cumulative_accept_probabilities.append(
            self._clamp_cumulative_accept_probability(
                probability=estimated_accept_probability,
                previous_cumulative_accept_probability=None,
            )
        )
        observed_prior_cumulative_accept_probabilities = (
            self._estimate_round_controller_prior_cumulative_accept_probabilities(
                observed_count=observed_count,
                previous_round_state_label=previous_round_state_label,
            )
        )
        quality_adjustment = self._resolve_round_level_quality_adjustment(
            observed_accept_probabilities=observed_cumulative_accept_probabilities,
            previous_round_state_label=previous_round_state_label,
        )
        candidate_infos = [
            build_learned_round_controller_target_only_candidate_info(
                decode_config=self.decode_config,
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
                acceptance_calibration_model=self._acceptance_calibration_model,
                draft_layer_variant_label=self._draft_layer_variant_label,
                decode_config=self.decode_config,
            )[0],
        ]
        stop_candidate_info = next(
            candidate_info
            for candidate_info in candidate_infos
            if candidate_info.total_length == 0
        )
        selected_total_length, _ = max(
            (
                (
                    candidate_info.total_length,
                    artifact.predict_candidate_utility_ms(
                        build_learned_round_controller_total_length_feature_dict(
                            observed_proposal_logit_gaps=[
                                float(gap) for gap in observed_proposal_logit_gaps
                            ],
                            observed_count=observed_count,
                            proposal_length_cap=proposal_length_cap,
                            remaining_generation_budget=remaining_generation_budget,
                            previous_round_state_label=previous_round_state_label,
                            observed_cumulative_accept_probabilities=list(
                                observed_cumulative_accept_probabilities
                            ),
                            observed_prior_cumulative_accept_probabilities=list(
                                observed_prior_cumulative_accept_probabilities
                            ),
                            quality_adjustment=quality_adjustment,
                            stop_candidate_total_length=0,
                            candidate_total_length=candidate_info.total_length,
                            candidate_cumulative_accept_probabilities=(
                                candidate_info.cumulative_accept_probabilities
                            ),
                            candidate_expected_emitted_tokens=(
                                candidate_info.expected_emitted_tokens
                            ),
                            stop_candidate_expected_emitted_tokens=(
                                stop_candidate_info.expected_emitted_tokens
                            ),
                            candidate_verify_cost_ms=candidate_info.verify_cost_ms,
                            candidate_baseline_score_ms=(
                                candidate_info.baseline_score_ms
                            ),
                            stop_candidate_baseline_score_ms=(
                                stop_candidate_info.baseline_score_ms
                            ),
                            stop_candidate_verify_cost_ms=(
                                stop_candidate_info.verify_cost_ms
                            ),
                        )
                    ),
                )
                for candidate_info in candidate_infos
            ),
            key=lambda item: (item[1], -item[0]),
        )
        return selected_total_length == 0

    def _execute_target_only_round(
        self,
        *,
        draft_session: ModelSession,
        target_session: ModelSession,
        deferred_target_token_id: int | None,
        full_ids: list[int],
        generated_ids: list[int],
        trace: RoundTrace | None,
        metrics: MetricsTracker,
    ) -> tuple[ModelSession, ModelSession, int | None, bool]:
        if deferred_target_token_id is not None:
            with forward_breakdown_scope("target.target_only_sync_append_token"):
                target_session.append_token(int(deferred_target_token_id))
            metrics.record_target_call()
            deferred_target_token_id = None

        current_logits = target_session.current_logits
        if self._uses_deterministic_greedy_verify():
            target_only_token_id = self._greedy_token_id_from_logits(current_logits)
        else:
            target_distribution = self.sampler.distribution_from_logits(current_logits)
            target_only_token_id = self.sampler.sample_token(target_distribution)

        self._append_token(
            token_id=target_only_token_id,
            full_ids=full_ids,
            generated_ids=generated_ids,
            metrics=metrics,
            trace=trace,
            event="target_only",
        )
        stopped_by_eos = self._is_eos(target_only_token_id)
        if stopped_by_eos or len(generated_ids) >= self.decode_config.max_new_tokens:
            return draft_session, target_session, deferred_target_token_id, stopped_by_eos

        with forward_breakdown_scope("draft.target_only_catchup_append_token"):
            draft_session.append_token(int(target_only_token_id))
        metrics.record_draft_call()

        if self._should_defer_target_token_after_commit():
            deferred_target_token_id = int(target_only_token_id)
        else:
            with forward_breakdown_scope("target.target_only_commit_append_token"):
                target_session.append_token(int(target_only_token_id))
            metrics.record_target_call()
        return draft_session, target_session, deferred_target_token_id, stopped_by_eos

    def _should_start_zero_accept_cooldown(
        self,
        *,
        consecutive_zero_accept_rounds: int,
    ) -> bool:
        threshold = self.decode_config.round_single_step_after_zero_accept_rounds
        if threshold is None:
            return False
        return consecutive_zero_accept_rounds >= threshold

    def _should_start_low_accept_cooldown(
        self,
        *,
        consecutive_low_accept_rounds: int,
    ) -> bool:
        threshold = self.decode_config.round_single_step_after_low_accept_rounds
        if threshold is None:
            return False
        return consecutive_low_accept_rounds >= threshold

    def _is_low_accept_round(
        self,
        *,
        all_accepted: bool,
        accepted_count: int,
    ) -> bool:
        if all_accepted:
            return False
        return (
            accepted_count
            <= self.decode_config.round_single_step_low_accept_max_accepted_tokens
        )

    def _resolve_round_end_single_step_cooldown_reason(
        self,
        *,
        consecutive_zero_accept_rounds: int,
        consecutive_low_accept_rounds: int,
    ) -> str | None:
        if self._should_start_zero_accept_cooldown(
            consecutive_zero_accept_rounds=consecutive_zero_accept_rounds
        ):
            return "zero_accept_cooldown"
        if self._should_start_low_accept_cooldown(
            consecutive_low_accept_rounds=consecutive_low_accept_rounds
        ):
            return "low_accept_cooldown"
        return None

    def _should_defer_target_token_after_commit(self) -> bool:
        return (
            self.decode_config.target_verify_mode == "cached_batched"
            and self._uses_deterministic_greedy_verify()
        )

    def _initial_round_gamma(self) -> int:
        return int(self.decode_config.gamma)

    def _adaptive_gamma_bounds(self) -> tuple[int, int] | None:
        if (
            self.decode_config.adaptive_gamma_min is None
            or self.decode_config.adaptive_gamma_max is None
        ):
            return None
        return (
            int(self.decode_config.adaptive_gamma_min),
            int(self.decode_config.adaptive_gamma_max),
        )

    def _gamma_after_all_accepted(self, *, current_round_gamma: int) -> int:
        bounds = self._adaptive_gamma_bounds()
        if bounds is None:
            return current_round_gamma
        adaptive_min, adaptive_max = bounds
        next_gamma = min(adaptive_max, current_round_gamma + 1)
        return max(adaptive_min, next_gamma)

    def _gamma_after_rejection(
        self,
        *,
        current_round_gamma: int,
        accepted_count: int,
    ) -> int:
        bounds = self._adaptive_gamma_bounds()
        if bounds is None:
            return current_round_gamma
        adaptive_min, adaptive_max = bounds
        next_gamma = max(adaptive_min, accepted_count + 1)
        return min(adaptive_max, next_gamma)

    def _prepare_target_cached_batched_round(
        self,
        *,
        target_session: ModelSession,
        proposed_ids: Sequence[int],
        deferred_target_token_id: int | None,
        metrics: MetricsTracker,
    ) -> tuple[list[torch.Tensor], int, int | None, ModelSession, list[int]]:
        verification_prefix_length = target_session.prefix_length
        verification_session = (
            target_session if target_session.supports_rewind else target_session.fork()
        )
        verification_leading_token_ids: list[int] = []
        if deferred_target_token_id is None:
            verification_ids = [int(token_id) for token_id in proposed_ids]
            target_round_logits = [verification_session.current_logits]
        else:
            verification_prefix_length += 1
            verification_leading_token_ids = [int(deferred_target_token_id)]
            verification_ids = [
                int(deferred_target_token_id),
                *[int(token_id) for token_id in proposed_ids],
            ]
            target_round_logits = []

        with profile_block("decoder.target_cached_batched_verify_call"):
            target_round_logits.extend(verification_session.append_tokens(verification_ids))
        metrics.record_target_call(
            verification_session.append_tokens_call_count(verification_ids)
        )
        target_round_logits = self._maybe_refresh_live_target_extra_logits(
            target_session=target_session,
            target_round_logits=target_round_logits,
            deferred_target_token_id=deferred_target_token_id,
            proposed_ids=proposed_ids,
            metrics=metrics,
        )
        return (
            target_round_logits,
            verification_prefix_length,
            None,
            verification_session,
            verification_leading_token_ids,
        )

    @profiled("decoder.refresh_live_target_extra_logits")
    def _maybe_refresh_live_target_extra_logits(
        self,
        *,
        target_session: ModelSession,
        target_round_logits: list[torch.Tensor],
        deferred_target_token_id: int | None,
        proposed_ids: Sequence[int],
        metrics: MetricsTracker,
    ) -> list[torch.Tensor]:
        # Keep this repair intentionally narrow. It only applies to the maintained
        # HF greedy cached-batched path, and only when the extra-token row shows a
        # low-gap live drift while fresh batched/full references agree on the top-1.
        if deferred_target_token_id is None:
            return target_round_logits
        if not target_round_logits:
            return target_round_logits
        if not self._uses_deterministic_greedy_verify():
            return target_round_logits
        if self.decode_config.target_verify_mode != "cached_batched":
            return target_round_logits
        if not isinstance(self.target_model, HFModelAdapter):
            return target_round_logits
        if not isinstance(target_session, HFModelSession):
            return target_round_logits
        if not target_session.supports_rewind:
            return target_round_logits

        live_extra_logits = target_round_logits[-1]
        _, live_extra_logit_gap = self._greedy_token_id_and_logit_gap_from_logits(
            live_extra_logits
        )
        if live_extra_logit_gap > 0.125:
            return target_round_logits

        verification_ids = [
            int(deferred_target_token_id),
            *[int(token_id) for token_id in proposed_ids],
        ]
        current_prefix_token_ids = list(target_session.prefix_token_ids)
        if len(current_prefix_token_ids) < len(verification_ids):
            return target_round_logits
        prefix_before_round = current_prefix_token_ids[: -len(verification_ids)]

        fresh_batched_session = self.target_model.start_session(prefix_before_round)
        fresh_batched_rows = fresh_batched_session.append_tokens(verification_ids)
        metrics.record_target_call(
            1 + fresh_batched_session.append_tokens_call_count(verification_ids)
        )
        fresh_extra_logits = fresh_batched_rows[-1]

        fresh_full_session = self.target_model.start_session(current_prefix_token_ids)
        fresh_full_extra_logits = fresh_full_session.current_logits
        metrics.record_target_call()

        live_extra_token_id = self._greedy_token_id_from_logits(live_extra_logits)
        fresh_batched_extra_token_id = self._greedy_token_id_from_logits(fresh_extra_logits)
        fresh_full_extra_token_id = self._greedy_token_id_from_logits(fresh_full_extra_logits)
        if (
            fresh_batched_extra_token_id != fresh_full_extra_token_id
            or live_extra_token_id == fresh_batched_extra_token_id
        ):
            return target_round_logits

        target_session._past_key_values = fresh_batched_session._past_key_values
        target_session._current_logits = fresh_batched_session._current_logits
        target_session._prefix_token_ids = list(fresh_batched_session._prefix_token_ids)
        target_session._next_cache_position = fresh_batched_session._next_cache_position

        refreshed_target_round_logits = list(target_round_logits)
        refreshed_target_round_logits[-1] = fresh_extra_logits.clone()
        return refreshed_target_round_logits

    @profiled("decoder.advance_draft_after_single_step_accept")
    def _advance_draft_session_after_single_step_accept(
        self,
        *,
        proposal_session: ModelSession,
        accepted_token_id: int,
        metrics: MetricsTracker,
    ) -> ModelSession:
        with forward_breakdown_scope("draft.single_step_catchup_append_token"):
            proposal_session.append_token(int(accepted_token_id))
        metrics.record_draft_call()
        return proposal_session

    @profiled("decoder.advance_target_after_commit")
    def _advance_target_session_after_commit(
        self,
        *,
        target_session: ModelSession,
        token_id: int,
        deferred_target_token_id: int | None,
        metrics: MetricsTracker,
    ) -> tuple[ModelSession, int | None]:
        # On the SmolLM2 cached-batched greedy path, repeated cross-round single-token
        # appends drift. Defer the committed target token into the next round's batched
        # verify continuation so the target path stays on the better-aligned multi-token
        # cached append semantics.
        if self._should_defer_target_token_after_commit():
            return target_session, int(token_id)

        target_session.append_token(token_id)
        metrics.record_target_call()
        return target_session, deferred_target_token_id

    @profiled("decoder.advance_target_after_single_step_accept")
    def _advance_target_session_after_single_step_accept(
        self,
        *,
        target_session: ModelSession,
        verification_session: ModelSession,
        round_prefix_length: int,
        target_round_logits: list[torch.Tensor] | None,
        accepted_token_id: int,
        deferred_target_token_id: int | None,
        metrics: MetricsTracker,
    ) -> tuple[ModelSession, int | None]:
        if target_round_logits is not None:
            committed_prefix_length = round_prefix_length + 1
            committed_current_logits = target_round_logits[1]
            if target_session.supports_rewind:
                target_session.rewind(
                    prefix_length=committed_prefix_length,
                    current_logits=committed_current_logits,
                )
                return target_session, None
            return verification_session, None
        return self._advance_target_session_after_commit(
            target_session=target_session,
            token_id=accepted_token_id,
            deferred_target_token_id=deferred_target_token_id,
            metrics=metrics,
        )

    @profiled("decoder.commit_target_prefix_after_nonrewind_rejection")
    def _commit_target_prefix_after_nonrewind_rejection(
        self,
        *,
        target_session: ModelSession,
        verification_session: ModelSession,
        verification_leading_token_ids: Sequence[int],
        accepted_token_ids: Sequence[int],
        metrics: MetricsTracker,
    ) -> ModelSession:
        committed_token_ids = [
            *[int(token_id) for token_id in verification_leading_token_ids],
            *[int(token_id) for token_id in accepted_token_ids],
        ]
        if not committed_token_ids:
            return target_session
        with profile_block("decoder.target_nonrewind_replay_commit_call"):
            target_session.append_tokens(committed_token_ids)
        metrics.record_target_call(
            target_session.append_tokens_call_count(committed_token_ids)
        )
        return target_session
