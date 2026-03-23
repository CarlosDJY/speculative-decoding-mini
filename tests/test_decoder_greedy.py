import json
from dataclasses import dataclass

import pytest
import torch

from specdec.acceptance import GapAcceptanceCalibrationBuilder
from specdec.adapters.toy import BigramModelAdapter, BigramModelSession
from specdec.autoregressive import generate_autoregressive
from specdec.config import DecodeConfig, SamplingConfig
from specdec.decoder import SpeculativeDecoder
from specdec.learned_controller import (
    LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
    LEARNED_ROUND_CONTROLLER_FEATURE_NAMES,
    LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES,
    LearnedRoundControllerArtifact,
)
from specdec.metrics import MetricsTracker


def test_speculative_greedy_matches_target_only_greedy() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(gamma=2, max_new_tokens=4)
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    speculative_result = speculative.generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert speculative_result.generated_token_ids == baseline_ids
    assert target.decode(baseline_ids) == "A B C <eos>"
    assert any(trace.correction_token_id is not None for trace in speculative_result.round_traces)
    assert all(
        draw is None
        for trace in speculative_result.round_traces
        for draw in trace.uniform_draws
    )


def test_speculative_cached_batched_matches_target_only_greedy() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    speculative_result = speculative.generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert speculative_result.generated_token_ids == baseline_ids
    assert any(trace.correction_token_id is not None for trace in speculative_result.round_traces)
    assert all(
        draw is None
        for trace in speculative_result.round_traces
        for draw in trace.uniform_draws
    )


def test_rejection_path_reuses_rewindable_draft_session() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    # Round 1 rejects on the second proposed token. The decoder now defers the
    # final proposal append until after verify, so a rejected round does not spend
    # an extra draft append on the token that never gets committed.
    assert result.metrics.draft_model_calls == 4


def test_non_rewindable_rejection_path_batches_draft_replay() -> None:
    draft, target = _build_non_rewindable_batched_count_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    # The non-rewindable path still replays accepted+correction tokens via one
    # batched append_tokens(...) call, and it also benefits from deferring the
    # final proposal append that would otherwise be wasted on rejection.
    assert result.metrics.draft_model_calls == 4


def test_cached_batched_greedy_supports_non_rewindable_target_via_replay_commit() -> None:
    draft, target = _build_non_rewindable_target_batched_count_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    speculative_result = speculative.generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert speculative_result.generated_token_ids == baseline_ids
    assert speculative_result.metrics.target_model_calls >= 3


def test_cached_batched_greedy_defers_target_commit_into_next_verify() -> None:
    draft, target = _build_batched_count_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    # The toy greedy path finishes in two speculative rounds, so the target work is:
    # one initial session start plus one cached-batched verify per round.
    assert result.metrics.target_model_calls == 3


def test_all_accepted_greedy_batches_final_proposal_and_extra_draft_catchup() -> None:
    draft, target = _build_identical_batched_count_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    assert result.generated_token_ids == [0, 1, 2, 3]
    # Round 1 accepts both proposal tokens, then batches the final proposal token
    # plus the extra target token into one draft append_tokens(...) catch-up call.
    assert result.metrics.draft_model_calls == 3


def test_generate_without_trace_collection_preserves_tokens_and_metrics() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    with_traces = speculative.generate([], collect_traces=True)
    without_traces = speculative.generate([], collect_traces=False)

    assert with_traces.generated_token_ids == without_traces.generated_token_ids
    assert with_traces.metrics == without_traces.metrics
    assert without_traces.round_traces == []


def test_generate_can_collect_greedy_proposal_logit_gaps_without_enabling_controller() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate(
        [],
        collect_traces=True,
        collect_greedy_proposal_logit_gaps=True,
    )

    assert any(
        gap is not None
        for trace in result.round_traces
        for gap in trace.draft_token_logit_gaps
    )


def test_final_budget_round_skips_unneeded_last_draft_append() -> None:
    draft, target = _build_identical_models()
    decode_config = DecodeConfig(gamma=4, max_new_tokens=1)
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    assert result.generated_token_ids == [0]
    # One draft call is still needed to start the prefix session. The final
    # proposed token no longer needs a trailing append when generation ends.
    assert result.metrics.draft_model_calls == 1


def test_draft_proposal_stops_early_after_eos() -> None:
    draft, target = _build_immediate_eos_models()
    decode_config = DecodeConfig(gamma=4, max_new_tokens=4)
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    assert result.generated_token_ids == [3]
    assert result.metrics.stopped_by_eos is True
    # Once the draft proposes EOS, the rest of the proposal chunk and the EOS
    # append itself are unnecessary.
    assert result.metrics.draft_model_calls == 1
    assert len(result.round_traces) == 1
    assert result.round_traces[0].draft_token_ids == [3]


def test_greedy_proposal_logit_gap_threshold_shortens_rounds_without_breaking_correctness(
) -> None:
    draft, target = _build_models()
    baseline_decode_config = DecodeConfig(
        gamma=4,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    threshold_decode_config = DecodeConfig(
        gamma=4,
        proposal_logit_gap_threshold=1.0,
        proposal_logit_gap_start_step=1,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    baseline_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=baseline_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    threshold_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=threshold_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=threshold_decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert threshold_result.generated_token_ids == baseline_ids
    assert threshold_result.generated_token_ids == baseline_result.generated_token_ids
    assert threshold_result.metrics.draft_model_calls < baseline_result.metrics.draft_model_calls
    assert all(len(trace.draft_token_ids) == 1 for trace in threshold_result.round_traces)
    assert all(
        0.0 < probability < 1.0
        for trace in threshold_result.round_traces
        for probability in trace.draft_token_probabilities
    )


def test_greedy_proposal_logit_gap_start_step_delays_early_stop_without_breaking_correctness(
) -> None:
    draft, target = _build_models()
    immediate_decode_config = DecodeConfig(
        gamma=4,
        proposal_logit_gap_threshold=1.0,
        proposal_logit_gap_start_step=1,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    delayed_decode_config = DecodeConfig(
        gamma=4,
        proposal_logit_gap_threshold=1.0,
        proposal_logit_gap_start_step=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    immediate_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=immediate_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    delayed_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=delayed_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=delayed_decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert delayed_result.generated_token_ids == baseline_ids
    assert delayed_result.generated_token_ids == immediate_result.generated_token_ids
    assert all(len(trace.draft_token_ids) == 1 for trace in immediate_result.round_traces)
    assert any(len(trace.draft_token_ids) >= 2 for trace in delayed_result.round_traces)


def test_greedy_proposal_logit_gap_skips_final_proposal_step_when_it_cannot_change_control_flow(
) -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        proposal_logit_gap_threshold=1.0,
        proposal_logit_gap_start_step=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    call_counter = {"count": 0}
    original = decoder._greedy_token_id_and_logit_gap_from_logits

    def wrapped(logits):
        call_counter["count"] += 1
        return original(logits)

    decoder._greedy_token_id_and_logit_gap_from_logits = wrapped  # type: ignore[method-assign]
    result = decoder.generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert call_counter["count"] == 0


def test_cost_model_proposal_controller_can_continue_when_expected_value_is_high() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=100.0,
        proposal_cost_model_gap_logit_midpoint=0.0,
        proposal_cost_model_gap_logit_scale=1.0,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert any(
        decision is True
        for trace in result.round_traces
        for decision in trace.draft_token_cost_model_continue_decisions
    )
    assert any(len(trace.draft_token_ids) >= 2 for trace in result.round_traces)


def test_cost_model_proposal_controller_can_stop_early_when_expected_value_is_low() -> None:
    draft, target = _build_models()
    baseline_decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    cost_model_decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_draft_append_ms=100.0,
        proposal_cost_model_future_token_value_ms=1.0,
        proposal_cost_model_gap_logit_midpoint=0.0,
        proposal_cost_model_gap_logit_scale=1.0,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    baseline_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=baseline_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    cost_model_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=cost_model_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=cost_model_decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert cost_model_result.generated_token_ids == baseline_ids
    assert all(len(trace.draft_token_ids) == 1 for trace in cost_model_result.round_traces)
    assert any(
        decision is False
        for trace in cost_model_result.round_traces
        for decision in trace.draft_token_cost_model_continue_decisions
    )
    assert cost_model_result.metrics.draft_model_calls < baseline_result.metrics.draft_model_calls


def test_round_level_cost_model_controller_can_stop_when_future_acceptance_prior_is_bad(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(4):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=8.0,
            accepted=False,
            layer_variant_label=draft.model_name,
            previous_round_state_label="start",
            step_index=2,
        )
    calibration_path = tmp_path / "acceptance.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert all(len(trace.draft_token_ids) == 1 for trace in result.round_traces)
    assert any(
        decision is False
        for trace in result.round_traces
        for decision in trace.draft_token_cost_model_continue_decisions
    )
    assert any(
        context_key == "layer_variant=draft-identical-batched-count|previous_round_state=start"
        for trace in result.round_traces
        for context_key in trace.draft_token_cost_model_acceptance_context_keys
        if context_key is not None
    )


def test_round_level_cost_model_controller_can_discount_future_prior_with_observed_quality_signal(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(8):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="start",
            step_index=2,
        )
    for _ in range(2):
        builder.add_example(
            gap=0.0,
            accepted=False,
            layer_variant_label=draft.model_name,
            previous_round_state_label="start",
            step_index=1,
        )
    calibration_path = tmp_path / "acceptance_quality.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    common_kwargs = dict(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=0.1,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        max_new_tokens=6,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    without_quality_signal = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **common_kwargs,
            proposal_cost_model_observed_quality_weight=0.0,
        ),
        sampling_config=sampling_config,
        seed=7,
    )._select_round_level_cost_model_plan(
        observed_proposal_logit_gaps=[0.0],
        proposal_length_cap=2,
        remaining_generation_budget=4,
        previous_round_state_label="start",
    )
    with_quality_signal = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **common_kwargs,
            proposal_cost_model_observed_quality_weight=4.0,
        ),
        sampling_config=sampling_config,
        seed=7,
    )._select_round_level_cost_model_plan(
        observed_proposal_logit_gaps=[0.0],
        proposal_length_cap=2,
        remaining_generation_budget=4,
        previous_round_state_label="start",
    )

    assert without_quality_signal.selected_total_length == 2
    assert with_quality_signal.selected_total_length == 1
    assert with_quality_signal.quality_adjustment < 0.0


def test_round_level_quality_adjustment_uses_logit_space_shift() -> None:
    draft, target = _build_identical_batched_count_models()
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=2,
            max_new_tokens=4,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    shifted_probability = decoder._shift_probability_by_logit(
        probability=0.6,
        logit_shift=decoder._probability_to_logit(0.3)
        - decoder._probability_to_logit(0.6),
    )

    assert shifted_probability == pytest.approx(0.3, abs=1e-6)


def test_round_level_expected_emitted_tokens_uses_cumulative_acceptance_probabilities(
) -> None:
    draft, target = _build_identical_batched_count_models()
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=2,
            max_new_tokens=4,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    expected_emitted_tokens = decoder._expected_round_emitted_tokens(
        cumulative_accept_probabilities=[0.8, 0.4],
        total_length=2,
        remaining_generation_budget=4,
    )

    assert expected_emitted_tokens == pytest.approx(2.2)


def test_round_level_future_accept_probability_clamps_to_previous_cumulative_probability(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(5):
        builder.add_next_step_example(
            observed_gap=8.0,
            next_step_accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
        )
    calibration_path = tmp_path / "acceptance_monotonic.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=1.0,
            proposal_cost_model_future_token_value_ms=10.0,
            proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
            proposal_cost_model_acceptance_calibration_path=str(calibration_path),
            max_new_tokens=4,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    future_accept_probability, _ = (
        decoder._estimate_round_level_future_accept_probability_from_observed_gap(
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
            observed_gap=8.0,
            future_step_index=2,
            previous_cumulative_accept_probability=0.4,
        )
    )

    assert future_accept_probability == pytest.approx(0.4)


def test_round_level_cost_model_controller_uses_observed_gap_for_first_future_step(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(5):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            step_index=1,
        )
    for _ in range(5):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            step_index=2,
        )
    for _ in range(5):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            step_index=3,
        )
    for _ in range(5):
        builder.add_next_step_example(
            observed_gap=8.0,
            next_step_accepted=False,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
        )
    calibration_path = tmp_path / "acceptance_marginal.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    common_kwargs = dict(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=25.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 6.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        max_new_tokens=6,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    best_total_plan = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **common_kwargs,
            proposal_cost_model_round_selection_mode="best_total_score",
        ),
        sampling_config=sampling_config,
        seed=7,
    )._select_round_level_cost_model_plan(
        observed_proposal_logit_gaps=[8.0],
        proposal_length_cap=2,
        remaining_generation_budget=6,
        previous_round_state_label="after_full_accept",
    )
    greedy_marginal_plan = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **common_kwargs,
            proposal_cost_model_round_selection_mode="greedy_marginal",
        ),
        sampling_config=sampling_config,
        seed=7,
    )._select_round_level_cost_model_plan(
        observed_proposal_logit_gaps=[8.0],
        proposal_length_cap=2,
        remaining_generation_budget=6,
        previous_round_state_label="after_full_accept",
    )

    assert best_total_plan.selected_total_length == 1
    assert best_total_plan.best_score_ms == best_total_plan.stop_score_ms
    assert greedy_marginal_plan.selected_total_length == 1
    assert greedy_marginal_plan.round_selection_mode == "greedy_marginal"
    assert greedy_marginal_plan.best_score_ms == greedy_marginal_plan.stop_score_ms
    assert greedy_marginal_plan.marginal_future_accept_probability < 0.5


def test_expected_round_emitted_tokens_uses_cumulative_acceptance_probabilities() -> None:
    draft, target = _build_identical_batched_count_models()
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=2,
            max_new_tokens=4,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    expected_emitted_tokens = decoder._expected_round_emitted_tokens(
        cumulative_accept_probabilities=[0.8, 0.4],
        total_length=2,
        remaining_generation_budget=4,
    )

    # Reject at step 1 with probability 0.2, reject at step 2 with probability
    # 0.8 - 0.4 = 0.4, and fully accept both proposal tokens with probability 0.4.
    assert expected_emitted_tokens == pytest.approx(2.2)


def test_round_level_future_accept_probability_from_observed_gap_is_clamped(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(5):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            step_index=2,
        )
        builder.add_next_step_example(
            observed_gap=8.0,
            next_step_accepted=True,
            layer_variant_label=draft.model_name,
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
        )
    calibration_path = tmp_path / "acceptance_cumulative_clamp.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=3,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=1.0,
            proposal_cost_model_future_token_value_ms=25.0,
            proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0, 0.0],
            proposal_cost_model_acceptance_calibration_path=str(calibration_path),
            max_new_tokens=6,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    future_accept_probability, _ = (
        decoder._estimate_round_level_future_accept_probability_from_observed_gap(
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
            observed_gap=8.0,
            future_step_index=2,
            previous_cumulative_accept_probability=0.25,
        )
    )

    assert future_accept_probability == pytest.approx(0.25)


def test_round_level_cost_model_after_full_accept_guardrail_preserves_correctness_and_marks_traces(
    tmp_path,
) -> None:
    draft, target = _build_soft_identical_batched_count_models()
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for previous_round_state_label in ("start", "after_full_accept"):
        for step_index in (1, 2):
            for _ in range(4):
                builder.add_example(
                    gap=2.0,
                    accepted=True,
                    layer_variant_label=draft.model_name,
                    previous_round_state_label=previous_round_state_label,
                    step_index=step_index,
                )
    calibration_path = tmp_path / "acceptance_guardrail.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    common_kwargs = dict(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=0.1,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        max_new_tokens=6,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    baseline_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **common_kwargs,
            proposal_cost_model_round_selection_mode="greedy_marginal",
        ),
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    guarded_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **common_kwargs,
            proposal_cost_model_round_selection_mode="greedy_marginal",
            proposal_cost_model_after_full_accept_logit_gap_threshold=3.0,
        ),
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=DecodeConfig(**common_kwargs),
        sampling_config=sampling_config,
        seed=7,
    )

    assert guarded_result.generated_token_ids == baseline_ids
    assert guarded_result.metrics.draft_model_calls < baseline_result.metrics.draft_model_calls
    assert any(
        reason == "after_full_accept_logit_gap_guardrail"
        for trace in guarded_result.round_traces
        for reason in trace.draft_token_cost_model_guardrail_reasons
        if reason is not None
    )
    assert any(
        mode == "greedy_marginal"
        for trace in guarded_result.round_traces
        for mode in trace.draft_token_cost_model_round_selection_modes
        if mode is not None
    )
    assert any(
        trace.proposal_round_state == "after_full_accept"
        and "after_full_accept_logit_gap_guardrail"
        in trace.draft_token_cost_model_guardrail_reasons
        for trace in guarded_result.round_traces
    )


def test_round_trace_records_round_state_transitions_for_next_round() -> None:
    draft, target = _build_batched_count_models()
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])

    assert result.round_traces[0].proposal_round_state == "start"
    assert result.round_traces[0].next_round_proposal_state == "after_low_accept"
    assert result.round_traces[1].proposal_round_state == "after_low_accept"


def test_round_single_step_logit_gap_gating_preserves_correctness_and_marks_traces() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        round_single_step_logit_gap_threshold=1.0,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert result.metrics.single_step_rounds >= 1
    assert result.metrics.single_step_rounds_from_logit_gap >= 1
    assert result.round_traces[0].round_mode == "single_step"
    assert result.round_traces[0].gating_reason == "round_start_logit_gap"
    assert all(
        trace.extra_token_id is None
        for trace in result.round_traces
        if trace.round_mode == "single_step"
    )


def test_round_single_step_after_correction_uses_next_conservative_round() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        round_single_step_after_correction=True,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert result.metrics.single_step_rounds == 1
    assert result.metrics.single_step_rounds_after_correction == 1
    assert result.round_traces[1].round_mode == "single_step"
    assert result.round_traces[1].gating_reason == "after_correction"
    assert result.round_traces[1].extra_token_id is None


def test_zero_accept_cooldown_gating_preserves_correctness_and_reduces_draft_work() -> None:
    draft, target = _build_zero_accept_models()
    baseline_decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    cooldown_decode_config = DecodeConfig(
        gamma=2,
        round_single_step_after_zero_accept_rounds=1,
        round_single_step_cooldown_rounds=1,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    baseline_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=baseline_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    cooldown_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=cooldown_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=cooldown_decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert cooldown_result.generated_token_ids == baseline_ids
    assert cooldown_result.metrics.single_step_rounds_from_zero_accept_cooldown >= 1
    assert cooldown_result.metrics.draft_model_calls < baseline_result.metrics.draft_model_calls
    assert any(
        trace.gating_reason == "zero_accept_cooldown"
        for trace in cooldown_result.round_traces
    )


def test_low_accept_cooldown_gating_preserves_correctness_and_reduces_draft_work() -> None:
    draft, target = _build_low_accept_models()
    baseline_decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    cooldown_decode_config = DecodeConfig(
        gamma=2,
        round_single_step_after_low_accept_rounds=1,
        round_single_step_low_accept_max_accepted_tokens=1,
        round_single_step_cooldown_rounds=1,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    baseline_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=baseline_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    cooldown_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=cooldown_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=cooldown_decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert cooldown_result.generated_token_ids == baseline_ids
    assert cooldown_result.metrics.single_step_rounds_from_low_accept_cooldown >= 1
    assert cooldown_result.metrics.draft_model_calls <= baseline_result.metrics.draft_model_calls
    assert any(
        trace.gating_reason == "low_accept_cooldown"
        for trace in cooldown_result.round_traces
    )


def test_proposal_logit_gap_threshold_requires_greedy_sampling() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        proposal_logit_gap_threshold=0.2,
        max_new_tokens=4,
    )
    sampling_config = SamplingConfig(strategy="multinomial")

    with pytest.raises(ValueError, match="greedy sampling"):
        SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=7,
        )


def test_proposal_cost_model_controller_requires_greedy_sampling() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_draft_append_ms=27.4,
        proposal_cost_model_future_token_value_ms=50.9,
        max_new_tokens=4,
    )
    sampling_config = SamplingConfig(strategy="multinomial")

    with pytest.raises(ValueError, match="proposal_cost_model_controller"):
        SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=7,
        )


def test_round_single_step_logit_gap_threshold_requires_greedy_sampling() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        round_single_step_logit_gap_threshold=0.2,
        max_new_tokens=4,
    )
    sampling_config = SamplingConfig(strategy="multinomial")

    with pytest.raises(ValueError, match="round_single_step_logit_gap_threshold"):
        SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=7,
        )


def test_zero_accept_cooldown_requires_greedy_sampling() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        round_single_step_after_zero_accept_rounds=1,
        max_new_tokens=4,
    )
    sampling_config = SamplingConfig(strategy="multinomial")

    with pytest.raises(ValueError, match="round_single_step_after_zero_accept_rounds"):
        SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=7,
        )


def test_low_accept_cooldown_requires_greedy_sampling() -> None:
    draft, target = _build_models()
    decode_config = DecodeConfig(
        gamma=2,
        round_single_step_after_low_accept_rounds=1,
        max_new_tokens=4,
    )
    sampling_config = SamplingConfig(strategy="multinomial")

    with pytest.raises(ValueError, match="round_single_step_after_low_accept_rounds"):
        SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=7,
        )


def test_round_single_step_logit_gap_threshold_is_blocked_on_hf_cached_batched_path(
    monkeypatch,
) -> None:
    import specdec.decoder as decoder_module

    draft, target = _build_batched_count_models()
    decode_config = DecodeConfig(
        gamma=2,
        round_single_step_logit_gap_threshold=1.0,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    monkeypatch.setattr(decoder_module, "HFModelAdapter", BatchedCountBigramAdapter)

    with pytest.raises(ValueError, match="HF cached-batched path"):
        decoder_module.SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=7,
        )


def test_refresh_live_target_extra_logits_replaces_last_row_when_references_agree(
    monkeypatch,
) -> None:
    import specdec.decoder as decoder_module

    monkeypatch.setattr(decoder_module, "HFModelAdapter", FakeRefreshHFAdapter)
    monkeypatch.setattr(decoder_module, "HFModelSession", FakeRefreshHFSession)

    (
        draft,
        target,
        target_session,
        target_round_logits,
        deferred_target_token_id,
        proposed_ids,
        fresh_batched_extra_logits,
    ) = _build_refresh_live_target_extra_fixture(
        live_extra_logits=torch.tensor([0.0, 0.40, 0.30, 0.0], dtype=torch.float32),
        fresh_batched_extra_logits=torch.tensor([0.0, 0.20, 0.50, 0.0], dtype=torch.float32),
        fresh_full_extra_logits=torch.tensor([0.0, 0.10, 0.60, 0.0], dtype=torch.float32),
    )
    decoder = decoder_module.SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=2,
            max_new_tokens=4,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )
    metrics = MetricsTracker()

    refreshed = decoder._maybe_refresh_live_target_extra_logits(
        target_session=target_session,
        target_round_logits=target_round_logits,
        deferred_target_token_id=deferred_target_token_id,
        proposed_ids=proposed_ids,
        metrics=metrics,
    )

    assert torch.equal(refreshed[-1], fresh_batched_extra_logits)
    assert torch.equal(target_session.current_logits, fresh_batched_extra_logits)
    assert target_session._past_key_values == "fresh-batched-cache"
    assert metrics.target_model_calls == 3


def test_refresh_live_target_extra_logits_skips_when_fresh_references_disagree(
    monkeypatch,
) -> None:
    import specdec.decoder as decoder_module

    monkeypatch.setattr(decoder_module, "HFModelAdapter", FakeRefreshHFAdapter)
    monkeypatch.setattr(decoder_module, "HFModelSession", FakeRefreshHFSession)

    live_extra_logits = torch.tensor([0.0, 0.40, 0.30, 0.0], dtype=torch.float32)
    (
        draft,
        target,
        target_session,
        target_round_logits,
        deferred_target_token_id,
        proposed_ids,
        _fresh_batched_extra_logits,
    ) = _build_refresh_live_target_extra_fixture(
        live_extra_logits=live_extra_logits,
        fresh_batched_extra_logits=torch.tensor([0.0, 0.20, 0.50, 0.0], dtype=torch.float32),
        fresh_full_extra_logits=torch.tensor([0.70, 0.10, 0.20, 0.0], dtype=torch.float32),
    )
    decoder = decoder_module.SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            gamma=2,
            max_new_tokens=4,
            target_verify_mode="cached_batched",
        ),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )
    metrics = MetricsTracker()

    refreshed = decoder._maybe_refresh_live_target_extra_logits(
        target_session=target_session,
        target_round_logits=target_round_logits,
        deferred_target_token_id=deferred_target_token_id,
        proposed_ids=proposed_ids,
        metrics=metrics,
    )

    assert torch.equal(refreshed[-1], live_extra_logits)
    assert torch.equal(target_session.current_logits, live_extra_logits)
    assert target_session._past_key_values == "live-cache"
    assert metrics.target_model_calls == 3


def test_all_accepted_continue_uses_one_batched_draft_catchup_call() -> None:
    draft, target = _build_identical_batched_count_models()
    decode_config = DecodeConfig(
        gamma=1,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    assert result.generated_token_ids == [0, 1, 2, 3]
    # Round 1 continues after the extra token, so deterministic greedy catch-up
    # should use one batched append_tokens([last_proposed, extra]) call instead
    # of two single-token appends. Round 2 ends at the budget tail and skips
    # catch-up entirely.
    assert result.metrics.draft_model_calls == 2


def test_all_accepted_extra_budget_tail_skips_draft_catchup() -> None:
    draft, target = _build_identical_batched_count_models()
    decode_config = DecodeConfig(
        gamma=1,
        max_new_tokens=2,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    speculative = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    result = speculative.generate([])

    assert result.generated_token_ids == [0, 1]
    # The extra token fills the remaining generation budget, so the draft session
    # is never read again and the deferred catch-up work can be skipped entirely.
    assert result.metrics.draft_model_calls == 1


def test_adaptive_gamma_all_accepted_reduces_target_rounds() -> None:
    draft, target = _build_long_identical_batched_count_models()
    sampling_config = SamplingConfig(strategy="greedy")
    fixed_decode_config = DecodeConfig(
        gamma=1,
        max_new_tokens=8,
        target_verify_mode="cached_batched",
    )
    adaptive_decode_config = DecodeConfig(
        gamma=1,
        adaptive_gamma_min=1,
        adaptive_gamma_max=3,
        max_new_tokens=8,
        target_verify_mode="cached_batched",
    )

    fixed_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=fixed_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    adaptive_result = SpeculativeDecoder(
        draft,
        target,
        decode_config=adaptive_decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])

    assert adaptive_result.generated_token_ids == fixed_result.generated_token_ids
    assert adaptive_result.metrics.target_model_calls < fixed_result.metrics.target_model_calls


def test_learned_round_level_controller_can_continue_with_high_artifact_confidence(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    calibration_path = _write_minimal_round_acceptance_calibration(
        tmp_path,
        layer_label=draft.model_name,
    )
    learned_artifact_path = _write_constant_learned_round_controller_artifact(
        tmp_path,
        name="continue",
        bias=10.0,
    )
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_round_selection_mode="learned_binary",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        proposal_cost_model_learned_controller_path=str(learned_artifact_path),
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert any(len(trace.draft_token_ids) == 2 for trace in result.round_traces)
    assert any(
        decision is True
        for trace in result.round_traces
        for decision in trace.draft_token_cost_model_continue_decisions
    )
    assert all(
        probability is None or probability > 0.99
        for trace in result.round_traces
        for probability in trace.draft_token_cost_model_continue_probabilities
    )
    assert any(
        mode == "learned_binary"
        for trace in result.round_traces
        for mode in trace.draft_token_cost_model_round_selection_modes
        if mode is not None
    )


def test_learned_round_level_controller_can_stop_with_low_artifact_confidence(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    calibration_path = _write_minimal_round_acceptance_calibration(
        tmp_path,
        layer_label=draft.model_name,
    )
    learned_artifact_path = _write_constant_learned_round_controller_artifact(
        tmp_path,
        name="stop",
        bias=-10.0,
    )
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_round_selection_mode="learned_binary",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        proposal_cost_model_learned_controller_path=str(learned_artifact_path),
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert all(len(trace.draft_token_ids) == 1 for trace in result.round_traces)
    assert any(
        decision is False
        for trace in result.round_traces
        for decision in trace.draft_token_cost_model_continue_decisions
    )
    assert all(
        probability is None or probability < 0.01
        for trace in result.round_traces
        for probability in trace.draft_token_cost_model_continue_probabilities
    )


@pytest.mark.parametrize(
    "prediction_mode",
    ["candidate_utility_ms", "candidate_action_logit"],
)
def test_learned_total_length_round_start_target_only_gate_uses_target_only_rounds(
    tmp_path,
    prediction_mode,
) -> None:
    draft, target = _build_identical_batched_count_models()
    calibration_path = _write_minimal_round_acceptance_calibration(
        tmp_path,
        layer_label=draft.model_name,
    )
    learned_artifact_path = _write_total_length_learned_round_controller_artifact(
        tmp_path,
        name="round_start_target_only",
        candidate_total_length_weight=-1.0,
        prediction_mode=prediction_mode,
    )
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_round_selection_mode="learned_total_length",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        proposal_cost_model_learned_controller_path=str(learned_artifact_path),
        proposal_cost_model_round_start_target_only_gate=True,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert result.metrics.target_only_rounds >= 1
    assert result.metrics.target_only_tokens >= 1
    assert any(
        trace.gating_reason == "learned_round_start_target_only"
        for trace in result.round_traces
    )
    assert any(trace.round_mode == "target_only" for trace in result.round_traces)
    assert all(
        len(trace.draft_token_ids) == 0
        for trace in result.round_traces
        if trace.gating_reason == "learned_round_start_target_only"
    )
    assert all(
        trace.target_only_token_id is not None
        for trace in result.round_traces
        if trace.round_mode == "target_only"
    )


@pytest.mark.parametrize(
    (
        "artifact_name",
        "candidate_total_length_weight",
        "expected_selected_total_length",
        "prediction_mode",
    ),
    [
        ("stop", -1.0, 1, "candidate_utility_ms"),
        ("continue", 1.0, 2, "candidate_utility_ms"),
        ("stop_selector", -1.0, 1, "candidate_action_logit"),
        ("continue_selector", 1.0, 2, "candidate_action_logit"),
    ],
)
def test_learned_total_length_round_level_controller_selects_expected_total_length(
    tmp_path,
    artifact_name,
    candidate_total_length_weight,
    expected_selected_total_length,
    prediction_mode,
) -> None:
    draft, target = _build_identical_batched_count_models()
    calibration_path = _write_minimal_round_acceptance_calibration(
        tmp_path,
        layer_label=draft.model_name,
    )
    learned_artifact_path = _write_total_length_learned_round_controller_artifact(
        tmp_path,
        name=artifact_name,
        candidate_total_length_weight=candidate_total_length_weight,
        prediction_mode=prediction_mode,
    )
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_round_selection_mode="learned_total_length",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        proposal_cost_model_learned_controller_path=str(learned_artifact_path),
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert result.generated_token_ids == baseline_ids
    assert any(
        mode == "learned_total_length"
        for trace in result.round_traces
        for mode in trace.draft_token_cost_model_round_selection_modes
        if mode is not None
    )
    assert all(
        probability is None
        for trace in result.round_traces
        for probability in trace.draft_token_cost_model_continue_probabilities
    )
    assert any(
        selected_total_length == expected_selected_total_length
        for trace in result.round_traces
        for selected_total_length in trace.draft_token_cost_model_selected_total_lengths
        if selected_total_length is not None
    )
    if expected_selected_total_length == 1:
        assert all(len(trace.draft_token_ids) == 1 for trace in result.round_traces)
    else:
        assert any(len(trace.draft_token_ids) == 2 for trace in result.round_traces)


def test_learned_total_length_round_start_target_only_gate_switches_round_mode(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    calibration_path = _write_minimal_round_acceptance_calibration(
        tmp_path,
        layer_label=draft.model_name,
    )
    learned_artifact_path = _write_total_length_learned_round_controller_artifact(
        tmp_path,
        name="round_start_stop",
        candidate_total_length_weight=-1.0,
    )
    sampling_config = SamplingConfig(strategy="greedy")
    base_kwargs = dict(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_round_selection_mode="learned_total_length",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        proposal_cost_model_learned_controller_path=str(learned_artifact_path),
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )

    without_gate = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(**base_kwargs),
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    with_gate = SpeculativeDecoder(
        draft,
        target,
        decode_config=DecodeConfig(
            **base_kwargs,
            proposal_cost_model_round_start_target_only_gate=True,
        ),
        sampling_config=sampling_config,
        seed=7,
    ).generate([])
    baseline_ids = generate_autoregressive(
        target,
        [],
        decode_config=DecodeConfig(
            **base_kwargs,
            proposal_cost_model_round_start_target_only_gate=True,
        ),
        sampling_config=sampling_config,
        seed=7,
    )

    assert without_gate.generated_token_ids == baseline_ids
    assert with_gate.generated_token_ids == baseline_ids
    assert any(trace.round_mode == "speculative" for trace in without_gate.round_traces)
    assert any(trace.extra_token_id is not None for trace in without_gate.round_traces)
    assert any(
        trace.gating_reason == "learned_round_start_target_only"
        for trace in with_gate.round_traces
    )
    assert any(trace.round_mode == "target_only" for trace in with_gate.round_traces)
    assert all(
        len(trace.draft_token_ids) == 0
        for trace in with_gate.round_traces
        if trace.gating_reason == "learned_round_start_target_only"
    )


def test_learned_total_length_action_selector_ignores_ms_margin_guardrail(
    tmp_path,
) -> None:
    draft, target = _build_identical_batched_count_models()
    calibration_path = _write_minimal_round_acceptance_calibration(
        tmp_path,
        layer_label=draft.model_name,
    )
    learned_artifact_path = _write_total_length_learned_round_controller_artifact(
        tmp_path,
        name="continue_selector_margin",
        candidate_total_length_weight=1.0,
        prediction_mode="candidate_action_logit",
    )
    decode_config = DecodeConfig(
        gamma=2,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_round_selection_mode="learned_total_length",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path=str(calibration_path),
        proposal_cost_model_learned_controller_path=str(learned_artifact_path),
        proposal_cost_model_margin_ms=1000.0,
        max_new_tokens=4,
        target_verify_mode="cached_batched",
    )
    sampling_config = SamplingConfig(strategy="greedy")

    result = SpeculativeDecoder(
        draft,
        target,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    ).generate([])

    assert any(len(trace.draft_token_ids) == 2 for trace in result.round_traces)
    assert any(
        selected_total_length == 2
        for trace in result.round_traces
        for selected_total_length in trace.draft_token_cost_model_selected_total_lengths
        if selected_total_length is not None
    )


def _build_models() -> tuple[BigramModelAdapter, BigramModelAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.70, 0.20, 0.10, 0.00],
        transition_probabilities={
            "A": [0.10, 0.80, 0.10, 0.00],
            "B": [0.10, 0.10, 0.70, 0.10],
            "C": [0.00, 0.00, 0.00, 1.00],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="target",
    )
    draft = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.60, 0.25, 0.15, 0.00],
        transition_probabilities={
            "A": [0.10, 0.20, 0.70, 0.00],
            "B": [0.20, 0.20, 0.50, 0.10],
            "C": [0.00, 0.00, 0.10, 0.90],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="draft",
    )
    return draft, target


def _build_identical_models() -> tuple[BigramModelAdapter, BigramModelAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="target-identical",
    )
    draft = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="draft-identical",
    )
    return draft, target


def _build_immediate_eos_models() -> tuple[BigramModelAdapter, BigramModelAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.0, 0.0, 0.0, 1.0],
        transition_probabilities={
            "A": [0.0, 0.0, 0.0, 1.0],
            "B": [0.0, 0.0, 0.0, 1.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="target-immediate-eos",
    )
    draft = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.0, 0.0, 0.0, 1.0],
        transition_probabilities={
            "A": [0.0, 0.0, 0.0, 1.0],
            "B": [0.0, 0.0, 0.0, 1.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="draft-immediate-eos",
    )
    return draft, target


def _build_zero_accept_models() -> tuple[BigramModelAdapter, BigramModelAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="target-zero-accept",
    )
    draft = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.0, 1.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 0.0, 1.0, 0.0],
            "B": [1.0, 0.0, 0.0, 0.0],
            "C": [0.0, 1.0, 0.0, 0.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="draft-zero-accept",
    )
    return draft, target


def _build_low_accept_models() -> tuple[BigramModelAdapter, BigramModelAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="target-low-accept",
    )
    draft = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 0.0, 1.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [1.0, 0.0, 0.0, 0.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="draft-low-accept",
    )
    return draft, target


@dataclass
class BatchedCountBigramSession(BigramModelSession):
    def fork(self) -> "BatchedCountBigramSession":
        return BatchedCountBigramSession(
            adapter=self.adapter,
            _prefix_token_ids=list(self._prefix_token_ids),
            _current_logits=self._current_logits.clone(),
        )

    def append_tokens_call_count(self, token_ids) -> int:
        return int(bool(list(token_ids)))


@dataclass
class BatchedCountBigramAdapter(BigramModelAdapter):
    def start_session(self, prefix_token_ids):
        prefix = [int(token_id) for token_id in prefix_token_ids]
        return BatchedCountBigramSession(
            adapter=self,
            _prefix_token_ids=prefix,
            _current_logits=self._compute_next_token_logits(prefix),
        )


def _build_batched_count_models() -> tuple[BatchedCountBigramAdapter, BatchedCountBigramAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.70, 0.20, 0.10, 0.00],
        transition_probabilities={
            "A": [0.10, 0.80, 0.10, 0.00],
            "B": [0.10, 0.10, 0.70, 0.10],
            "C": [0.00, 0.00, 0.00, 1.00],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="target-batched-count",
    )
    draft = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.60, 0.25, 0.15, 0.00],
        transition_probabilities={
            "A": [0.10, 0.20, 0.70, 0.00],
            "B": [0.20, 0.20, 0.50, 0.10],
            "C": [0.00, 0.00, 0.10, 0.90],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="draft-batched-count",
    )
    return draft, target


def _build_identical_batched_count_models() -> tuple[
    BatchedCountBigramAdapter,
    BatchedCountBigramAdapter,
]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="target-identical-batched-count",
    )
    draft = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="draft-identical-batched-count",
    )
    return draft, target


def _build_identical_batched_count_models() -> tuple[
    BatchedCountBigramAdapter,
    BatchedCountBigramAdapter,
]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="target-identical-batched-count",
    )
    draft = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[1.0, 0.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0, 0.0],
            "B": [0.0, 0.0, 1.0, 0.0],
            "C": [0.0, 0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="draft-identical-batched-count",
    )
    return draft, target


def _build_soft_identical_batched_count_models() -> tuple[
    BatchedCountBigramAdapter,
    BatchedCountBigramAdapter,
]:
    vocabulary = ["A", "B", "C", "D", "<eos>"]
    start_probabilities = [0.90, 0.05, 0.03, 0.01, 0.01]
    transition_probabilities = {
        "A": [0.05, 0.90, 0.03, 0.01, 0.01],
        "B": [0.01, 0.05, 0.90, 0.03, 0.01],
        "C": [0.01, 0.01, 0.05, 0.90, 0.03],
        "D": [0.01, 0.01, 0.01, 0.05, 0.92],
        "<eos>": [0.00, 0.00, 0.00, 0.00, 1.00],
    }
    target = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=start_probabilities,
        transition_probabilities=transition_probabilities,
        eos_token="<eos>",
        name="target-soft-identical-batched-count",
    )
    draft = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=start_probabilities,
        transition_probabilities=transition_probabilities,
        eos_token="<eos>",
        name="draft-soft-identical-batched-count",
    )
    return draft, target


@dataclass
class FakeRefreshHFSession:
    adapter: "FakeRefreshHFAdapter"
    _prefix_token_ids: list[int]
    _current_logits: torch.Tensor
    _past_key_values: str
    _next_cache_position: int
    _append_plans: dict[
        tuple[int, ...],
        tuple[list[torch.Tensor], torch.Tensor, str],
    ] | None = None

    @property
    def prefix_token_ids(self):
        return self._prefix_token_ids

    @property
    def current_logits(self) -> torch.Tensor:
        return self._current_logits

    @property
    def supports_rewind(self) -> bool:
        return True

    def clone(self) -> "FakeRefreshHFSession":
        return FakeRefreshHFSession(
            adapter=self.adapter,
            _prefix_token_ids=list(self._prefix_token_ids),
            _current_logits=self._current_logits.clone(),
            _past_key_values=self._past_key_values,
            _next_cache_position=self._next_cache_position,
            _append_plans=self._append_plans,
        )

    def fork(self) -> "FakeRefreshHFSession":
        return self.clone()

    def append_token(self, token_id: int) -> torch.Tensor:
        raise NotImplementedError

    def append_tokens(self, token_ids):
        normalized = tuple(int(token_id) for token_id in token_ids)
        if self._append_plans is None or normalized not in self._append_plans:
            raise AssertionError(f"Unexpected append_tokens call: {normalized}")
        rows, next_logits, next_past_key_values = self._append_plans[normalized]
        self._prefix_token_ids.extend(normalized)
        self._current_logits = next_logits.clone()
        self._past_key_values = next_past_key_values
        self._next_cache_position = len(self._prefix_token_ids)
        return [row.clone() for row in rows]

    def append_tokens_call_count(self, token_ids) -> int:
        return int(bool(list(token_ids)))

    def rewind(self, *, prefix_length: int, current_logits: torch.Tensor) -> None:
        self._prefix_token_ids = self._prefix_token_ids[:prefix_length]
        self._current_logits = current_logits.clone()
        self._next_cache_position = prefix_length


@dataclass
class FakeRefreshHFAdapter:
    sessions_by_prefix: dict[tuple[int, ...], FakeRefreshHFSession]
    name: str = "fake-refresh-hf"
    tokenizer_signature: str = "fake-refresh-signature"
    eos_token_id: int | None = None

    @property
    def model_name(self) -> str:
        return self.name

    def encode(self, text: str) -> list[int]:
        return []

    def decode(self, token_ids) -> str:
        return ""

    def start_session(self, prefix_token_ids):
        normalized = tuple(int(token_id) for token_id in prefix_token_ids)
        return self.sessions_by_prefix[normalized].clone()


def _build_refresh_live_target_extra_fixture(
    *,
    live_extra_logits: torch.Tensor,
    fresh_batched_extra_logits: torch.Tensor,
    fresh_full_extra_logits: torch.Tensor,
) -> tuple[
    FakeRefreshHFAdapter,
    FakeRefreshHFAdapter,
    FakeRefreshHFSession,
    list[torch.Tensor],
    int,
    list[int],
    torch.Tensor,
]:
    prefix_before_round = [10, 11]
    deferred_target_token_id = 30
    proposed_ids = [40, 50]
    current_prefix = [
        *prefix_before_round,
        deferred_target_token_id,
        *proposed_ids,
    ]
    fresh_batched_rows = [
        torch.tensor([0.9, 0.1, 0.0, 0.0], dtype=torch.float32),
        torch.tensor([0.1, 0.9, 0.0, 0.0], dtype=torch.float32),
        fresh_batched_extra_logits.clone(),
    ]
    target = FakeRefreshHFAdapter(
        sessions_by_prefix={
            tuple(prefix_before_round): FakeRefreshHFSession(
                adapter=None,  # type: ignore[arg-type]
                _prefix_token_ids=list(prefix_before_round),
                _current_logits=torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32),
                _past_key_values="fresh-before-cache",
                _next_cache_position=len(prefix_before_round),
                _append_plans={
                    tuple([deferred_target_token_id, *proposed_ids]): (
                        fresh_batched_rows,
                        fresh_batched_extra_logits.clone(),
                        "fresh-batched-cache",
                    )
                },
            ),
            tuple(current_prefix): FakeRefreshHFSession(
                adapter=None,  # type: ignore[arg-type]
                _prefix_token_ids=list(current_prefix),
                _current_logits=fresh_full_extra_logits.clone(),
                _past_key_values="fresh-full-cache",
                _next_cache_position=len(current_prefix),
            ),
        }
    )
    for session in target.sessions_by_prefix.values():
        session.adapter = target

    draft = FakeRefreshHFAdapter(sessions_by_prefix={})
    live_session = FakeRefreshHFSession(
        adapter=target,
        _prefix_token_ids=list(current_prefix),
        _current_logits=live_extra_logits.clone(),
        _past_key_values="live-cache",
        _next_cache_position=len(current_prefix),
    )
    target_round_logits = [
        torch.tensor([0.9, 0.1, 0.0, 0.0], dtype=torch.float32),
        torch.tensor([0.1, 0.9, 0.0, 0.0], dtype=torch.float32),
        live_extra_logits.clone(),
    ]
    return (
        draft,
        target,
        live_session,
        target_round_logits,
        deferred_target_token_id,
        proposed_ids,
        fresh_batched_extra_logits.clone(),
    )


@dataclass
class NonRewindableBatchedCountBigramSession(BatchedCountBigramSession):
    @property
    def supports_rewind(self) -> bool:
        return False

    def fork(self) -> "NonRewindableBatchedCountBigramSession":
        return NonRewindableBatchedCountBigramSession(
            adapter=self.adapter,
            _prefix_token_ids=list(self._prefix_token_ids),
            _current_logits=self._current_logits.clone(),
        )


@dataclass
class NonRewindableBatchedCountBigramAdapter(BatchedCountBigramAdapter):
    def start_session(self, prefix_token_ids):
        prefix = [int(token_id) for token_id in prefix_token_ids]
        return NonRewindableBatchedCountBigramSession(
            adapter=self,
            _prefix_token_ids=prefix,
            _current_logits=self._compute_next_token_logits(prefix),
        )


def _build_non_rewindable_batched_count_models() -> tuple[
    NonRewindableBatchedCountBigramAdapter,
    BatchedCountBigramAdapter,
]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.70, 0.20, 0.10, 0.00],
        transition_probabilities={
            "A": [0.10, 0.80, 0.10, 0.00],
            "B": [0.10, 0.10, 0.70, 0.10],
            "C": [0.00, 0.00, 0.00, 1.00],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="target-batched-count",
    )
    draft = NonRewindableBatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.60, 0.25, 0.15, 0.00],
        transition_probabilities={
            "A": [0.10, 0.20, 0.70, 0.00],
            "B": [0.20, 0.20, 0.50, 0.10],
            "C": [0.00, 0.00, 0.10, 0.90],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="draft-non-rewindable-batched-count",
    )
    return draft, target


def _build_non_rewindable_target_batched_count_models() -> tuple[
    BatchedCountBigramAdapter,
    NonRewindableBatchedCountBigramAdapter,
]:
    vocabulary = ["A", "B", "C", "<eos>"]
    draft = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.60, 0.25, 0.15, 0.00],
        transition_probabilities={
            "A": [0.10, 0.20, 0.70, 0.00],
            "B": [0.20, 0.20, 0.50, 0.10],
            "C": [0.00, 0.00, 0.10, 0.90],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="draft-batched-count",
    )
    target = NonRewindableBatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.70, 0.20, 0.10, 0.00],
        transition_probabilities={
            "A": [0.10, 0.80, 0.10, 0.00],
            "B": [0.10, 0.10, 0.70, 0.10],
            "C": [0.00, 0.00, 0.00, 1.00],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="target-non-rewindable-batched-count",
    )
    return draft, target


def _build_long_identical_batched_count_models() -> tuple[
    BatchedCountBigramAdapter,
    BatchedCountBigramAdapter,
]:
    vocabulary = ["A", "B", "C", "D", "E", "F", "G", "H", "<eos>"]
    transition_probabilities = {
        "A": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "B": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "C": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "D": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "E": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "F": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "G": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "H": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "<eos>": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    }
    start_probabilities = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    target = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=start_probabilities,
        transition_probabilities=transition_probabilities,
        eos_token="<eos>",
        name="target-long-identical-batched-count",
    )
    draft = BatchedCountBigramAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=start_probabilities,
        transition_probabilities=transition_probabilities,
        eos_token="<eos>",
        name="draft-long-identical-batched-count",
    )
    return draft, target


def _write_minimal_round_acceptance_calibration(tmp_path, *, layer_label: str):
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(4):
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=layer_label,
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=8.0,
            accepted=True,
            layer_variant_label=layer_label,
            previous_round_state_label="start",
            step_index=2,
        )
    calibration_path = tmp_path / f"acceptance_{layer_label}.json"
    calibration_path.write_text(
        json.dumps(builder.build_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return calibration_path


def _write_constant_learned_round_controller_artifact(tmp_path, *, name: str, bias: float):
    artifact = LearnedRoundControllerArtifact(
        artifact_type=LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
        model_type="linear",
        feature_names=list(LEARNED_ROUND_CONTROLLER_FEATURE_NAMES),
        feature_means=[0.0 for _ in LEARNED_ROUND_CONTROLLER_FEATURE_NAMES],
        feature_stds=[1.0 for _ in LEARNED_ROUND_CONTROLLER_FEATURE_NAMES],
        prediction_mode="binary_continue_probability",
        threshold=0.5,
        target_mean=None,
        target_std=None,
        training_summary={
            "positive_utility_delta_ms_mean": 1.0,
            "negative_utility_delta_ms_mean": -1.0,
            "threshold": 0.5,
        },
        weights={
            "weight": [0.0 for _ in LEARNED_ROUND_CONTROLLER_FEATURE_NAMES],
            "bias": bias,
        },
    )
    artifact_path = tmp_path / f"learned_round_controller_{name}.json"
    artifact.save(artifact_path)
    return artifact_path


def _write_total_length_learned_round_controller_artifact(
    tmp_path,
    *,
    name: str,
    candidate_total_length_weight: float,
    bias: float = 0.0,
    prediction_mode: str = "candidate_utility_ms",
):
    weights = [0.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES]
    candidate_total_length_index = LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES.index(
        "candidate_total_length"
    )
    weights[candidate_total_length_index] = candidate_total_length_weight
    objective_type = (
        "total_length_action_selector"
        if prediction_mode == "candidate_action_logit"
        else "total_length_utility"
    )
    artifact = LearnedRoundControllerArtifact(
        artifact_type=LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
        model_type="linear",
        feature_names=list(LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES),
        feature_means=[0.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
        feature_stds=[1.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
        prediction_mode=prediction_mode,  # type: ignore[arg-type]
        threshold=None,
        target_mean=0.0,
        target_std=1.0,
        training_summary={
            "objective_type": objective_type,
        },
        weights={
            "weight": weights,
            "bias": bias,
        },
    )
    artifact_path = tmp_path / f"learned_round_controller_total_length_{name}.json"
    artifact.save(artifact_path)
    return artifact_path
