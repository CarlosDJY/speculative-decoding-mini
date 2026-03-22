from specdec.acceptance import (
    GapAcceptanceCalibrationBuilder,
    GapAcceptanceCalibrationModel,
    build_acceptance_context_lookup_order,
    resolve_next_round_proposal_state_label,
)
from specdec.schemas import DecodingMetrics, GenerationResult, RoundTrace


def test_acceptance_context_lookup_order_prefers_exact_then_variant_then_state() -> None:
    assert build_acceptance_context_lookup_order(
        layer_variant_label="layers_8",
        previous_round_state_label="after_low_accept",
    ) == [
        "layer_variant=layers_8|previous_round_state=after_low_accept",
        "layer_variant=layers_8",
        "previous_round_state=after_low_accept",
        "default",
    ]


def test_gap_acceptance_calibration_model_falls_back_across_variant_and_state_contexts() -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(4):
        builder.add_example(
            gap=6.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=0.2,
            accepted=False,
            layer_variant_label="layers_8",
            previous_round_state_label="after_low_accept",
            step_index=1,
        )

    model = builder.build_model()

    variant_fallback_probability = model.estimate_accept_probability(
        gap=6.0,
        layer_variant_label="base",
        previous_round_state_label="after_low_accept",
        step_index=1,
    )
    round_state_fallback_probability = model.estimate_accept_probability(
        gap=0.2,
        layer_variant_label="layers_16",
        previous_round_state_label="after_low_accept",
        step_index=1,
    )

    assert variant_fallback_probability > 0.75
    assert round_state_fallback_probability < 0.25
    assert (
        model.prior_accept_probability(
            layer_variant_label="base",
            previous_round_state_label="after_low_accept",
            step_index=1,
        )
        > 0.75
    )


def test_gap_acceptance_calibration_model_accepts_wrapper_payload() -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    builder.add_example(
        gap=4.0,
        accepted=True,
        layer_variant_label="base",
        previous_round_state_label="start",
        step_index=1,
    )

    wrapped = {
        "config": {"runtime": "transformers"},
        "calibration": builder.build_payload(),
    }
    model = GapAcceptanceCalibrationModel.from_payload(wrapped)

    assert (
        model.estimate_accept_probability(
            gap=4.0,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=1,
        )
        > 0.5
    )


def test_gap_acceptance_calibration_model_uses_context_prior_when_step_is_missing() -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=2,
        min_step_samples=2,
    )
    for _ in range(8):
        builder.add_example(
            gap=4.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="after_full_accept",
            step_index=1,
        )
    for _ in range(24):
        builder.add_example(
            gap=0.1,
            accepted=False,
            layer_variant_label="layers_8",
            previous_round_state_label="start",
            step_index=1,
        )

    model = builder.build_model()
    default_step_1 = model.prior_accept_probability(
        layer_variant_label="layers_16",
        previous_round_state_label="after_zero_accept",
        step_index=1,
    )
    context_future_prior = model.prior_accept_probability(
        layer_variant_label="base",
        previous_round_state_label="after_full_accept",
        step_index=2,
    )
    context_future_estimate = model.estimate_accept_probability(
        gap=0.2,
        layer_variant_label="base",
        previous_round_state_label="after_full_accept",
        step_index=2,
    )

    assert default_step_1 < 0.3
    assert context_future_prior > 0.75
    assert context_future_estimate > 0.75
    assert context_future_prior > default_step_1 + 0.5


def test_gap_acceptance_calibration_model_estimates_next_step_acceptance_from_observed_gap(
) -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(6):
        builder.add_next_step_example(
            observed_gap=6.0,
            next_step_accepted=True,
            layer_variant_label="base",
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
        )
    for _ in range(6):
        builder.add_next_step_example(
            observed_gap=0.2,
            next_step_accepted=False,
            layer_variant_label="base",
            previous_round_state_label="after_full_accept",
            observed_step_index=1,
        )

    model = builder.build_model()

    high_gap_probability = model.estimate_next_step_accept_probability_from_observed_gap(
        gap=6.0,
        layer_variant_label="base",
        previous_round_state_label="after_full_accept",
        observed_step_index=1,
        fallback_prior_probability=0.5,
    )
    low_gap_probability = model.estimate_next_step_accept_probability_from_observed_gap(
        gap=0.2,
        layer_variant_label="base",
        previous_round_state_label="after_full_accept",
        observed_step_index=1,
        fallback_prior_probability=0.5,
    )

    assert high_gap_probability > 0.8
    assert low_gap_probability < 0.2


def test_gap_acceptance_calibration_builder_reads_round_trace_states() -> None:
    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3],
        full_token_ids=[1, 2, 3],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                draft_token_logit_gaps=[5.0, 0.5],
                proposal_round_state="start",
                acceptance_probabilities=[1.0, 0.0],
                accepted_token_ids=[2],
                rejection_index=1,
                correction_token_id=3,
            )
        ],
        metrics=DecodingMetrics(
            draft_model_calls=2,
            target_model_calls=2,
            drafted_tokens=2,
            accepted_tokens=1,
            corrected_tokens=1,
            extra_target_tokens=0,
            emitted_tokens=2,
            stopped_by_eos=False,
        ),
    )
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )

    builder.add_generation_result(result, layer_variant_label="base")
    model = builder.build_model()

    assert (
        model.estimate_accept_probability(
            gap=5.0,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=1,
        )
        > 0.7
    )
    assert (
        model.estimate_accept_probability(
            gap=0.5,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=2,
        )
        < 0.3
    )
    assert (
        model.estimate_next_step_accept_probability_from_observed_gap(
            gap=5.0,
            layer_variant_label="base",
            previous_round_state_label="start",
            observed_step_index=1,
            fallback_prior_probability=0.5,
        )
        < 0.3
    )


def test_resolve_next_round_proposal_state_label_matches_round_outcomes() -> None:
    assert resolve_next_round_proposal_state_label(
        round_mode="speculative",
        accepted_count=2,
        draft_token_count=2,
        correction_token_id=None,
        low_accept_max_accepted_tokens=1,
    ) == "after_full_accept"
    assert resolve_next_round_proposal_state_label(
        round_mode="speculative",
        accepted_count=0,
        draft_token_count=2,
        correction_token_id=7,
        low_accept_max_accepted_tokens=1,
    ) == "after_zero_accept"
    assert resolve_next_round_proposal_state_label(
        round_mode="single_step",
        accepted_count=1,
        draft_token_count=1,
        correction_token_id=None,
        low_accept_max_accepted_tokens=1,
    ) == "after_single_step"
