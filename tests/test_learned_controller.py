import json
from dataclasses import replace

import pytest

from specdec.acceptance import GapAcceptanceCalibrationBuilder
from specdec.config import DecodeConfig
from specdec.learned_controller import (
    LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
    LEARNED_ROUND_CONTROLLER_FEATURE_NAMES,
    LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES,
    LearnedRoundControllerArtifact,
    LearnedRoundControllerExample,
    build_learned_round_controller_examples,
    build_learned_round_controller_feature_dict,
    build_learned_round_controller_total_length_examples,
    build_learned_round_controller_total_length_feature_dict,
    fit_learned_round_controller,
    fit_learned_round_controller_total_length,
)
from specdec.schemas import DecodingMetrics, GenerationResult, RoundTrace


def test_build_learned_round_controller_feature_dict_encodes_round_state_flags() -> None:
    feature_dict = build_learned_round_controller_feature_dict(
        observed_proposal_logit_gaps=[1.0, 2.0],
        observed_count=2,
        proposal_length_cap=4,
        remaining_generation_budget=32,
        previous_round_state_label="after_partial_accept",
    )

    assert feature_dict["observed_count"] == 2.0
    assert feature_dict["proposal_length_cap"] == 4.0
    assert feature_dict["remaining_generation_budget"] == 32.0
    assert feature_dict["last_gap"] == 2.0
    assert feature_dict["gap_trend"] == 1.0
    assert feature_dict["prev_state_is_after_partial_accept"] == 1.0
    assert feature_dict["prev_state_is_after_zero_accept"] == 0.0
    assert feature_dict["prev_state_is_other"] == 0.0


def test_build_learned_round_controller_total_length_feature_dict_encodes_candidate_fields(
) -> None:
    feature_dict = build_learned_round_controller_total_length_feature_dict(
        observed_proposal_logit_gaps=[2.0],
        observed_count=1,
        proposal_length_cap=2,
        remaining_generation_budget=8,
        previous_round_state_label="start",
        observed_cumulative_accept_probabilities=[0.9],
        observed_prior_cumulative_accept_probabilities=[0.8],
        quality_adjustment=0.25,
        stop_candidate_total_length=1,
        candidate_total_length=2,
        candidate_cumulative_accept_probabilities=[0.9, 0.7],
        candidate_expected_emitted_tokens=2.7,
        stop_candidate_expected_emitted_tokens=1.9,
        candidate_verify_cost_ms=1.5,
        candidate_baseline_score_ms=3.0,
        stop_candidate_baseline_score_ms=2.2,
        stop_candidate_verify_cost_ms=1.0,
    )

    assert feature_dict["candidate_total_length"] == 2.0
    assert feature_dict["candidate_future_append_calls"] == 1.0
    assert feature_dict["candidate_verify_cost_ms"] == 1.5
    assert feature_dict["candidate_baseline_expected_emitted_tokens_gain_vs_stop"] == (
        pytest.approx(0.8)
    )
    assert feature_dict["candidate_baseline_gain_vs_stop_ms"] == pytest.approx(0.8)
    assert feature_dict["observed_quality_adjustment"] == 0.25
    assert feature_dict["candidate_last_cumulative_accept_probability"] == 0.7
    assert feature_dict["observed_last_accept_logit_residual"] > 0.0
    assert feature_dict["observed_last_accept_probability_residual"] == pytest.approx(0.1)
    assert feature_dict["candidate_first_future_marginal_accept_probability"] == pytest.approx(
        0.7777777777777778
    )
    assert feature_dict["candidate_mean_future_marginal_accept_probability"] == pytest.approx(
        0.7777777777777778
    )
    assert feature_dict["candidate_mean_future_cumulative_accept_probability"] == pytest.approx(
        0.7
    )
    assert feature_dict["candidate_future_accept_drop_from_observed_last"] == pytest.approx(
        0.2
    )
    assert feature_dict["candidate_verify_cost_delta_vs_stop_ms"] == pytest.approx(0.5)
    assert feature_dict["prev_state_is_start"] == 1.0


def test_build_learned_round_controller_examples_uses_realized_one_step_utility() -> None:
    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3, 4],
        full_token_ids=[1, 2, 3, 4],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                draft_token_logit_gaps=[2.0, 1.8],
                accepted_token_ids=[2, 3],
                extra_token_id=4,
                round_mode="speculative",
                proposal_round_state="start",
            )
        ],
        metrics=DecodingMetrics(
            draft_model_calls=2,
            target_model_calls=2,
            drafted_tokens=2,
            accepted_tokens=2,
            corrected_tokens=0,
            extra_target_tokens=1,
            emitted_tokens=3,
            stopped_by_eos=False,
        ),
    )
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=8,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path="unused.json",
    )

    examples = build_learned_round_controller_examples(
        results=[result],
        decode_config=decode_config,
        eos_token_id=None,
    )

    assert len(examples) == 1
    example = examples[0]
    assert example.observed_count == 1
    assert example.continue_label is True
    assert example.utility_delta_ms == 9.0
    assert example.features["prev_state_is_start"] == 1.0


def test_fit_learned_round_controller_returns_serializable_artifact(tmp_path) -> None:
    positive_feature_dict = build_learned_round_controller_feature_dict(
        observed_proposal_logit_gaps=[3.0],
        observed_count=1,
        proposal_length_cap=2,
        remaining_generation_budget=16,
        previous_round_state_label="start",
    )
    negative_feature_dict = build_learned_round_controller_feature_dict(
        observed_proposal_logit_gaps=[0.1],
        observed_count=1,
        proposal_length_cap=2,
        remaining_generation_budget=16,
        previous_round_state_label="after_zero_accept",
    )
    examples = [
        LearnedRoundControllerExample(
            observed_count=1,
            proposal_length_cap=2,
            remaining_generation_budget=16,
            previous_round_state_label="start",
            prefix_logit_gaps=[3.0],
            stop_candidate_utility_ms=0.0,
            continue_candidate_utility_ms=4.0,
            utility_delta_ms=4.0,
            continue_label=True,
            accepted_count_full=2,
            proposed_count_full=2,
            features=positive_feature_dict,
        ),
        LearnedRoundControllerExample(
            observed_count=1,
            proposal_length_cap=2,
            remaining_generation_budget=16,
            previous_round_state_label="after_zero_accept",
            prefix_logit_gaps=[0.1],
            stop_candidate_utility_ms=1.0,
            continue_candidate_utility_ms=-2.0,
            utility_delta_ms=-3.0,
            continue_label=False,
            accepted_count_full=0,
            proposed_count_full=2,
            features=negative_feature_dict,
        ),
    ]

    artifact = fit_learned_round_controller(
        examples=examples * 8,
        model_type="linear",
        epochs=40,
        learning_rate=0.1,
        validation_fraction=0.25,
    )

    assert artifact.artifact_type == LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE
    assert artifact.feature_names == LEARNED_ROUND_CONTROLLER_FEATURE_NAMES
    assert 0.0 < artifact.threshold < 1.0
    assert artifact.training_summary["positive_utility_delta_ms_mean"] > 0.0
    assert artifact.training_summary["negative_utility_delta_ms_mean"] < 0.0

    artifact_path = tmp_path / "artifact.json"
    artifact.save(artifact_path)
    loaded = LearnedRoundControllerArtifact.load(artifact_path)
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert payload["artifact_type"] == LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE
    should_continue, probability = loaded.should_continue(positive_feature_dict)
    assert should_continue is True
    assert 0.0 <= probability <= 1.0
    assert loaded.expected_utility_delta_ms(positive_feature_dict) > 0.0


def test_build_and_fit_total_length_round_controller_examples(tmp_path) -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(4):
        builder.add_example(
            gap=2.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=2.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=2,
        )
        builder.add_next_step_example(
            observed_gap=2.0,
            next_step_accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            observed_step_index=1,
        )
    acceptance_model = builder.build_model()

    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3, 4],
        full_token_ids=[1, 2, 3, 4],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                draft_token_logit_gaps=[2.0, 1.8],
                accepted_token_ids=[2, 3],
                extra_token_id=4,
                round_mode="speculative",
                proposal_round_state="start",
            )
        ],
        metrics=DecodingMetrics(
            draft_model_calls=2,
            target_model_calls=2,
            drafted_tokens=2,
            accepted_tokens=2,
            corrected_tokens=0,
            extra_target_tokens=1,
            emitted_tokens=3,
            stopped_by_eos=False,
        ),
    )
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=8,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path="unused.json",
    )

    examples = build_learned_round_controller_total_length_examples(
        results=[result],
        decode_config=decode_config,
        eos_token_id=None,
        acceptance_calibration_model=acceptance_model,
        draft_layer_variant_label="base",
    )

    assert len(examples) == 2
    assert {example.candidate_total_length for example in examples} == {1, 2}
    assert all(example.decision_id == examples[0].decision_id for example in examples)
    assert sum(example.candidate_is_best_label for example in examples) == 1
    assert examples[0].features["candidate_total_length"] in {1.0, 2.0}
    assert all(
        len(example.observed_prior_cumulative_accept_probabilities) == example.observed_count
        for example in examples
    )
    stop_example = next(example for example in examples if example.candidate_total_length == 1)
    continue_example = next(
        example for example in examples if example.candidate_total_length == 2
    )
    assert stop_example.candidate_realized_gain_vs_stop_ms == pytest.approx(0.0)
    assert continue_example.candidate_realized_gain_vs_stop_ms > 0.0
    assert stop_example.candidate_realized_runtime_aligned_gain_vs_stop_ms == pytest.approx(0.0)
    assert continue_example.candidate_realized_future_draft_runtime_ms == pytest.approx(1.0)
    assert continue_example.candidate_realized_verify_runtime_ms == pytest.approx(0.0)
    assert continue_example.candidate_realized_runtime_aligned_gain_vs_stop_ms > 0.0

    artifact = fit_learned_round_controller_total_length(
        examples=examples * 8,
        model_type="linear",
        target_mode="gain_vs_stop",
        epochs=40,
        learning_rate=0.1,
        validation_fraction=0.25,
    )

    assert artifact.artifact_type == LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE
    assert artifact.feature_names == LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES
    assert artifact.prediction_mode == "candidate_utility_ms"
    assert artifact.threshold is None
    assert artifact.training_summary["objective_type"] == "total_length_gain_vs_stop"
    assert artifact.training_summary["target_mode"] == "gain_vs_stop"

    artifact_path = tmp_path / "total_length_artifact.json"
    artifact.save(artifact_path)
    loaded = LearnedRoundControllerArtifact.load(artifact_path)
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert payload["artifact_type"] == LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE
    predicted_value = loaded.predict_candidate_utility_ms(examples[0].features)
    assert isinstance(predicted_value, float)


def test_build_total_length_examples_runtime_aligned_uses_measured_timings(
    tmp_path,
) -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(4):
        builder.add_example(
            gap=2.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=2.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=2,
        )
        builder.add_next_step_example(
            observed_gap=2.0,
            next_step_accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            observed_step_index=1,
        )
    acceptance_model = builder.build_model()

    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3, 4],
        full_token_ids=[1, 2, 3, 4],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                draft_token_logit_gaps=[2.0, 1.8],
                draft_token_continuation_runtimes_ms=[5.0, None],
                accepted_token_ids=[2, 3],
                extra_token_id=4,
                round_mode="speculative",
                proposal_round_state="start",
                target_verify_runtime_ms=20.0,
            )
        ],
        metrics=DecodingMetrics(
            draft_model_calls=2,
            target_model_calls=2,
            drafted_tokens=2,
            accepted_tokens=2,
            corrected_tokens=0,
            extra_target_tokens=1,
            emitted_tokens=3,
            stopped_by_eos=False,
        ),
    )
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=8,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path="unused.json",
        proposal_cost_model_target_only_step_ms=12.0,
    )

    examples = build_learned_round_controller_total_length_examples(
        results=[result],
        decode_config=decode_config,
        eos_token_id=None,
        acceptance_calibration_model=acceptance_model,
        draft_layer_variant_label="base",
    )

    stop_example = next(example for example in examples if example.candidate_total_length == 1)
    continue_example = next(
        example for example in examples if example.candidate_total_length == 2
    )
    assert continue_example.candidate_realized_gain_vs_stop_ms > 0.0
    assert continue_example.candidate_realized_future_draft_runtime_ms == pytest.approx(5.0)
    assert continue_example.candidate_realized_verify_runtime_ms == pytest.approx(20.0)
    assert continue_example.candidate_realized_runtime_aligned_gain_vs_stop_ms < 0.0
    assert stop_example.candidate_realized_runtime_aligned_gain_vs_stop_ms == pytest.approx(0.0)
    assert continue_example.candidate_realized_target_only_baseline_ms == pytest.approx(36.0)
    assert continue_example.candidate_realized_wall_clock_runtime_ms == pytest.approx(25.0)
    assert continue_example.candidate_realized_wall_clock_gain_vs_target_only_ms == (
        pytest.approx(11.0)
    )
    assert stop_example.candidate_realized_target_only_baseline_ms == pytest.approx(24.0)
    assert stop_example.candidate_realized_wall_clock_runtime_ms == pytest.approx(0.0)
    assert stop_example.candidate_realized_wall_clock_gain_vs_target_only_ms == (
        pytest.approx(24.0)
    )

    artifact = fit_learned_round_controller_total_length(
        examples=examples * 8,
        model_type="linear",
        target_mode="runtime_aligned",
        epochs=40,
        learning_rate=0.1,
        validation_fraction=0.0,
    )

    assert artifact.training_summary["objective_type"] == "total_length_runtime_aligned"
    assert artifact.training_summary["target_mode"] == "runtime_aligned"

    artifact_path = tmp_path / "runtime_aligned_total_length_artifact.json"
    artifact.save(artifact_path)
    loaded = LearnedRoundControllerArtifact.load(artifact_path)
    predicted_value = loaded.predict_candidate_utility_ms(stop_example.features)
    assert isinstance(predicted_value, float)

    wall_clock_artifact = fit_learned_round_controller_total_length(
        examples=examples * 8,
        model_type="linear",
        target_mode="wall_clock_aligned",
        epochs=40,
        learning_rate=0.1,
        validation_fraction=0.0,
    )

    assert (
        wall_clock_artifact.training_summary["objective_type"]
        == "total_length_wall_clock_aligned"
    )
    assert wall_clock_artifact.training_summary["target_mode"] == "wall_clock_aligned"


@pytest.mark.parametrize(
    (
        "training_style",
        "expected_objective_type",
        "expected_selector_loss_type",
        "expected_selector_regret_weight",
    ),
    [
        (
            "action_selector",
            "total_length_action_selector",
            "cross_entropy",
            None,
        ),
        (
            "action_selector_cost_sensitive",
            "total_length_action_selector_cost_sensitive",
            "expected_regret",
            None,
        ),
        (
            "action_selector_hybrid",
            "total_length_action_selector_hybrid",
            "cross_entropy_plus_expected_regret",
            0.2,
        ),
    ],
)
def test_fit_total_length_round_controller_action_selector_returns_selector_artifact(
    tmp_path,
    training_style: str,
    expected_objective_type: str,
    expected_selector_loss_type: str,
    expected_selector_regret_weight: float | None,
) -> None:
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=1.0,
        max_gap=8.0,
        smoothing_alpha=1.0,
        min_bin_samples=1,
        min_step_samples=1,
    )
    for _ in range(4):
        builder.add_example(
            gap=2.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=1,
        )
        builder.add_example(
            gap=2.0,
            accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            step_index=2,
        )
        builder.add_next_step_example(
            observed_gap=2.0,
            next_step_accepted=True,
            layer_variant_label="base",
            previous_round_state_label="start",
            observed_step_index=1,
        )
    acceptance_model = builder.build_model()

    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3, 4],
        full_token_ids=[1, 2, 3, 4],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                draft_token_logit_gaps=[2.0, 1.8],
                accepted_token_ids=[2, 3],
                extra_token_id=4,
                round_mode="speculative",
                proposal_round_state="start",
            )
        ],
        metrics=DecodingMetrics(
            draft_model_calls=2,
            target_model_calls=2,
            drafted_tokens=2,
            accepted_tokens=2,
            corrected_tokens=0,
            extra_target_tokens=1,
            emitted_tokens=3,
            stopped_by_eos=False,
        ),
    )
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=8,
        proposal_cost_model_controller=True,
        proposal_cost_model_mode="round",
        proposal_cost_model_draft_append_ms=1.0,
        proposal_cost_model_future_token_value_ms=10.0,
        proposal_cost_model_target_verify_ms_by_proposal_length=[0.0, 0.0],
        proposal_cost_model_acceptance_calibration_path="unused.json",
    )

    base_examples = build_learned_round_controller_total_length_examples(
        results=[result],
        decode_config=decode_config,
        eos_token_id=None,
        acceptance_calibration_model=acceptance_model,
        draft_layer_variant_label="base",
    )
    train_examples = [
        replace(example, decision_id=f"{example.decision_id}_copy_{copy_index}")
        for copy_index in range(8)
        for example in base_examples
    ]

    artifact = fit_learned_round_controller_total_length(
        examples=train_examples,
        model_type="linear",
        target_mode="gain_vs_stop",
        training_style=training_style,
        selector_regret_weight=0.2,
        epochs=40,
        learning_rate=0.1,
        validation_fraction=0.25,
    )

    assert artifact.artifact_type == LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE
    assert artifact.feature_names == LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES
    assert artifact.prediction_mode == "candidate_action_logit"
    assert artifact.threshold is None
    assert artifact.training_summary["objective_type"] == expected_objective_type
    assert artifact.training_summary["target_mode"] == "gain_vs_stop"
    assert artifact.training_summary["training_style"] == training_style
    assert artifact.training_summary["selector_loss_type"] == expected_selector_loss_type
    assert (
        artifact.training_summary["selector_regret_weight"]
        == expected_selector_regret_weight
    )

    artifact_path = tmp_path / f"{training_style}_total_length_artifact.json"
    artifact.save(artifact_path)
    loaded = LearnedRoundControllerArtifact.load(artifact_path)
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert payload["artifact_type"] == LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE
    predicted_logit = loaded.predict_candidate_action_logit(base_examples[0].features)
    assert isinstance(predicted_logit, float)

    selected_total_length, _, score_by_total_length = loaded.select_total_length_candidate(
        [
            (example.candidate_total_length, example.features)
            for example in base_examples
        ]
    )
    assert selected_total_length == 2
    assert set(score_by_total_length) == {1, 2}
