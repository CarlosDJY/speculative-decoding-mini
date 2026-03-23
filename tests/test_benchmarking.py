import pytest

from specdec.benchmarking import (
    BenchmarkScenario,
    BenchmarkScenarioDefinition,
    InterleavedBenchmarkResult,
    _analyze_round_traces,
    _build_comparison_against_target_only,
    _build_draft_layer_sweep_variant_model_configs,
    _build_draft_verify_tradeoff_vs_baseline,
    _build_logit_gap_compare_variant_decode_configs,
    _build_logit_gap_effect_vs_off,
    _build_round_gating_compare_variant_decode_configs,
    _build_round_gating_effect_vs_off,
    _build_shadow_decoder_layer_cost_ms,
    _build_unique_json_output_path,
    _derive_draft_operation_counts,
    _estimate_draft_decoder_layer_time_ms_by_label,
    _normalize_gamma_values,
    _normalize_positive_float_values,
    _normalize_positive_int_values,
    _normalize_verify_cost_schedules,
    _order_scenarios_for_cycle,
    _shared_generation_config_payload,
    _validate_proposal_policy_compare_configs,
    benchmark_transformers_draft_layer_sweep_config,
    benchmark_transformers_logit_gap_compare_config,
    benchmark_transformers_proposal_policy_compare_configs,
    benchmark_transformers_proposal_policy_joint_search_configs,
    benchmark_transformers_proposal_policy_prompt_set_compare_configs,
    benchmark_transformers_round_gating_compare_config,
    fit_transformers_learned_round_controller_config,
)
from specdec.config import DecodeConfig, HFModelConfig, SamplingConfig, TransformersRunConfig
from specdec.learned_controller import (
    LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
    LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES,
    LearnedRoundControllerArtifact,
    LearnedRoundControllerTotalLengthExample,
)
from specdec.schemas import BenchmarkRunResult, DecodingMetrics, GenerationResult, RoundTrace


def test_normalize_gamma_values_validates_and_deduplicates() -> None:
    assert _normalize_gamma_values([2, 4, 2, 1]) == [2, 4, 1]


def test_normalize_gamma_values_rejects_empty_input() -> None:
    try:
        _normalize_gamma_values([])
    except ValueError as exc:
        assert "at least one gamma value" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("Expected ValueError for empty gamma list.")


def test_normalize_positive_int_values_validates_and_deduplicates() -> None:
    assert _normalize_positive_int_values([16, 8, 16], value_label="layers") == [16, 8]


def test_normalize_positive_float_values_validates_and_deduplicates() -> None:
    assert _normalize_positive_float_values([40.0, 45.0, 40.0], value_label="fv") == [
        40.0,
        45.0,
    ]


def test_normalize_verify_cost_schedules_validates_and_deduplicates() -> None:
    assert _normalize_verify_cost_schedules(
        [[18.4, 24.0], [18.4, 24.0], [17.5, 22.1]]
    ) == [
        (18.4, 24.0),
        (17.5, 22.1),
    ]


def test_build_round_gating_compare_variant_decode_configs_toggles_after_correction() -> None:
    decode_config = DecodeConfig(gamma=2, max_new_tokens=16, target_verify_mode="cached_batched")

    variants = _build_round_gating_compare_variant_decode_configs(decode_config)

    assert variants["after_correction_off"].round_single_step_after_correction is False
    assert variants["after_correction_on"].round_single_step_after_correction is True


def test_build_draft_layer_sweep_variant_model_configs_includes_base_and_layers() -> None:
    base_model_config = HFModelConfig(model_name="draft")

    variants = _build_draft_layer_sweep_variant_model_configs(
        base_model_config,
        max_decoder_layers=[16, 8],
    )

    assert list(variants) == ["base_draft", "layers_16", "layers_8"]
    assert variants["base_draft"].max_decoder_layers is None
    assert variants["layers_16"].max_decoder_layers == 16
    assert variants["layers_8"].max_decoder_layers == 8


def test_order_scenarios_for_cycle_alternates_direction() -> None:
    scenarios = [
        BenchmarkScenarioDefinition(name="target_only", mode="target_only", run_once=lambda: None),
        BenchmarkScenarioDefinition(name="gamma_2", mode="speculative", run_once=lambda: None),
        BenchmarkScenarioDefinition(name="gamma_4", mode="speculative", run_once=lambda: None),
    ]

    first_cycle = _order_scenarios_for_cycle(scenarios, cycle_index=0)
    second_cycle = _order_scenarios_for_cycle(scenarios, cycle_index=1)

    assert [scenario.name for scenario in first_cycle] == ["target_only", "gamma_2", "gamma_4"]
    assert [scenario.name for scenario in second_cycle] == ["gamma_4", "gamma_2", "target_only"]


def test_derive_draft_operation_counts_tracks_proposal_replay_and_catchup() -> None:
    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3, 4, 5, 6],
        full_token_ids=[1, 2, 3, 4, 5, 6],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                accepted_token_ids=[2],
                rejection_index=1,
                correction_token_id=4,
            ),
            RoundTrace(
                round_index=1,
                draft_token_ids=[5, 6],
                draft_token_probabilities=[1.0, 1.0],
                accepted_token_ids=[5, 6],
                extra_token_id=6,
            ),
        ],
        metrics=DecodingMetrics(
            draft_model_calls=4,
            target_model_calls=3,
            drafted_tokens=4,
            accepted_tokens=3,
            corrected_tokens=1,
            extra_target_tokens=1,
            emitted_tokens=5,
            stopped_by_eos=False,
        ),
    )

    counts = _derive_draft_operation_counts(result, draft_supports_rewind=False)

    assert counts["proposal_append_token_calls"] == 2
    assert counts["rejection_rounds"] == 1
    assert counts["rejection_path_label"] == "draft.rejection_replay_append_tokens"
    assert counts["rejection_replay_token_histogram"] == {"2": 1}
    assert counts["all_accepted_extra_rounds"] == 1
    assert counts["all_accepted_catchup_calls"] == 0
    assert counts["final_round_skipped_catchup"] is True


def test_analyze_round_traces_builds_histograms_and_low_accept_followthrough() -> None:
    result = GenerationResult(
        prompt_token_ids=[1],
        generated_token_ids=[2, 3, 4, 5, 6, 7],
        full_token_ids=[1, 2, 3, 4, 5, 6, 7],
        text="demo",
        round_traces=[
            RoundTrace(
                round_index=0,
                draft_token_ids=[2, 3],
                draft_token_probabilities=[1.0, 1.0],
                accepted_token_ids=[2],
                rejection_index=1,
                correction_token_id=4,
            ),
            RoundTrace(
                round_index=1,
                draft_token_ids=[5, 6],
                draft_token_probabilities=[1.0, 1.0],
                accepted_token_ids=[5, 6],
                extra_token_id=7,
            ),
            RoundTrace(
                round_index=2,
                draft_token_ids=[8, 9],
                draft_token_probabilities=[1.0, 1.0],
                accepted_token_ids=[],
                rejection_index=0,
                correction_token_id=10,
            ),
            RoundTrace(
                round_index=3,
                draft_token_ids=[11],
                draft_token_probabilities=[1.0],
                accepted_token_ids=[11],
                rejection_index=None,
                correction_token_id=None,
                round_mode="single_step",
                gating_reason="after_correction",
            ),
            RoundTrace(
                round_index=4,
                draft_token_ids=[12, 13],
                draft_token_probabilities=[1.0, 1.0],
                accepted_token_ids=[12],
                rejection_index=1,
                correction_token_id=14,
            ),
        ],
        metrics=DecodingMetrics(
            draft_model_calls=5,
            target_model_calls=5,
            drafted_tokens=8,
            accepted_tokens=5,
            corrected_tokens=2,
            extra_target_tokens=1,
            emitted_tokens=6,
            stopped_by_eos=False,
        ),
    )

    analysis = _analyze_round_traces(result)

    assert analysis["round_count"] == 5
    assert analysis["accepted_count_histogram"] == {"0": 1, "1": 3, "2": 1}
    assert analysis["proposal_length_histogram"] == {"1": 1, "2": 4}
    assert analysis["round_mode_histogram"] == {"single_step": 1, "speculative": 4}
    assert analysis["gating_reason_histogram"] == {"after_correction": 1, "none": 4}
    assert analysis["acceptance_transition_histogram"]["1->2"] == 1
    assert analysis["acceptance_transition_histogram"]["2->0"] == 1
    zero_accept = analysis["low_accept_candidate_analysis"]["0"]
    assert zero_accept["matching_rounds_total"] == 1
    assert zero_accept["matching_rounds_with_next_round"] == 1
    assert zero_accept["next_round_accepted_count_histogram"] == {"1": 1}
    assert zero_accept["next_round_full_accept_ratio"] == 1.0
    low_accept = analysis["low_accept_candidate_analysis"]["1"]
    assert low_accept["matching_rounds_total"] == 3
    assert low_accept["matching_rounds_with_next_round"] == 2
    assert low_accept["trailing_matching_rounds_without_next_round"] == 1
    assert low_accept["next_round_accepted_count_histogram"] == {"1": 1, "2": 1}
    assert low_accept["next_round_low_accept_ratio"] == 0.0


def test_build_draft_verify_tradeoff_vs_baseline_computes_per_saved_verify_ratio() -> None:
    comparisons = _build_draft_verify_tradeoff_vs_baseline(
        {
            "1": {
                "target_verify_calls": 10,
                "draft_decoder_layer_time_ms_total": 100.0,
                "draft_decoder_layer_time_ms_by_label": {
                    "draft.proposal_append_token": 60.0,
                    "draft.all_accepted_catchup_append_tokens": 40.0,
                },
            },
            "2": {
                "target_verify_calls": 7,
                "draft_decoder_layer_time_ms_total": 115.0,
                "draft_decoder_layer_time_ms_by_label": {
                    "draft.proposal_append_token": 70.0,
                    "draft.all_accepted_catchup_append_tokens": 45.0,
                },
            },
        },
        baseline_gamma_text="1",
    )

    assert comparisons["1"]["saved_target_verify_calls_vs_baseline"] == 0
    assert comparisons["1"]["extra_draft_decoder_layer_time_ms_per_saved_target_verify"] is None
    assert comparisons["2"]["saved_target_verify_calls_vs_baseline"] == 3
    assert comparisons["2"]["extra_draft_decoder_layer_time_ms_vs_baseline"] == 15.0
    assert comparisons["2"]["extra_draft_decoder_layer_time_ms_per_saved_target_verify"] == 5.0


def test_estimate_draft_decoder_layer_time_ms_by_label_uses_shadow_costs() -> None:
    shadow_costs = {
        "append_token_1": 3.0,
        "append_tokens_1": 4.0,
        "append_tokens_2": 5.0,
    }

    estimated = _estimate_draft_decoder_layer_time_ms_by_label(
        {
            "proposal_append_token_calls": 4,
            "rejection_rounds": 2,
            "rejection_path_label": "draft.rejection_replay_append_tokens",
            "rejection_replay_token_histogram": {"1": 1, "2": 1},
            "all_accepted_extra_rounds": 3,
            "all_accepted_catchup_calls": 2,
            "final_round_skipped_catchup": True,
            "round_count": 5,
        },
        shadow_decoder_layer_cost_ms=shadow_costs,
    )

    assert estimated["draft.proposal_append_token"] == 12.0
    assert estimated["draft.all_accepted_catchup_append_tokens"] == 10.0
    assert estimated["draft.rejection_replay_append_tokens"] == 9.0


def test_build_shadow_decoder_layer_cost_ms_reads_decoder_layer_group() -> None:
    costs = _build_shadow_decoder_layer_cost_ms(
        {
            "append_token_1": {
                "module_group_stats": [
                    {"name": "decoder_layers_total", "avg_wall_time_sec": 0.002},
                    {"name": "lm_head", "avg_wall_time_sec": 0.0001},
                ]
            }
        }
    )

    assert costs["append_token_1"] == 2.0


def test_shared_generation_config_payload_includes_round_gating_fields() -> None:
    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            proposal_cost_model_round_selection_mode="learned_total_length",
            proposal_cost_model_learned_controller_path="outputs/analysis/learned.json",
            proposal_cost_model_after_full_accept_logit_gap_threshold=1.0,
            proposal_cost_model_gap_logit_midpoint=1.25,
            proposal_cost_model_gap_logit_scale=1.5,
            proposal_cost_model_observed_quality_weight=0.75,
            proposal_cost_model_margin_ms=2.0,
            proposal_cost_model_round_start_target_only_gate=True,
            proposal_cost_model_target_only_step_ms=19.5,
            round_single_step_after_low_accept_rounds=2,
            round_single_step_low_accept_max_accepted_tokens=1,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    payload = _shared_generation_config_payload(config)

    assert payload["proposal_cost_model_controller"] is True
    assert payload["proposal_cost_model_mode"] == "round"
    assert payload["proposal_cost_model_draft_append_ms"] == 27.4
    assert payload["proposal_cost_model_future_token_value_ms"] == 50.9
    assert payload["proposal_cost_model_target_verify_ms_by_proposal_length"] == [18.4, 24.0]
    assert (
        payload["proposal_cost_model_acceptance_calibration_path"]
        == "outputs/analysis/demo.json"
    )
    assert payload["proposal_cost_model_round_selection_mode"] == "learned_total_length"
    assert (
        payload["proposal_cost_model_learned_controller_path"]
        == "outputs/analysis/learned.json"
    )
    assert payload["proposal_cost_model_after_full_accept_logit_gap_threshold"] == 1.0
    assert payload["proposal_cost_model_gap_logit_midpoint"] == 1.25
    assert payload["proposal_cost_model_gap_logit_scale"] == 1.5
    assert payload["proposal_cost_model_observed_quality_weight"] == 0.75
    assert payload["proposal_cost_model_margin_ms"] == 2.0
    assert payload["proposal_cost_model_round_start_target_only_gate"] is True
    assert payload["proposal_cost_model_target_only_step_ms"] == 19.5
    assert payload["round_single_step_after_low_accept_rounds"] == 2
    assert payload["round_single_step_low_accept_max_accepted_tokens"] == 1
    assert payload["target_verify_mode"] == "cached_batched"


def test_build_logit_gap_compare_variant_decode_configs_disables_off_variant() -> None:
    decode_config = DecodeConfig(
        gamma=2,
        proposal_logit_gap_threshold=1.0,
        proposal_logit_gap_start_step=2,
        max_new_tokens=16,
        target_verify_mode="cached_batched",
    )

    variants = _build_logit_gap_compare_variant_decode_configs(decode_config)

    assert variants["logit_gap_on"] == decode_config
    assert variants["logit_gap_off"].proposal_logit_gap_threshold is None
    assert variants["logit_gap_off"].proposal_logit_gap_start_step == 1


def test_build_logit_gap_compare_variant_decode_configs_accepts_overrides() -> None:
    decode_config = DecodeConfig(
        gamma=2,
        max_new_tokens=16,
        target_verify_mode="cached_batched",
    )

    variants = _build_logit_gap_compare_variant_decode_configs(
        decode_config,
        heuristic_threshold=0.75,
        heuristic_start_step=2,
    )

    assert variants["logit_gap_on"].proposal_logit_gap_threshold == 0.75
    assert variants["logit_gap_on"].proposal_logit_gap_start_step == 2
    assert variants["logit_gap_off"].proposal_logit_gap_threshold is None
    assert variants["logit_gap_off"].proposal_logit_gap_start_step == 1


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
def test_fit_transformers_learned_round_controller_config_passes_total_length_training_style(
    monkeypatch,
    tmp_path,
    training_style: str,
    expected_objective_type: str,
    expected_selector_loss_type: str,
    expected_selector_regret_weight: float | None,
) -> None:
    import specdec.benchmarking as benchmarking

    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_round_selection_mode="learned_total_length",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            proposal_cost_model_learned_controller_path="outputs/analysis/artifact.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Runtime prompt",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.model_name = name
            self.eos_token_id = None

        def encode(self, text: str) -> list[int]:
            return [1, len(text)]

    class FakeDecoder:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def generate(
            self,
            prompt_ids,
            *,
            collect_traces=True,
            collect_greedy_proposal_logit_gaps=True,
            collect_controller_training_timings=False,
        ):
            return _make_generation_result([5, 6, 7])

    sample_example = LearnedRoundControllerTotalLengthExample(
        decision_id="decision-1",
        observed_count=1,
        proposal_length_cap=2,
        remaining_generation_budget=16,
        previous_round_state_label="start",
        prefix_logit_gaps=[2.0],
        observed_cumulative_accept_probabilities=[0.9],
        observed_prior_cumulative_accept_probabilities=[0.8],
        observed_marginal_accept_probabilities=[0.9],
        quality_adjustment=0.0,
        stop_candidate_total_length=1,
        candidate_total_length=2,
        candidate_realized_utility_ms=5.0,
        candidate_realized_gain_vs_stop_ms=3.0,
        candidate_realized_future_draft_runtime_ms=1.0,
        candidate_realized_verify_runtime_ms=2.0,
        candidate_realized_runtime_aligned_ms=2.0,
        candidate_realized_runtime_aligned_gain_vs_stop_ms=1.0,
        candidate_realized_target_only_baseline_ms=6.0,
        candidate_realized_wall_clock_runtime_ms=3.0,
        candidate_realized_wall_clock_gain_vs_target_only_ms=3.0,
        candidate_baseline_score_ms=4.0,
        candidate_baseline_gain_vs_stop_ms=2.0,
        candidate_verify_cost_ms=2.0,
        candidate_expected_emitted_tokens=2.0,
        best_total_length_label=2,
        candidate_is_best_label=True,
        accepted_count_full=2,
        proposed_count_full=2,
        features={
            name: (2.0 if name == "candidate_total_length" else 0.0)
            for name in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES
        },
    )

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "resolve_draft_layer_variant_label",
        lambda draft: "base",
    )
    monkeypatch.setattr(
        benchmarking.GapAcceptanceCalibrationModel,
        "load",
        classmethod(lambda cls, path: object()),
    )
    monkeypatch.setattr(
        benchmarking,
        "build_learned_round_controller_total_length_examples",
        lambda **kwargs: [sample_example],
    )

    def fake_fit_total_length(**kwargs):
        captured["training_style"] = kwargs["training_style"]
        captured["selector_regret_weight"] = kwargs["selector_regret_weight"]
        return LearnedRoundControllerArtifact(
            artifact_type=LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
            model_type="linear",
            feature_names=list(LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES),
            feature_means=[0.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
            feature_stds=[1.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
            prediction_mode="candidate_action_logit",
            threshold=None,
            target_mean=None,
            target_std=None,
            training_summary={
                "objective_type": expected_objective_type,
                "training_style": training_style,
                "selector_loss_type": expected_selector_loss_type,
                "selector_regret_weight": expected_selector_regret_weight,
            },
            weights={
                "weight": [0.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
                "bias": 0.0,
            },
        )

    monkeypatch.setattr(
        benchmarking,
        "fit_learned_round_controller_total_length",
        fake_fit_total_length,
    )
    monkeypatch.setattr(
        benchmarking,
        "_build_unique_json_output_path",
        lambda *, output_dir, filename_prefix, timestamp_text: (
            tmp_path / f"{filename_prefix}.json"
        ),
    )

    payload, output_path, artifact_path = fit_transformers_learned_round_controller_config(
        config,
        warmup_runs=0,
        repeat_runs=1,
        total_length_target_mode="runtime_aligned",
        total_length_training_style=training_style,
        total_length_selector_regret_weight=0.2,
        output_dir=tmp_path,
    )

    assert captured["training_style"] == training_style
    assert captured["selector_regret_weight"] == 0.2
    assert payload["config"]["total_length_training_style"] == training_style
    assert payload["config"]["total_length_selector_regret_weight"] == 0.2
    assert payload["training_summary"]["objective_type"] == expected_objective_type
    assert payload["training_summary"]["selector_loss_type"] == expected_selector_loss_type
    assert (
        payload["training_summary"]["selector_regret_weight"]
        == expected_selector_regret_weight
    )
    assert output_path == tmp_path / "learned_round_controller_fit.json"
    assert artifact_path == tmp_path / "learned_round_controller_artifact.json"


def test_fit_transformers_learned_round_controller_uses_measured_target_only_step(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_round_selection_mode="learned_total_length",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            proposal_cost_model_learned_controller_path="outputs/analysis/artifact.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Runtime prompt",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.model_name = name
            self.eos_token_id = None

        def encode(self, text: str) -> list[int]:
            return [1, len(text)]

    class FakeDecoder:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def generate(
            self,
            prompt_ids,
            *,
            collect_traces=True,
            collect_greedy_proposal_logit_gaps=True,
            collect_controller_training_timings=False,
        ):
            return _make_generation_result([5, 6, 7])

    sample_example = LearnedRoundControllerTotalLengthExample(
        decision_id="decision-1",
        observed_count=1,
        proposal_length_cap=2,
        remaining_generation_budget=16,
        previous_round_state_label="start",
        prefix_logit_gaps=[2.0],
        observed_cumulative_accept_probabilities=[0.9],
        observed_prior_cumulative_accept_probabilities=[0.8],
        observed_marginal_accept_probabilities=[0.9],
        quality_adjustment=0.0,
        stop_candidate_total_length=1,
        candidate_total_length=2,
        candidate_realized_utility_ms=5.0,
        candidate_realized_gain_vs_stop_ms=3.0,
        candidate_realized_future_draft_runtime_ms=1.0,
        candidate_realized_verify_runtime_ms=2.0,
        candidate_realized_runtime_aligned_ms=2.0,
        candidate_realized_runtime_aligned_gain_vs_stop_ms=1.0,
        candidate_realized_target_only_baseline_ms=6.0,
        candidate_realized_wall_clock_runtime_ms=3.0,
        candidate_realized_wall_clock_gain_vs_target_only_ms=3.0,
        candidate_baseline_score_ms=4.0,
        candidate_baseline_gain_vs_stop_ms=2.0,
        candidate_verify_cost_ms=2.0,
        candidate_expected_emitted_tokens=2.0,
        best_total_length_label=2,
        candidate_is_best_label=True,
        accepted_count_full=2,
        proposed_count_full=2,
        features={
            name: (2.0 if name == "candidate_total_length" else 0.0)
            for name in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES
        },
    )

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "resolve_draft_layer_variant_label",
        lambda draft: "base",
    )
    monkeypatch.setattr(
        benchmarking.GapAcceptanceCalibrationModel,
        "load",
        classmethod(lambda cls, path: object()),
    )
    monkeypatch.setattr(
        benchmarking,
        "_estimate_target_only_step_ms_from_prompt_set",
        lambda **kwargs: (
            17.5,
            {
                "estimated_target_only_step_ms": 17.5,
                "aggregate_wall_time_ms": 35.0,
                "aggregate_generated_tokens": 2,
                "prompt_runs": {},
            },
        ),
    )

    def fake_build_examples(**kwargs):
        captured["target_only_step_ms"] = kwargs[
            "decode_config"
        ].proposal_cost_model_target_only_step_ms
        return [sample_example]

    monkeypatch.setattr(
        benchmarking,
        "build_learned_round_controller_total_length_examples",
        fake_build_examples,
    )

    def fake_fit_total_length(**kwargs):
        captured["target_mode"] = kwargs["target_mode"]
        return LearnedRoundControllerArtifact(
            artifact_type=LEARNED_ROUND_CONTROLLER_ARTIFACT_TYPE,
            model_type="linear",
            feature_names=list(LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES),
            feature_means=[0.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
            feature_stds=[1.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
            prediction_mode="candidate_utility_ms",
            threshold=None,
            target_mean=0.0,
            target_std=1.0,
            training_summary={
                "objective_type": "total_length_wall_clock_aligned",
                "target_mode": "wall_clock_aligned",
            },
            weights={
                "weight": [0.0 for _ in LEARNED_ROUND_CONTROLLER_TOTAL_LENGTH_FEATURE_NAMES],
                "bias": 0.0,
            },
        )

    monkeypatch.setattr(
        benchmarking,
        "fit_learned_round_controller_total_length",
        fake_fit_total_length,
    )
    monkeypatch.setattr(
        benchmarking,
        "_build_unique_json_output_path",
        lambda *, output_dir, filename_prefix, timestamp_text: (
            tmp_path / f"{filename_prefix}.json"
        ),
    )

    payload, _, _ = fit_transformers_learned_round_controller_config(
        config,
        warmup_runs=0,
        repeat_runs=1,
        total_length_target_mode="wall_clock_aligned",
        output_dir=tmp_path,
    )

    assert captured["target_only_step_ms"] == 17.5
    assert captured["target_mode"] == "wall_clock_aligned"
    assert payload["config"]["total_length_target_mode"] == "wall_clock_aligned"
    assert payload["config"]["collect_controller_training_timings"] is True
    assert payload["target_only_step_measurement"]["estimated_target_only_step_ms"] == 17.5
    assert payload["collection_summary"]["target_only_step_ms_for_fit"] == 17.5
    assert payload["collection_summary"]["target_only_step_ms_source"] == "measured_prompt_set"


def test_build_comparison_against_target_only_matches_existing_formula() -> None:
    target_only = BenchmarkRunResult(
        mode="target_only",
        generated_tokens=64,
        wall_time_sec=2.0,
        tokens_per_sec=32.0,
        target_model_calls=64,
        draft_model_calls=0,
        acceptance_rate=None,
        tokens_per_target_call=1.0,
        peak_gpu_memory_gb=1.0,
        generated_text_preview="target",
    )
    speculative = BenchmarkRunResult(
        mode="speculative",
        generated_tokens=64,
        wall_time_sec=1.6,
        tokens_per_sec=40.0,
        target_model_calls=32,
        draft_model_calls=48,
        acceptance_rate=0.9,
        tokens_per_target_call=2.0,
        peak_gpu_memory_gb=1.3,
        generated_text_preview="speculative",
    )

    comparison = _build_comparison_against_target_only(
        target_only=target_only,
        speculative=speculative,
    )

    assert comparison.speedup_vs_target_only == 1.25
    assert comparison.tokens_per_sec_ratio == 1.25
    assert comparison.target_call_reduction_ratio == 0.5
    assert comparison.extra_peak_gpu_memory_gb == pytest.approx(0.3)


def test_build_logit_gap_effect_vs_off_reports_saved_draft_and_added_target_calls() -> None:
    logit_gap_on = BenchmarkRunResult(
        mode="speculative",
        generated_tokens=64,
        wall_time_sec=1.7,
        tokens_per_sec=37.64705882352941,
        target_model_calls=29,
        draft_model_calls=41,
        acceptance_rate=0.91,
        tokens_per_target_call=2.2,
        peak_gpu_memory_gb=1.5,
        generated_text_preview="on",
    )
    logit_gap_off = BenchmarkRunResult(
        mode="speculative",
        generated_tokens=64,
        wall_time_sec=1.8,
        tokens_per_sec=35.55555555555556,
        target_model_calls=26,
        draft_model_calls=49,
        acceptance_rate=0.95,
        tokens_per_target_call=2.46,
        peak_gpu_memory_gb=1.5,
        generated_text_preview="off",
    )

    effect = _build_logit_gap_effect_vs_off(
        logit_gap_on=logit_gap_on,
        logit_gap_off=logit_gap_off,
    )

    assert effect["wall_time_sec_saved_by_logit_gap_on"] == 0.1
    assert effect["target_model_calls_added_by_logit_gap_on"] == 3
    assert effect["draft_model_calls_saved_by_logit_gap_on"] == 8
    assert effect["acceptance_rate_delta_logit_gap_on_vs_off"] == -0.04


def test_build_round_gating_effect_vs_off_reports_added_costs() -> None:
    after_correction_on = BenchmarkRunResult(
        mode="speculative",
        generated_tokens=64,
        wall_time_sec=2.2,
        tokens_per_sec=29.09,
        target_model_calls=32,
        draft_model_calls=53,
        acceptance_rate=0.79,
        tokens_per_target_call=2.0,
        peak_gpu_memory_gb=1.5,
        generated_text_preview="on",
    )
    after_correction_off = BenchmarkRunResult(
        mode="speculative",
        generated_tokens=64,
        wall_time_sec=1.9,
        tokens_per_sec=33.68,
        target_model_calls=26,
        draft_model_calls=49,
        acceptance_rate=0.82,
        tokens_per_target_call=2.46,
        peak_gpu_memory_gb=1.5,
        generated_text_preview="off",
    )

    effect = _build_round_gating_effect_vs_off(
        after_correction_on=after_correction_on,
        after_correction_off=after_correction_off,
    )

    assert effect["wall_time_sec_added_by_after_correction_on"] == 0.3
    assert effect["target_model_calls_added_by_after_correction_on"] == 6
    assert effect["draft_model_calls_added_by_after_correction_on"] == 4
    assert effect["acceptance_rate_delta_after_correction_on_vs_off"] == -0.03


def test_benchmark_transformers_logit_gap_compare_config_builds_three_way_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_logit_gap_threshold=1.0,
            proposal_logit_gap_start_step=1,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token_id) for token_id in token_ids)

    class FakeDecoder:
        def __init__(self, *args, decode_config, **kwargs) -> None:
            self.decode_config = decode_config

        def generate(self, prompt_ids, collect_traces=False):
            return _make_generation_result([5, 6, 7])

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "_write_benchmark_payload_with_prefix",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    def fake_run_interleaved(scenarios, *, warmup_runs, repeat_runs):
        assert [scenario.name for scenario in scenarios] == [
            "target_only",
            "speculative_logit_gap_on",
            "speculative_logit_gap_off",
        ]
        return InterleavedBenchmarkResult(
            scenarios={
                "target_only": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="target_only",
                        wall_time_sec=1.4,
                        tokens_per_sec=45.7,
                        target_model_calls=64,
                        draft_model_calls=0,
                        acceptance_rate=None,
                    )
                ),
                "speculative_logit_gap_on": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.7,
                        tokens_per_sec=37.6,
                        target_model_calls=29,
                        draft_model_calls=41,
                        acceptance_rate=0.91,
                    )
                ),
                "speculative_logit_gap_off": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.8,
                        tokens_per_sec=35.6,
                        target_model_calls=26,
                        draft_model_calls=49,
                        acceptance_rate=0.95,
                    )
                ),
            },
            first_results={
                "target_only": _make_generation_result([5, 6, 7]),
                "speculative_logit_gap_on": _make_generation_result([5, 6, 7]),
                "speculative_logit_gap_off": _make_generation_result([5, 6, 7]),
            },
            cycle_orders=[
                ["target_only", "speculative_logit_gap_on", "speculative_logit_gap_off"]
            ],
        )

    monkeypatch.setattr(benchmarking, "_run_interleaved_benchmark_scenarios", fake_run_interleaved)

    payload, output_path = benchmark_transformers_logit_gap_compare_config(
        config,
        warmup_runs=1,
        repeat_runs=2,
        output_dir=tmp_path,
    )

    assert payload["config"]["measurement_style"].endswith("logit_gap_compare")
    assert list(payload["speculative_by_variant"]) == ["logit_gap_on", "logit_gap_off"]
    assert (
        payload["variant_decode_configs"]["logit_gap_on"]["proposal_logit_gap_threshold"]
        == 1.0
    )
    assert (
        payload["variant_decode_configs"]["logit_gap_off"]["proposal_logit_gap_threshold"]
        is None
    )
    assert (
        payload["comparison_by_variant"]["logit_gap_on"]["target_call_reduction_ratio"]
        == 0.546875
    )
    assert payload["logit_gap_on_vs_off"]["draft_model_calls_saved_by_logit_gap_on"] == 8
    assert output_path == tmp_path / "benchmark_logit_gap_compare.json"


def test_benchmark_transformers_round_gating_compare_config_builds_three_way_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token_id) for token_id in token_ids)

    class FakeDecoder:
        def __init__(self, *args, decode_config, **kwargs) -> None:
            self.decode_config = decode_config

        def generate(self, prompt_ids, collect_traces=False):
            return _make_generation_result([5, 6, 7])

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "_write_benchmark_payload_with_prefix",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    def fake_run_interleaved(scenarios, *, warmup_runs, repeat_runs):
        assert [scenario.name for scenario in scenarios] == [
            "target_only",
            "speculative_after_correction_off",
            "speculative_after_correction_on",
        ]
        return InterleavedBenchmarkResult(
            scenarios={
                "target_only": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="target_only",
                        wall_time_sec=1.4,
                        tokens_per_sec=45.7,
                        target_model_calls=64,
                        draft_model_calls=0,
                        acceptance_rate=None,
                    )
                ),
                "speculative_after_correction_off": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.9,
                        tokens_per_sec=33.7,
                        target_model_calls=26,
                        draft_model_calls=49,
                        acceptance_rate=0.82,
                    )
                ),
                "speculative_after_correction_on": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=2.2,
                        tokens_per_sec=29.1,
                        target_model_calls=32,
                        draft_model_calls=53,
                        acceptance_rate=0.79,
                    )
                ),
            },
            first_results={
                "target_only": _make_generation_result([5, 6, 7]),
                "speculative_after_correction_off": _make_generation_result([5, 6, 7]),
                "speculative_after_correction_on": _make_generation_result([5, 6, 7]),
            },
            cycle_orders=[
                [
                    "target_only",
                    "speculative_after_correction_off",
                    "speculative_after_correction_on",
                ]
            ],
        )

    monkeypatch.setattr(benchmarking, "_run_interleaved_benchmark_scenarios", fake_run_interleaved)

    payload, output_path = benchmark_transformers_round_gating_compare_config(
        config,
        warmup_runs=1,
        repeat_runs=2,
        output_dir=tmp_path,
    )

    assert payload["config"]["measurement_style"].endswith("round_gating_compare")
    assert list(payload["speculative_by_variant"]) == [
        "after_correction_off",
        "after_correction_on",
    ]
    assert (
        payload["variant_decode_configs"]["after_correction_on"][
            "round_single_step_after_correction"
        ]
        is True
    )
    assert (
        payload["after_correction_on_vs_off"][
            "target_model_calls_added_by_after_correction_on"
        ]
        == 6
    )
    assert output_path == tmp_path / "benchmark_round_gating_compare.json"


def test_validate_proposal_policy_compare_configs_rejects_mismatched_prompt() -> None:
    heuristic = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_logit_gap_threshold=1.0,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )
    round_controller = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="A different prompt",
        seed=7,
    )

    with pytest.raises(ValueError, match="decode|prompt|shared settings"):
        _validate_proposal_policy_compare_configs(
            heuristic_config=heuristic,
            round_controller_config=round_controller,
        )


def test_benchmark_transformers_proposal_policy_compare_configs_builds_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    heuristic_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_logit_gap_threshold=1.0,
            proposal_logit_gap_start_step=1,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )
    round_controller_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token_id) for token_id in token_ids)

    class FakeDecoder:
        def __init__(self, *args, decode_config, **kwargs) -> None:
            self.decode_config = decode_config

        def generate(self, prompt_ids, collect_traces=False):
            return _make_generation_result([5, 6, 7])

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "_write_benchmark_payload_with_prefix",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    def fake_run_interleaved(scenarios, *, warmup_runs, repeat_runs):
        assert [scenario.name for scenario in scenarios] == [
            "target_only",
            "speculative_heuristic",
            "speculative_round_controller",
        ]
        return InterleavedBenchmarkResult(
            scenarios={
                "target_only": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="target_only",
                        wall_time_sec=1.5,
                        tokens_per_sec=42.7,
                        target_model_calls=64,
                        draft_model_calls=0,
                        acceptance_rate=None,
                    )
                ),
                "speculative_heuristic": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.8,
                        tokens_per_sec=35.6,
                        target_model_calls=29,
                        draft_model_calls=41,
                        acceptance_rate=0.90,
                    )
                ),
                "speculative_round_controller": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.7,
                        tokens_per_sec=37.6,
                        target_model_calls=27,
                        draft_model_calls=44,
                        acceptance_rate=0.88,
                    )
                ),
            },
            first_results={
                "target_only": _make_generation_result([5, 6, 7]),
                "speculative_heuristic": _make_generation_result([5, 6, 7]),
                "speculative_round_controller": _make_generation_result([5, 6, 7]),
            },
            cycle_orders=[
                [
                    "target_only",
                    "speculative_heuristic",
                    "speculative_round_controller",
                ]
            ],
        )

    monkeypatch.setattr(benchmarking, "_run_interleaved_benchmark_scenarios", fake_run_interleaved)

    payload, output_path = benchmark_transformers_proposal_policy_compare_configs(
        heuristic_config,
        round_controller_config,
        warmup_runs=1,
        repeat_runs=2,
        output_dir=tmp_path,
    )

    assert payload["config"]["measurement_style"].endswith("proposal_policy_compare")
    assert list(payload["speculative_by_variant"]) == ["heuristic", "round_controller"]
    assert (
        payload["variant_decode_configs"]["heuristic"]["proposal_logit_gap_threshold"]
        == 1.0
    )
    assert (
        payload["variant_decode_configs"]["round_controller"][
            "proposal_cost_model_controller"
        ]
        is True
    )
    assert (
        payload["variant_decode_configs"]["round_controller"][
            "proposal_cost_model_round_selection_mode"
        ]
        == "best_total_score"
    )
    assert (
        payload["round_controller_vs_heuristic"][
            "target_model_calls_saved_by_round_controller"
        ]
        == 2
    )
    assert payload["target_only_stats"]["run_count"] == 1
    assert "wall_time_median_sec" in payload["target_only_stats"]
    assert (
        payload["round_controller_vs_heuristic"][
            "paired_cycle_wall_time_delta_sec_round_controller_minus_heuristic_mean"
        ]
        == -0.1
    )
    assert output_path == tmp_path / "benchmark_proposal_policy_compare.json"


def test_benchmark_transformers_proposal_policy_prompt_set_compare_configs_builds_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    heuristic_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_logit_gap_threshold=1.0,
            proposal_logit_gap_start_step=1,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Heuristic prompt",
        seed=7,
    )
    gain_vs_stop_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Gain prompt",
        seed=7,
    )
    runtime_aligned_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_round_selection_mode="learned_total_length",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            proposal_cost_model_learned_controller_path="outputs/analysis/artifact.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Runtime prompt",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, text: str) -> list[int]:
            return [1, len(text)]

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token_id) for token_id in token_ids)

    class FakeDecoder:
        def __init__(self, *args, decode_config, **kwargs) -> None:
            self.decode_config = decode_config

        def generate(self, prompt_ids, collect_traces=False):
            return _make_generation_result([5, 6, 7])

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "_write_benchmark_payload_with_prefix",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    prompt_call_index = {"value": 0}

    def fake_run_interleaved(scenarios, *, warmup_runs, repeat_runs):
        prompt_call_index["value"] += 1
        prompt_index = prompt_call_index["value"]
        expected_names = [
            "target_only",
            "speculative_heuristic",
            "speculative_gain_vs_stop",
            "speculative_runtime_aligned",
        ]
        assert [scenario.name for scenario in scenarios] == expected_names
        return InterleavedBenchmarkResult(
            scenarios={
                "target_only": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="target_only",
                        wall_time_sec=1.50 + 0.10 * prompt_index,
                        tokens_per_sec=42.0 - prompt_index,
                        target_model_calls=64,
                        draft_model_calls=0,
                        acceptance_rate=None,
                    )
                ),
                "speculative_heuristic": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.80 + 0.05 * prompt_index,
                        tokens_per_sec=35.0 - prompt_index,
                        target_model_calls=29,
                        draft_model_calls=41,
                        acceptance_rate=0.90,
                    )
                ),
                "speculative_gain_vs_stop": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.76 + 0.04 * prompt_index,
                        tokens_per_sec=36.0 - prompt_index,
                        target_model_calls=28,
                        draft_model_calls=42,
                        acceptance_rate=0.89,
                    )
                ),
                "speculative_runtime_aligned": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.68 + 0.03 * prompt_index,
                        tokens_per_sec=38.0 - prompt_index,
                        target_model_calls=27,
                        draft_model_calls=40,
                        acceptance_rate=0.88,
                    )
                ),
            },
            first_results={
                "target_only": _make_generation_result([5, 6, 7]),
                "speculative_heuristic": _make_generation_result([5, 6, 7]),
                "speculative_gain_vs_stop": _make_generation_result([5, 6, 7]),
                "speculative_runtime_aligned": _make_generation_result([5, 6, 7]),
            },
            cycle_orders=[expected_names],
        )

    monkeypatch.setattr(benchmarking, "_run_interleaved_benchmark_scenarios", fake_run_interleaved)

    payload, output_path = (
        benchmark_transformers_proposal_policy_prompt_set_compare_configs(
            heuristic_config,
            {
                "gain_vs_stop": gain_vs_stop_config,
                "runtime_aligned": runtime_aligned_config,
            },
            prompts=[
                "Prompt one",
                "Prompt two",
            ],
            warmup_runs=1,
            repeat_runs=1,
            output_dir=tmp_path,
        )
    )

    assert payload["config"]["measurement_style"].endswith(
        "proposal_policy_prompt_set_compare"
    )
    assert payload["config"]["prompt_count"] == 2
    assert list(payload["speculative_by_variant"]) == [
        "heuristic",
        "gain_vs_stop",
        "runtime_aligned",
    ]
    assert payload["target_only_stats"]["run_count"] == 2
    runtime_aligned_correctness = payload["correctness_by_variant"]["runtime_aligned"]
    assert runtime_aligned_correctness["reference_kernel"] == "exact_full_forward"
    assert runtime_aligned_correctness["prompt_count"] == 2
    assert runtime_aligned_correctness["all_prompts_full_text_match"]
    assert (
        runtime_aligned_correctness["by_reference_kernel"]["exact_full_forward"][
            "all_prompts_full_text_match"
        ]
    )
    assert (
        runtime_aligned_correctness["by_reference_kernel"]["incremental_cached"][
            "all_prompts_full_text_match"
        ]
    )
    assert (
        payload["prompt_runs"]["prompt_1"]["correctness_by_variant"]["runtime_aligned"][
            "by_reference_kernel"
        ]["exact_full_forward"]["full_text_match"]
    )
    assert (
        payload["effect_vs_heuristic_by_variant"]["runtime_aligned"][
            "wall_time_sec_saved_by_round_controller"
        ]
        > 0.0
    )
    assert payload["best_variant_by_wall_time_sec"]["variant_name"] == "runtime_aligned"
    assert list(payload["prompt_runs"]) == ["prompt_1", "prompt_2"]
    assert payload["prompt_runs"]["prompt_1"]["measurement_cycles"][0] == [
        "target_only",
        "speculative_heuristic",
        "speculative_gain_vs_stop",
        "speculative_runtime_aligned",
    ]
    assert output_path == tmp_path / "benchmark_proposal_policy_prompt_set_compare.json"


def test_benchmark_transformers_proposal_policy_joint_search_configs_builds_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    heuristic_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_logit_gap_threshold=1.0,
            proposal_logit_gap_start_step=1,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )
    round_controller_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=40.0,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token_id) for token_id in token_ids)

    class FakeDecoder:
        def __init__(self, *args, decode_config, **kwargs) -> None:
            self.decode_config = decode_config

        def generate(self, prompt_ids, collect_traces=False):
            return _make_generation_result([5, 6, 7])

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "_write_benchmark_payload_with_prefix",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    def fake_run_interleaved(scenarios, *, warmup_runs, repeat_runs):
        expected_names = [
            "target_only",
            "speculative_heuristic",
            "speculative_fv_40__schedule_1",
            "speculative_fv_45__schedule_1",
            "speculative_fv_40__schedule_2",
            "speculative_fv_45__schedule_2",
        ]
        assert [scenario.name for scenario in scenarios] == expected_names
        return InterleavedBenchmarkResult(
            scenarios={
                "target_only": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="target_only",
                        wall_time_sec=1.50,
                        tokens_per_sec=42.7,
                        target_model_calls=64,
                        draft_model_calls=0,
                        acceptance_rate=None,
                    )
                ),
                "speculative_heuristic": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.70,
                        tokens_per_sec=37.0,
                        target_model_calls=29,
                        draft_model_calls=41,
                        acceptance_rate=0.90,
                    )
                ),
                "speculative_fv_40__schedule_1": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.68,
                        tokens_per_sec=38.0,
                        target_model_calls=28,
                        draft_model_calls=42,
                        acceptance_rate=0.89,
                    )
                ),
                "speculative_fv_45__schedule_1": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.74,
                        tokens_per_sec=36.0,
                        target_model_calls=27,
                        draft_model_calls=44,
                        acceptance_rate=0.87,
                    )
                ),
                "speculative_fv_40__schedule_2": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.66,
                        tokens_per_sec=38.5,
                        target_model_calls=30,
                        draft_model_calls=40,
                        acceptance_rate=0.85,
                    )
                ),
                "speculative_fv_45__schedule_2": _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.72,
                        tokens_per_sec=36.8,
                        target_model_calls=29,
                        draft_model_calls=43,
                        acceptance_rate=0.86,
                    )
                ),
            },
            first_results={
                "target_only": _make_generation_result([5, 6, 7]),
                "speculative_heuristic": _make_generation_result([5, 6, 7]),
                "speculative_fv_40__schedule_1": _make_generation_result([5, 6, 7]),
                "speculative_fv_45__schedule_1": _make_generation_result([5, 6, 7]),
                "speculative_fv_40__schedule_2": _make_generation_result([5, 6, 7]),
                "speculative_fv_45__schedule_2": _make_generation_result([5, 6, 7]),
            },
            cycle_orders=[expected_names],
        )

    monkeypatch.setattr(benchmarking, "_run_interleaved_benchmark_scenarios", fake_run_interleaved)

    payload, output_path = benchmark_transformers_proposal_policy_joint_search_configs(
        heuristic_config,
        round_controller_config,
        future_token_value_ms_values=[40.0, 45.0],
        verify_cost_schedules_ms_by_proposal_length=[
            [18.4, 24.0],
            [17.0, 22.0],
        ],
        warmup_runs=1,
        repeat_runs=2,
        output_dir=tmp_path,
    )

    assert payload["config"]["measurement_style"].endswith("proposal_policy_joint_search")
    assert payload["config"]["joint_variant_count"] == 4
    assert payload["best_variant_by_wall_time_sec"]["variant_name"] == "fv_40__schedule_2"
    assert (
        payload["joint_variants"]["fv_40__schedule_1"]["decode_config"][
            "proposal_cost_model_future_token_value_ms"
        ]
        == 40.0
    )
    assert (
        payload["joint_variants"]["fv_40__schedule_2"][
            "proposal_cost_model_target_verify_ms_by_proposal_length"
        ]
        == [17.0, 22.0]
    )
    assert (
        payload["joint_variants"]["fv_40__schedule_2"]["effect_vs_heuristic"][
            "wall_time_sec_saved_by_round_controller"
        ]
        == 0.04
    )
    assert payload["heuristic_stats"]["run_count"] == 1
    assert "wall_time_median_sec" in payload["heuristic_stats"]
    assert payload["ranked_variants_by_wall_time_sec"][0]["rank_by_wall_time_sec"] == 1
    assert output_path == tmp_path / "benchmark_proposal_policy_joint_search.json"


def test_benchmark_transformers_draft_layer_sweep_config_builds_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.benchmarking as benchmarking

    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(
            gamma=2,
            max_new_tokens=16,
            target_verify_mode="cached_batched",
        ),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    class FakeAdapter:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(str(token_id) for token_id in token_ids)

    class FakeDecoder:
        def __init__(self, draft, target, *args, **kwargs) -> None:
            self.variant_name = getattr(draft, "name", "draft")

        def generate(self, prompt_ids, collect_traces=False):
            return _make_generation_result([5, 6, 7])

    monkeypatch.setattr(
        benchmarking.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter(model_config.model_name)),
    )
    monkeypatch.setattr(benchmarking, "SpeculativeDecoder", FakeDecoder)
    monkeypatch.setattr(benchmarking, "_release_models", lambda *args: None)
    monkeypatch.setattr(
        benchmarking,
        "_write_benchmark_payload_with_prefix",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    scripted = iter(
        [
            (
                _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="target_only",
                        wall_time_sec=1.4,
                        tokens_per_sec=45.7,
                        target_model_calls=64,
                        draft_model_calls=0,
                        acceptance_rate=None,
                    )
                ),
                _make_generation_result([5, 6, 7]),
            ),
            (
                _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.9,
                        tokens_per_sec=33.7,
                        target_model_calls=26,
                        draft_model_calls=49,
                        acceptance_rate=0.82,
                    )
                ),
                _make_generation_result([5, 6, 7]),
            ),
            (
                _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.8,
                        tokens_per_sec=35.6,
                        target_model_calls=28,
                        draft_model_calls=44,
                        acceptance_rate=0.8,
                    )
                ),
                _make_generation_result([5, 6, 7]),
            ),
            (
                _make_benchmark_scenario(
                    _make_benchmark_run(
                        mode="speculative",
                        wall_time_sec=1.7,
                        tokens_per_sec=37.6,
                        target_model_calls=29,
                        draft_model_calls=41,
                        acceptance_rate=0.78,
                    )
                ),
                _make_generation_result([5, 6, 7]),
            ),
        ]
    )

    monkeypatch.setattr(
        benchmarking,
        "_run_benchmark_scenario_with_first_result",
        lambda **kwargs: next(scripted),
    )

    payload, output_path = benchmark_transformers_draft_layer_sweep_config(
        config,
        max_decoder_layers=[16, 8],
        round_single_step_after_correction=True,
        warmup_runs=1,
        repeat_runs=2,
        output_dir=tmp_path,
    )

    assert payload["config"]["measurement_style"].endswith("draft_layer_sweep")
    assert payload["config"]["round_single_step_after_correction"] is True
    assert list(payload["variant_draft_model_configs"]) == [
        "base_draft",
        "layers_16",
        "layers_8",
    ]
    assert payload["variant_draft_model_configs"]["layers_16"]["max_decoder_layers"] == 16
    assert payload["comparison_by_variant"]["layers_8"]["target_call_reduction_ratio"] == (
        pytest.approx(1.0 - 29 / 64)
    )
    assert output_path == tmp_path / "benchmark_draft_layer_sweep.json"


def test_build_unique_json_output_path_appends_suffix_after_collision(tmp_path) -> None:
    first = _build_unique_json_output_path(
        output_dir=tmp_path,
        filename_prefix="benchmark",
        timestamp_text="20260322_090000",
    )
    first.write_text("{}", encoding="utf-8")

    second = _build_unique_json_output_path(
        output_dir=tmp_path,
        filename_prefix="benchmark",
        timestamp_text="20260322_090000",
    )

    assert first.name == "benchmark_20260322_090000.json"
    assert second.name == "benchmark_20260322_090000_1.json"


def _make_benchmark_run(
    *,
    mode: str,
    wall_time_sec: float,
    tokens_per_sec: float,
    target_model_calls: int,
    draft_model_calls: int,
    acceptance_rate: float | None,
) -> BenchmarkRunResult:
    return BenchmarkRunResult(
        mode=mode,
        generated_tokens=64,
        wall_time_sec=wall_time_sec,
        tokens_per_sec=tokens_per_sec,
        target_model_calls=target_model_calls,
        draft_model_calls=draft_model_calls,
        acceptance_rate=acceptance_rate,
        tokens_per_target_call=1.0,
        peak_gpu_memory_gb=1.5,
        generated_text_preview=mode,
    )


def _make_benchmark_scenario(run: BenchmarkRunResult) -> BenchmarkScenario:
    return BenchmarkScenario(
        summary=run,
        runs=[run],
        wall_time_std_sec=0.0,
        tokens_per_sec_std=0.0,
        model_load_sec=0.0,
    )


def _make_generation_result(generated_token_ids: list[int]) -> GenerationResult:
    return GenerationResult(
        prompt_token_ids=[1, 2, 3, 4],
        generated_token_ids=generated_token_ids,
        full_token_ids=[1, 2, 3, 4, *generated_token_ids],
        text=" ".join(str(token_id) for token_id in generated_token_ids),
        round_traces=[],
        metrics=DecodingMetrics(
            draft_model_calls=0,
            target_model_calls=0,
            drafted_tokens=0,
            accepted_tokens=0,
            corrected_tokens=0,
            extra_target_tokens=0,
            emitted_tokens=len(generated_token_ids),
            stopped_by_eos=False,
        ),
    )
