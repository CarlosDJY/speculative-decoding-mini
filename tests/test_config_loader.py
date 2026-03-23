from pathlib import Path

import pytest

from specdec.config import DecodeConfig, HFModelConfig, load_transformers_run_config


def test_load_transformers_run_config_reads_qwen_style_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: Qwen/Qwen3.5-0.8B-Base",
                "  device_map: auto",
                "  torch_dtype: bfloat16",
                "  local_files_only: true",
                "target_model:",
                "  model_name: Qwen/Qwen3.5-2B-Base",
                "  device_map: auto",
                "  torch_dtype: bfloat16",
                "  local_files_only: true",
                "decode:",
                "  gamma: 4",
                "  max_new_tokens: 64",
                "  stop_on_eos: true",
                "  target_verify_mode: cached_batched",
                "sampling:",
                "  strategy: greedy",
                "  temperature: 1.0",
                'prompt: "Speculative decoding is"',
                "seed: 7",
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.runtime == "transformers"
    assert config.draft_model.model_name == "Qwen/Qwen3.5-0.8B-Base"
    assert config.draft_model.local_files_only is True
    assert config.target_model.model_name == "Qwen/Qwen3.5-2B-Base"
    assert config.target_model.local_files_only is True
    assert config.decode.gamma == 4
    assert config.decode.target_verify_mode == "cached_batched"
    assert config.sampling.strategy == "greedy"
    assert config.prompt == "Speculative decoding is"
    assert config.seed == 7


def test_load_transformers_run_config_rejects_vllm_runtime(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: vllm",
                "prompt: test",
                "draft_model:",
                "  model_name: draft",
                "target_model:",
                "  model_name: target",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="runtime: transformers"):
        load_transformers_run_config(config_path)


def test_load_transformers_run_config_reads_static_cache_and_compile_fields(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "  cache_implementation: static",
                "  max_cache_len: 512",
                "  compile_enabled: true",
                "  compile_fullgraph: false",
                "  compile_dynamic: null",
                "  compile_backend: inductor",
                "  compile_mode: reduce-overhead",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.draft_model.cache_implementation == "static"
    assert config.draft_model.max_cache_len == 512
    assert config.draft_model.compile_enabled is True
    assert config.draft_model.compile_fullgraph is False
    assert config.draft_model.compile_dynamic is None
    assert config.draft_model.compile_backend == "inductor"
    assert config.draft_model.compile_mode == "reduce-overhead"
    assert config.target_model.cache_implementation == "dynamic"
    assert config.target_model.compile_enabled is False


def test_load_transformers_run_config_reads_adaptive_gamma_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  adaptive_gamma_min: 1",
                "  adaptive_gamma_max: 4",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.gamma == 2
    assert config.decode.adaptive_gamma_min == 1
    assert config.decode.adaptive_gamma_max == 4


def test_load_transformers_run_config_reads_proposal_logit_gap_controls(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  proposal_logit_gap_threshold: 0.25",
                "  proposal_logit_gap_start_step: 2",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.proposal_logit_gap_threshold == 0.25
    assert config.decode.proposal_logit_gap_start_step == 2


def test_load_transformers_run_config_reads_proposal_cost_model_controls(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  proposal_cost_model_controller: true",
                "  proposal_cost_model_draft_append_ms: 27.4",
                "  proposal_cost_model_future_token_value_ms: 50.9",
                "  proposal_cost_model_gap_logit_midpoint: 1.25",
                "  proposal_cost_model_gap_logit_scale: 1.5",
                "  proposal_cost_model_observed_quality_weight: 0.75",
                "  proposal_cost_model_margin_ms: 2.0",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.proposal_cost_model_controller is True
    assert config.decode.proposal_cost_model_draft_append_ms == 27.4
    assert config.decode.proposal_cost_model_future_token_value_ms == 50.9
    assert config.decode.proposal_cost_model_gap_logit_midpoint == 1.25
    assert config.decode.proposal_cost_model_gap_logit_scale == 1.5
    assert config.decode.proposal_cost_model_observed_quality_weight == 0.75
    assert config.decode.proposal_cost_model_margin_ms == 2.0


def test_load_transformers_run_config_reads_round_cost_model_verify_schedule(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  proposal_cost_model_controller: true",
                "  proposal_cost_model_mode: round",
                "  proposal_cost_model_draft_append_ms: 27.4",
                "  proposal_cost_model_future_token_value_ms: 50.9",
                "  proposal_cost_model_target_verify_ms_by_proposal_length: [18.4, 24.0]",
                "  proposal_cost_model_acceptance_calibration_path: outputs/analysis/demo.json",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.proposal_cost_model_mode == "round"
    assert config.decode.proposal_cost_model_target_verify_ms_by_proposal_length == [
        18.4,
        24.0,
    ]


def test_load_transformers_run_config_reads_round_cost_model_selection_controls(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  proposal_cost_model_controller: true",
                "  proposal_cost_model_mode: round",
                "  proposal_cost_model_draft_append_ms: 27.4",
                "  proposal_cost_model_future_token_value_ms: 50.9",
                "  proposal_cost_model_target_verify_ms_by_proposal_length: [18.4, 24.0]",
                "  proposal_cost_model_acceptance_calibration_path: outputs/analysis/demo.json",
                "  proposal_cost_model_round_selection_mode: greedy_marginal",
                "  proposal_cost_model_after_full_accept_logit_gap_threshold: 1.0",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.proposal_cost_model_round_selection_mode == "greedy_marginal"
    assert config.decode.proposal_cost_model_after_full_accept_logit_gap_threshold == 1.0


def test_load_transformers_run_config_reads_learned_round_controller_path(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  proposal_cost_model_controller: true",
                "  proposal_cost_model_mode: round",
                "  proposal_cost_model_round_selection_mode: learned_total_length",
                "  proposal_cost_model_draft_append_ms: 27.4",
                "  proposal_cost_model_future_token_value_ms: 50.9",
                "  proposal_cost_model_target_verify_ms_by_proposal_length: [18.4, 24.0]",
                "  proposal_cost_model_acceptance_calibration_path: outputs/analysis/demo.json",
                "  proposal_cost_model_learned_controller_path: outputs/analysis/learned.json",
                "  proposal_cost_model_round_start_target_only_gate: true",
                "  proposal_cost_model_target_only_step_ms: 19.5",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.proposal_cost_model_round_selection_mode == "learned_total_length"
    assert (
        config.decode.proposal_cost_model_learned_controller_path
        == "outputs/analysis/learned.json"
    )
    assert config.decode.proposal_cost_model_round_start_target_only_gate is True
    assert config.decode.proposal_cost_model_target_only_step_ms == 19.5


@pytest.mark.parametrize("round_selection_mode", ["learned_binary", "learned_total_length"])
def test_decode_config_rejects_learned_round_controller_without_artifact_path(
    round_selection_mode: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_learned_controller_path",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_round_selection_mode=round_selection_mode,
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
        )


def test_decode_config_rejects_round_start_target_only_gate_without_controller() -> None:
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_round_start_target_only_gate requires "
        "proposal_cost_model_controller",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_round_start_target_only_gate=True,
        )


def test_decode_config_rejects_round_start_target_only_gate_without_round_mode() -> None:
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_round_start_target_only_gate requires "
        "proposal_cost_model_mode='round'",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_round_start_target_only_gate=True,
        )


def test_decode_config_rejects_round_start_target_only_gate_on_non_total_length_mode() -> None:
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_round_start_target_only_gate currently requires",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_round_selection_mode="learned_binary",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_target_verify_ms_by_proposal_length=[18.4, 24.0],
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
            proposal_cost_model_learned_controller_path="outputs/analysis/learned.json",
            proposal_cost_model_round_start_target_only_gate=True,
        )


def test_load_transformers_run_config_reads_round_single_step_controls(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  round_single_step_after_correction: true",
                "  round_single_step_logit_gap_threshold: 0.75",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.round_single_step_after_correction is True
    assert config.decode.round_single_step_logit_gap_threshold == 0.75


def test_load_transformers_run_config_reads_zero_accept_cooldown_controls(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  round_single_step_after_zero_accept_rounds: 2",
                "  round_single_step_cooldown_rounds: 3",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.round_single_step_after_zero_accept_rounds == 2
    assert config.decode.round_single_step_cooldown_rounds == 3


def test_load_transformers_run_config_reads_low_accept_cooldown_controls(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "decode:",
                "  gamma: 2",
                "  round_single_step_after_low_accept_rounds: 2",
                "  round_single_step_low_accept_max_accepted_tokens: 1",
                "  round_single_step_cooldown_rounds: 3",
                "  max_new_tokens: 64",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.decode.round_single_step_after_low_accept_rounds == 2
    assert config.decode.round_single_step_low_accept_max_accepted_tokens == 1
    assert config.decode.round_single_step_cooldown_rounds == 3


def test_load_transformers_run_config_reads_null_compile_mode(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "  cache_implementation: static",
                "  compile_enabled: true",
                "  compile_backend: cudagraphs",
                "  compile_mode: null",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.draft_model.compile_backend == "cudagraphs"
    assert config.draft_model.compile_mode is None


def test_load_transformers_run_config_reads_draft_runtime_shaping_fields(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "runtime: transformers",
                "draft_model:",
                "  model_name: HuggingFaceTB/SmolLM2-135M",
                "  quantization: bitsandbytes_8bit",
                "  max_decoder_layers: 8",
                "target_model:",
                "  model_name: HuggingFaceTB/SmolLM2-1.7B",
                "sampling:",
                "  strategy: greedy",
                'prompt: "Speculative decoding is"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_transformers_run_config(config_path)

    assert config.draft_model.quantization == "bitsandbytes_8bit"
    assert config.draft_model.max_decoder_layers == 8


def test_hf_model_config_rejects_compile_without_static_cache() -> None:
    with pytest.raises(ValueError, match="cache_implementation='static'"):
        HFModelConfig(
            model_name="demo",
            cache_implementation="dynamic",
            compile_enabled=True,
        )


def test_hf_model_config_rejects_compile_with_quantization() -> None:
    with pytest.raises(ValueError, match="compile_enabled with quantization"):
        HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            quantization="bitsandbytes_8bit",
        )


def test_hf_model_config_rejects_invalid_quantization_mode() -> None:
    with pytest.raises(ValueError, match="quantization must be one of"):
        HFModelConfig(model_name="demo", quantization="nope")  # type: ignore[arg-type]


def test_hf_model_config_rejects_invalid_max_decoder_layers() -> None:
    with pytest.raises(ValueError, match="max_decoder_layers must be > 0"):
        HFModelConfig(model_name="demo", max_decoder_layers=0)


def test_decode_config_rejects_partial_adaptive_gamma_bounds() -> None:
    with pytest.raises(ValueError, match="both be set"):
        DecodeConfig(gamma=2, adaptive_gamma_min=1)


def test_decode_config_rejects_gamma_outside_adaptive_bounds() -> None:
    with pytest.raises(ValueError, match="gamma must lie within"):
        DecodeConfig(
            gamma=5,
            adaptive_gamma_min=1,
            adaptive_gamma_max=4,
        )


def test_decode_config_rejects_invalid_proposal_logit_gap_threshold() -> None:
    with pytest.raises(ValueError, match="proposal_logit_gap_threshold"):
        DecodeConfig(gamma=2, proposal_logit_gap_threshold=0.0)


def test_decode_config_rejects_invalid_proposal_logit_gap_start_step() -> None:
    with pytest.raises(ValueError, match="proposal_logit_gap_start_step"):
        DecodeConfig(gamma=2, proposal_logit_gap_start_step=0)


def test_decode_config_rejects_invalid_round_selection_mode() -> None:
    with pytest.raises(ValueError, match="proposal_cost_model_round_selection_mode"):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_round_selection_mode="bad_mode",
        )


def test_decode_config_rejects_cost_model_with_logit_gap_threshold() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        DecodeConfig(
            gamma=2,
            proposal_logit_gap_threshold=1.0,
            proposal_cost_model_controller=True,
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
        )


def test_decode_config_rejects_cost_model_without_required_costs() -> None:
    with pytest.raises(ValueError, match="proposal_cost_model_draft_append_ms"):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_future_token_value_ms=50.9,
        )
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_future_token_value_ms",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_draft_append_ms=27.4,
        )


def test_decode_config_rejects_invalid_cost_model_parameters() -> None:
    with pytest.raises(ValueError, match="proposal_cost_model_draft_append_ms"):
        DecodeConfig(gamma=2, proposal_cost_model_draft_append_ms=0.0)
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_future_token_value_ms",
    ):
        DecodeConfig(gamma=2, proposal_cost_model_future_token_value_ms=0.0)
    with pytest.raises(ValueError, match="proposal_cost_model_gap_logit_scale"):
        DecodeConfig(gamma=2, proposal_cost_model_gap_logit_scale=0.0)
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_observed_quality_weight",
    ):
        DecodeConfig(gamma=2, proposal_cost_model_observed_quality_weight=-0.1)
    with pytest.raises(ValueError, match="proposal_cost_model_margin_ms"):
        DecodeConfig(gamma=2, proposal_cost_model_margin_ms=-0.1)
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_after_full_accept_logit_gap_threshold",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_after_full_accept_logit_gap_threshold=0.0,
        )


def test_decode_config_rejects_empty_round_cost_model_verify_schedule() -> None:
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_target_verify_ms_by_proposal_length",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_target_verify_ms_by_proposal_length=[],
        )


def test_decode_config_rejects_round_cost_model_without_any_verify_cost_input() -> None:
    with pytest.raises(
        ValueError,
        match="proposal_cost_model_target_verify_ms or "
        "proposal_cost_model_target_verify_ms_by_proposal_length",
    ):
        DecodeConfig(
            gamma=2,
            proposal_cost_model_controller=True,
            proposal_cost_model_mode="round",
            proposal_cost_model_draft_append_ms=27.4,
            proposal_cost_model_future_token_value_ms=50.9,
            proposal_cost_model_acceptance_calibration_path="outputs/analysis/demo.json",
        )


def test_decode_config_rejects_invalid_round_single_step_logit_gap_threshold() -> None:
    with pytest.raises(ValueError, match="round_single_step_logit_gap_threshold"):
        DecodeConfig(gamma=2, round_single_step_logit_gap_threshold=0.0)


def test_decode_config_rejects_invalid_zero_accept_round_threshold() -> None:
    with pytest.raises(ValueError, match="round_single_step_after_zero_accept_rounds"):
        DecodeConfig(gamma=2, round_single_step_after_zero_accept_rounds=0)


def test_decode_config_rejects_invalid_zero_accept_cooldown_rounds() -> None:
    with pytest.raises(ValueError, match="round_single_step_cooldown_rounds"):
        DecodeConfig(gamma=2, round_single_step_cooldown_rounds=0)


def test_decode_config_rejects_invalid_low_accept_round_threshold() -> None:
    with pytest.raises(ValueError, match="round_single_step_after_low_accept_rounds"):
        DecodeConfig(gamma=2, round_single_step_after_low_accept_rounds=0)


def test_decode_config_rejects_invalid_low_accept_token_threshold() -> None:
    with pytest.raises(
        ValueError,
        match="round_single_step_low_accept_max_accepted_tokens",
    ):
        DecodeConfig(gamma=2, round_single_step_low_accept_max_accepted_tokens=-1)
