from __future__ import annotations

import gc
import json
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch

from .acceptance import (
    GapAcceptanceCalibrationBuilder,
    GapAcceptanceCalibrationModel,
    resolve_draft_layer_variant_label,
)
from .adapters.hf import HFModelAdapter
from .autoregressive import (
    generate_autoregressive_exact_result,
    generate_autoregressive_incremental_result,
    generate_autoregressive_result,
    resolve_target_only_reference_kernel,
)
from .config import DecodeConfig, HFModelConfig, TransformersRunConfig
from .decoder import SpeculativeDecoder
from .learned_controller import (
    LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT,
    LearnedRoundControllerModelType,
    LearnedRoundControllerTotalLengthTargetMode,
    LearnedRoundControllerTotalLengthTrainingStyle,
    build_learned_round_controller_dataset_payload,
    build_learned_round_controller_examples,
    build_learned_round_controller_total_length_dataset_payload,
    build_learned_round_controller_total_length_examples,
    fit_learned_round_controller,
    fit_learned_round_controller_total_length,
)
from .probing import probe_hf_session_forward_breakdown
from .profiling import profiling_session
from .schemas import (
    BenchmarkComparison,
    BenchmarkCorrectness,
    BenchmarkCorrectnessReport,
    BenchmarkReport,
    BenchmarkRunResult,
    GenerationResult,
)

ProfileMode = Literal["target_only", "speculative", "both"]
CorrectnessReferenceKernel = Literal["exact_full_forward", "incremental_cached"]
CORRECTNESS_REFERENCE_KERNELS: tuple[CorrectnessReferenceKernel, ...] = (
    "exact_full_forward",
    "incremental_cached",
)


@dataclass(frozen=True)
class BenchmarkScenario:
    summary: BenchmarkRunResult
    runs: list[BenchmarkRunResult]
    wall_time_std_sec: float
    tokens_per_sec_std: float
    model_load_sec: float


@dataclass(frozen=True)
class BenchmarkScenarioDefinition:
    name: str
    mode: str
    run_once: Callable[[], GenerationResult]


@dataclass(frozen=True)
class InterleavedBenchmarkResult:
    scenarios: dict[str, BenchmarkScenario]
    first_results: dict[str, GenerationResult]
    cycle_orders: list[list[str]]


@dataclass(frozen=True)
class ProposalPolicyJointSearchVariantSpec:
    name: str
    future_token_value_ms: float
    verify_cost_schedule_index: int
    verify_cost_schedule_ms_by_proposal_length: tuple[float, ...]


def _shared_generation_config_payload(config: TransformersRunConfig) -> dict[str, object]:
    return {
        "max_new_tokens": config.decode.max_new_tokens,
        "adaptive_gamma_min": config.decode.adaptive_gamma_min,
        "adaptive_gamma_max": config.decode.adaptive_gamma_max,
        "proposal_logit_gap_threshold": config.decode.proposal_logit_gap_threshold,
        "proposal_logit_gap_start_step": config.decode.proposal_logit_gap_start_step,
        "proposal_cost_model_controller": config.decode.proposal_cost_model_controller,
        "proposal_cost_model_mode": config.decode.proposal_cost_model_mode,
        "proposal_cost_model_round_selection_mode": (
            config.decode.proposal_cost_model_round_selection_mode
        ),
        "proposal_cost_model_draft_append_ms": (
            config.decode.proposal_cost_model_draft_append_ms
        ),
        "proposal_cost_model_future_token_value_ms": (
            config.decode.proposal_cost_model_future_token_value_ms
        ),
        "proposal_cost_model_target_verify_ms": (
            config.decode.proposal_cost_model_target_verify_ms
        ),
        "proposal_cost_model_target_verify_ms_by_proposal_length": (
            config.decode.proposal_cost_model_target_verify_ms_by_proposal_length
        ),
        "proposal_cost_model_acceptance_calibration_path": (
            config.decode.proposal_cost_model_acceptance_calibration_path
        ),
        "proposal_cost_model_learned_controller_path": (
            config.decode.proposal_cost_model_learned_controller_path
        ),
        "proposal_cost_model_after_full_accept_logit_gap_threshold": (
            config.decode.proposal_cost_model_after_full_accept_logit_gap_threshold
        ),
        "proposal_cost_model_gap_logit_midpoint": (
            config.decode.proposal_cost_model_gap_logit_midpoint
        ),
        "proposal_cost_model_gap_logit_scale": (
            config.decode.proposal_cost_model_gap_logit_scale
        ),
        "proposal_cost_model_observed_quality_weight": (
            config.decode.proposal_cost_model_observed_quality_weight
        ),
        "proposal_cost_model_margin_ms": config.decode.proposal_cost_model_margin_ms,
        "proposal_cost_model_round_start_target_only_gate": (
            config.decode.proposal_cost_model_round_start_target_only_gate
        ),
        "proposal_cost_model_target_only_step_ms": (
            config.decode.proposal_cost_model_target_only_step_ms
        ),
        "round_single_step_after_correction": (
            config.decode.round_single_step_after_correction
        ),
        "round_single_step_logit_gap_threshold": (
            config.decode.round_single_step_logit_gap_threshold
        ),
        "round_single_step_after_zero_accept_rounds": (
            config.decode.round_single_step_after_zero_accept_rounds
        ),
        "round_single_step_after_low_accept_rounds": (
            config.decode.round_single_step_after_low_accept_rounds
        ),
        "round_single_step_low_accept_max_accepted_tokens": (
            config.decode.round_single_step_low_accept_max_accepted_tokens
        ),
        "round_single_step_cooldown_rounds": (
            config.decode.round_single_step_cooldown_rounds
        ),
        "target_verify_mode": config.decode.target_verify_mode,
        "draft_cuda_graph_decode": config.draft_model.cuda_graph_decode,
        "draft_max_cache_len": config.draft_model.max_cache_len,
        "target_cuda_graph_decode": config.target_model.cuda_graph_decode,
        "target_max_cache_len": config.target_model.max_cache_len,
        "sampling_strategy": config.sampling.strategy,
        "temperature": config.sampling.temperature,
        "seed": config.seed,
    }


def _heuristic_decode_config_payload(decode_config: DecodeConfig) -> dict[str, object]:
    return {
        "proposal_logit_gap_threshold": decode_config.proposal_logit_gap_threshold,
        "proposal_logit_gap_start_step": decode_config.proposal_logit_gap_start_step,
        "proposal_cost_model_controller": decode_config.proposal_cost_model_controller,
    }


def _round_controller_decode_config_payload(decode_config: DecodeConfig) -> dict[str, object]:
    return {
        "proposal_cost_model_controller": decode_config.proposal_cost_model_controller,
        "proposal_cost_model_mode": decode_config.proposal_cost_model_mode,
        "proposal_cost_model_round_selection_mode": (
            decode_config.proposal_cost_model_round_selection_mode
        ),
        "proposal_cost_model_draft_append_ms": (
            decode_config.proposal_cost_model_draft_append_ms
        ),
        "proposal_cost_model_future_token_value_ms": (
            decode_config.proposal_cost_model_future_token_value_ms
        ),
        "proposal_cost_model_target_verify_ms": (
            decode_config.proposal_cost_model_target_verify_ms
        ),
        "proposal_cost_model_target_verify_ms_by_proposal_length": (
            decode_config.proposal_cost_model_target_verify_ms_by_proposal_length
        ),
        "proposal_cost_model_acceptance_calibration_path": (
            decode_config.proposal_cost_model_acceptance_calibration_path
        ),
        "proposal_cost_model_learned_controller_path": (
            decode_config.proposal_cost_model_learned_controller_path
        ),
        "proposal_cost_model_after_full_accept_logit_gap_threshold": (
            decode_config.proposal_cost_model_after_full_accept_logit_gap_threshold
        ),
        "proposal_cost_model_gap_logit_midpoint": (
            decode_config.proposal_cost_model_gap_logit_midpoint
        ),
        "proposal_cost_model_gap_logit_scale": (
            decode_config.proposal_cost_model_gap_logit_scale
        ),
        "proposal_cost_model_observed_quality_weight": (
            decode_config.proposal_cost_model_observed_quality_weight
        ),
        "proposal_cost_model_margin_ms": decode_config.proposal_cost_model_margin_ms,
        "proposal_cost_model_round_start_target_only_gate": (
            decode_config.proposal_cost_model_round_start_target_only_gate
        ),
        "proposal_cost_model_target_only_step_ms": (
            decode_config.proposal_cost_model_target_only_step_ms
        ),
    }


def benchmark_transformers_config(
    config: TransformersRunConfig,
    *,
    warmup_runs: int = 1,
    repeat_runs: int = 5,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=config.decode,
        sampling_config=config.sampling,
        seed=config.seed,
    )
    scenarios = [
        BenchmarkScenarioDefinition(
            name="target_only",
            mode="target_only",
            run_once=lambda: generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=config.decode,
                sampling_config=config.sampling,
                seed=config.seed,
            ),
        ),
        BenchmarkScenarioDefinition(
            name="speculative",
            mode="speculative",
            run_once=lambda: decoder.generate(prompt_ids, collect_traces=False),
        ),
    ]

    try:
        interleaved = _run_interleaved_benchmark_scenarios(
            scenarios,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only = interleaved.scenarios["target_only"]
        speculative = interleaved.scenarios["speculative"]
        prompt_length_tokens = len(prompt_ids)
        target_only_reference_kernel = resolve_target_only_reference_kernel(config.decode)
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
            primary_result=interleaved.first_results["target_only"],
        )
        correctness = _build_correctness_report(
            target,
            target_only_by_reference=target_only_by_reference,
            speculative=interleaved.first_results["speculative"],
            primary_reference_kernel=target_only_reference_kernel,
        )

        comparison = _build_comparison_against_target_only(
            target_only=target_only.summary,
            speculative=speculative.summary,
        )

        report = BenchmarkReport(
            config={
                "runtime": config.runtime,
                "prompt": config.prompt,
                "prompt_length_tokens": prompt_length_tokens,
                "gamma": config.decode.gamma,
                **_shared_generation_config_payload(config),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": config.draft_model.model_name,
                "target_model": config.target_model.model_name,
                "draft_cache_implementation": config.draft_model.cache_implementation,
                "draft_compile_enabled": config.draft_model.compile_enabled,
                "draft_compile_backend": config.draft_model.compile_backend,
                "draft_compile_mode": config.draft_model.compile_mode,
                "target_cache_implementation": config.target_model.cache_implementation,
                "target_compile_enabled": config.target_model.compile_enabled,
                "target_compile_backend": config.target_model.compile_backend,
                "target_compile_mode": config.target_model.compile_mode,
                "measurement_style": "single_process_shared_models_interleaved",
            },
            target_only=target_only.summary,
            speculative=speculative.summary,
            comparison=comparison,
            correctness=correctness,
        )

        payload = {
            "config": report.config,
            "target_only": asdict(report.target_only),
            "speculative": asdict(report.speculative),
            "comparison": asdict(report.comparison),
            "correctness": asdict(report.correctness),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "speculative_runs": [asdict(run) for run in speculative.runs],
            "target_only_stats": _build_benchmark_stats_payload(
                target_only.runs,
                model_load_sec=model_load_sec,
            ),
            "speculative_stats": _build_benchmark_stats_payload(
                speculative.runs,
                model_load_sec=model_load_sec,
            ),
            "measurement_cycles": interleaved.cycle_orders,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload(payload, output_dir=output_dir)
    return payload, output_path


def benchmark_transformers_logit_gap_compare_config(
    config: TransformersRunConfig,
    *,
    heuristic_threshold: float | None = None,
    heuristic_start_step: int | None = None,
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")
    if config.sampling.strategy != "greedy":
        raise ValueError(
            "Logit-gap compare benchmark currently supports only greedy decoding."
        )

    variant_decode_configs = _build_logit_gap_compare_variant_decode_configs(
        config.decode,
        heuristic_threshold=heuristic_threshold,
        heuristic_start_step=heuristic_start_step,
    )

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)

    decoders = {
        variant_name: SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=config.sampling,
            seed=config.seed,
        )
        for variant_name, decode_config in variant_decode_configs.items()
    }
    scenarios = [
        BenchmarkScenarioDefinition(
            name="target_only",
            mode="target_only",
            run_once=lambda: generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=config.decode,
                sampling_config=config.sampling,
                seed=config.seed,
            ),
        ),
        *[
            BenchmarkScenarioDefinition(
                name=f"speculative_{variant_name}",
                mode="speculative",
                run_once=lambda decoder=decoder: decoder.generate(
                    prompt_ids,
                    collect_traces=False,
                ),
            )
            for variant_name, decoder in decoders.items()
        ],
    ]

    try:
        interleaved = _run_interleaved_benchmark_scenarios(
            scenarios,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only = interleaved.scenarios["target_only"]
        target_only_first = interleaved.first_results["target_only"]
        target_only_reference_kernel = resolve_target_only_reference_kernel(config.decode)
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
            primary_result=target_only_first,
        )
        speculative_by_variant: dict[str, dict] = {}
        speculative_runs_by_variant: dict[str, list[dict]] = {}
        speculative_stats_by_variant: dict[str, dict] = {}
        comparison_by_variant: dict[str, dict] = {}
        correctness_by_variant: dict[str, dict] = {}

        for variant_name in variant_decode_configs:
            scenario_key = f"speculative_{variant_name}"
            scenario = interleaved.scenarios[scenario_key]
            speculative_by_variant[variant_name] = asdict(scenario.summary)
            speculative_runs_by_variant[variant_name] = [
                asdict(run) for run in scenario.runs
            ]
            speculative_stats_by_variant[variant_name] = {
                "wall_time_std_sec": scenario.wall_time_std_sec,
                "tokens_per_sec_std": scenario.tokens_per_sec_std,
                "model_load_sec": model_load_sec,
            }
            comparison_by_variant[variant_name] = asdict(
                _build_comparison_against_target_only(
                    target_only=target_only.summary,
                    speculative=scenario.summary,
                )
            )
            correctness_by_variant[variant_name] = asdict(
                _build_correctness_report(
                    target,
                    target_only_by_reference=target_only_by_reference,
                    speculative=interleaved.first_results[scenario_key],
                    primary_reference_kernel=target_only_reference_kernel,
                )
            )

        logit_gap_on = interleaved.scenarios["speculative_logit_gap_on"].summary
        logit_gap_off = interleaved.scenarios["speculative_logit_gap_off"].summary

        payload = {
            "config": {
                "runtime": config.runtime,
                "prompt": config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma": config.decode.gamma,
                **_shared_generation_config_payload(config),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": config.draft_model.model_name,
                "target_model": config.target_model.model_name,
                "draft_cache_implementation": config.draft_model.cache_implementation,
                "draft_compile_enabled": config.draft_model.compile_enabled,
                "draft_compile_backend": config.draft_model.compile_backend,
                "draft_compile_mode": config.draft_model.compile_mode,
                "target_cache_implementation": config.target_model.cache_implementation,
                "target_compile_enabled": config.target_model.compile_enabled,
                "target_compile_backend": config.target_model.compile_backend,
                "target_compile_mode": config.target_model.compile_mode,
                "comparison_variants": list(variant_decode_configs),
                "measurement_style": "single_process_shared_models_interleaved_logit_gap_compare",
            },
            "variant_decode_configs": {
                variant_name: {
                    "proposal_logit_gap_threshold": decode_config.proposal_logit_gap_threshold,
                    "proposal_logit_gap_start_step": decode_config.proposal_logit_gap_start_step,
                }
                for variant_name, decode_config in variant_decode_configs.items()
            },
            "target_only": asdict(target_only.summary),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "target_only_stats": {
                "wall_time_std_sec": target_only.wall_time_std_sec,
                "tokens_per_sec_std": target_only.tokens_per_sec_std,
                "model_load_sec": model_load_sec,
            },
            "speculative_by_variant": speculative_by_variant,
            "speculative_runs_by_variant": speculative_runs_by_variant,
            "speculative_stats_by_variant": speculative_stats_by_variant,
            "comparison_by_variant": comparison_by_variant,
            "correctness_by_variant": correctness_by_variant,
            "logit_gap_on_vs_off": _build_logit_gap_effect_vs_off(
                logit_gap_on=logit_gap_on,
                logit_gap_off=logit_gap_off,
            ),
            "measurement_cycles": interleaved.cycle_orders,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_logit_gap_compare",
    )
    return payload, output_path


def benchmark_transformers_round_gating_compare_config(
    config: TransformersRunConfig,
    *,
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    variant_decode_configs = _build_round_gating_compare_variant_decode_configs(
        config.decode
    )

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)

    decoders = {
        variant_name: SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=config.sampling,
            seed=config.seed,
        )
        for variant_name, decode_config in variant_decode_configs.items()
    }
    scenarios = [
        BenchmarkScenarioDefinition(
            name="target_only",
            mode="target_only",
            run_once=lambda: generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=config.decode,
                sampling_config=config.sampling,
                seed=config.seed,
            ),
        ),
        *[
            BenchmarkScenarioDefinition(
                name=f"speculative_{variant_name}",
                mode="speculative",
                run_once=lambda decoder=decoder: decoder.generate(
                    prompt_ids,
                    collect_traces=False,
                ),
            )
            for variant_name, decoder in decoders.items()
        ],
    ]

    try:
        interleaved = _run_interleaved_benchmark_scenarios(
            scenarios,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only = interleaved.scenarios["target_only"]
        target_only_first = interleaved.first_results["target_only"]
        target_only_reference_kernel = resolve_target_only_reference_kernel(config.decode)
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
            primary_result=target_only_first,
        )
        speculative_by_variant: dict[str, dict] = {}
        speculative_runs_by_variant: dict[str, list[dict]] = {}
        speculative_stats_by_variant: dict[str, dict] = {}
        comparison_by_variant: dict[str, dict] = {}
        correctness_by_variant: dict[str, dict] = {}

        for variant_name in variant_decode_configs:
            scenario_key = f"speculative_{variant_name}"
            scenario = interleaved.scenarios[scenario_key]
            speculative_by_variant[variant_name] = asdict(scenario.summary)
            speculative_runs_by_variant[variant_name] = [
                asdict(run) for run in scenario.runs
            ]
            speculative_stats_by_variant[variant_name] = {
                "wall_time_std_sec": scenario.wall_time_std_sec,
                "tokens_per_sec_std": scenario.tokens_per_sec_std,
                "model_load_sec": model_load_sec,
            }
            comparison_by_variant[variant_name] = asdict(
                _build_comparison_against_target_only(
                    target_only=target_only.summary,
                    speculative=scenario.summary,
                )
            )
            correctness_by_variant[variant_name] = asdict(
                _build_correctness_report(
                    target,
                    target_only_by_reference=target_only_by_reference,
                    speculative=interleaved.first_results[scenario_key],
                    primary_reference_kernel=target_only_reference_kernel,
                )
            )

        after_correction_off = interleaved.scenarios[
            "speculative_after_correction_off"
        ].summary
        after_correction_on = interleaved.scenarios[
            "speculative_after_correction_on"
        ].summary

        payload = {
            "config": {
                "runtime": config.runtime,
                "prompt": config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma": config.decode.gamma,
                **_shared_generation_config_payload(config),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": config.draft_model.model_name,
                "target_model": config.target_model.model_name,
                "draft_cache_implementation": config.draft_model.cache_implementation,
                "draft_compile_enabled": config.draft_model.compile_enabled,
                "draft_compile_backend": config.draft_model.compile_backend,
                "draft_compile_mode": config.draft_model.compile_mode,
                "target_cache_implementation": config.target_model.cache_implementation,
                "target_compile_enabled": config.target_model.compile_enabled,
                "target_compile_backend": config.target_model.compile_backend,
                "target_compile_mode": config.target_model.compile_mode,
                "comparison_variants": list(variant_decode_configs),
                "measurement_style": (
                    "single_process_shared_models_interleaved_round_gating_compare"
                ),
            },
            "variant_decode_configs": {
                variant_name: {
                    "round_single_step_after_correction": (
                        decode_config.round_single_step_after_correction
                    ),
                    "round_single_step_logit_gap_threshold": (
                        decode_config.round_single_step_logit_gap_threshold
                    ),
                }
                for variant_name, decode_config in variant_decode_configs.items()
            },
            "target_only": asdict(target_only.summary),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "target_only_stats": {
                "wall_time_std_sec": target_only.wall_time_std_sec,
                "tokens_per_sec_std": target_only.tokens_per_sec_std,
                "model_load_sec": model_load_sec,
            },
            "speculative_by_variant": speculative_by_variant,
            "speculative_runs_by_variant": speculative_runs_by_variant,
            "speculative_stats_by_variant": speculative_stats_by_variant,
            "comparison_by_variant": comparison_by_variant,
            "correctness_by_variant": correctness_by_variant,
            "after_correction_on_vs_off": _build_round_gating_effect_vs_off(
                after_correction_on=after_correction_on,
                after_correction_off=after_correction_off,
            ),
            "measurement_cycles": interleaved.cycle_orders,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_round_gating_compare",
    )
    return payload, output_path


def benchmark_transformers_proposal_policy_compare_configs(
    heuristic_config: TransformersRunConfig,
    round_controller_config: TransformersRunConfig,
    *,
    warmup_runs: int = 1,
    repeat_runs: int = 5,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    shared_config = _validate_proposal_policy_compare_configs(
        heuristic_config=heuristic_config,
        round_controller_config=round_controller_config,
    )

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(shared_config.draft_model)
    target = HFModelAdapter.from_pretrained(shared_config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(shared_config.prompt)

    decoders = {
        "heuristic": SpeculativeDecoder(
            draft,
            target,
            decode_config=heuristic_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
        ),
        "round_controller": SpeculativeDecoder(
            draft,
            target,
            decode_config=round_controller_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
        ),
    }
    scenarios = [
        BenchmarkScenarioDefinition(
            name="target_only",
            mode="target_only",
            run_once=lambda: generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=shared_config.decode,
                sampling_config=shared_config.sampling,
                seed=shared_config.seed,
            ),
        ),
        *[
            BenchmarkScenarioDefinition(
                name=f"speculative_{variant_name}",
                mode="speculative",
                run_once=lambda decoder=decoder: decoder.generate(
                    prompt_ids,
                    collect_traces=False,
                ),
            )
            for variant_name, decoder in decoders.items()
        ],
    ]

    try:
        interleaved = _run_interleaved_benchmark_scenarios(
            scenarios,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only = interleaved.scenarios["target_only"]
        target_only_first = interleaved.first_results["target_only"]
        target_only_reference_kernel = resolve_target_only_reference_kernel(
            shared_config.decode
        )
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=shared_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
            primary_result=target_only_first,
        )
        speculative_by_variant: dict[str, dict] = {}
        speculative_runs_by_variant: dict[str, list[dict]] = {}
        speculative_stats_by_variant: dict[str, dict] = {}
        comparison_by_variant: dict[str, dict] = {}
        correctness_by_variant: dict[str, dict] = {}

        for variant_name in decoders:
            scenario_key = f"speculative_{variant_name}"
            scenario = interleaved.scenarios[scenario_key]
            speculative_by_variant[variant_name] = asdict(scenario.summary)
            speculative_runs_by_variant[variant_name] = [
                asdict(run) for run in scenario.runs
            ]
            speculative_stats_by_variant[variant_name] = _build_benchmark_stats_payload(
                scenario.runs,
                model_load_sec=model_load_sec,
            )
            comparison_by_variant[variant_name] = asdict(
                _build_comparison_against_target_only(
                    target_only=target_only.summary,
                    speculative=scenario.summary,
                )
            )
            correctness_by_variant[variant_name] = asdict(
                _build_correctness_report(
                    target,
                    target_only_by_reference=target_only_by_reference,
                    speculative=interleaved.first_results[scenario_key],
                    primary_reference_kernel=target_only_reference_kernel,
                )
            )

        heuristic = interleaved.scenarios["speculative_heuristic"].summary
        round_controller = interleaved.scenarios["speculative_round_controller"].summary

        payload = {
            "config": {
                "runtime": shared_config.runtime,
                "prompt": shared_config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma": shared_config.decode.gamma,
                **_shared_generation_config_payload(shared_config),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": shared_config.draft_model.model_name,
                "target_model": shared_config.target_model.model_name,
                "draft_cache_implementation": shared_config.draft_model.cache_implementation,
                "draft_compile_enabled": shared_config.draft_model.compile_enabled,
                "draft_compile_backend": shared_config.draft_model.compile_backend,
                "draft_compile_mode": shared_config.draft_model.compile_mode,
                "target_cache_implementation": shared_config.target_model.cache_implementation,
                "target_compile_enabled": shared_config.target_model.compile_enabled,
                "target_compile_backend": shared_config.target_model.compile_backend,
                "target_compile_mode": shared_config.target_model.compile_mode,
                "comparison_variants": ["heuristic", "round_controller"],
                "measurement_style": (
                    "single_process_shared_models_interleaved_proposal_policy_compare"
                ),
            },
            "variant_decode_configs": {
                "heuristic": _heuristic_decode_config_payload(heuristic_config.decode),
                "round_controller": _round_controller_decode_config_payload(
                    round_controller_config.decode
                ),
            },
            "target_only": asdict(target_only.summary),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "target_only_stats": _build_benchmark_stats_payload(
                target_only.runs,
                model_load_sec=model_load_sec,
            ),
            "speculative_by_variant": speculative_by_variant,
            "speculative_runs_by_variant": speculative_runs_by_variant,
            "speculative_stats_by_variant": speculative_stats_by_variant,
            "comparison_by_variant": comparison_by_variant,
            "correctness_by_variant": correctness_by_variant,
            "round_controller_vs_heuristic": _build_round_controller_effect_vs_heuristic(
                heuristic=heuristic,
                round_controller=round_controller,
                heuristic_runs=interleaved.scenarios["speculative_heuristic"].runs,
                round_controller_runs=interleaved.scenarios["speculative_round_controller"].runs,
            ),
            "measurement_cycles": interleaved.cycle_orders,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_proposal_policy_compare",
    )
    return payload, output_path


def benchmark_transformers_proposal_policy_prompt_set_compare_configs(
    heuristic_config: TransformersRunConfig,
    controller_variant_configs: dict[str, TransformersRunConfig],
    *,
    prompts: Sequence[str],
    warmup_runs: int = 1,
    repeat_runs: int = 5,
    output_dir: str | Path = "outputs/analysis/proposal_policy_prompt_set_compare",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")
    if not controller_variant_configs:
        raise ValueError("Provide at least one controller variant config.")

    prompt_texts = [prompt.strip() for prompt in prompts if prompt.strip()]
    if not prompt_texts:
        raise ValueError("Provide at least one non-empty prompt.")

    shared_config = _validate_proposal_policy_prompt_set_variant_configs(
        heuristic_config=heuristic_config,
        controller_variant_configs=controller_variant_configs,
    )
    variant_names = ["heuristic", *controller_variant_configs]

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(shared_config.draft_model)
    target = HFModelAdapter.from_pretrained(shared_config.target_model)
    model_load_sec = time.perf_counter() - started

    decoders = {
        "heuristic": SpeculativeDecoder(
            draft,
            target,
            decode_config=heuristic_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
        ),
    }
    for variant_name, variant_config in controller_variant_configs.items():
        decoders[variant_name] = SpeculativeDecoder(
            draft,
            target,
            decode_config=variant_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
        )

    target_only_runs: list[BenchmarkRunResult] = []
    speculative_runs_by_variant: dict[str, list[BenchmarkRunResult]] = {
        variant_name: [] for variant_name in variant_names
    }
    target_only_reference_kernel = resolve_target_only_reference_kernel(shared_config.decode)
    correctness_by_variant: dict[str, list[BenchmarkCorrectnessReport]] = {
        variant_name: [] for variant_name in variant_names
    }
    prompt_runs: dict[str, dict[str, object]] = {}

    try:
        for prompt_index, prompt_text in enumerate(prompt_texts, start=1):
            prompt_ids = target.encode(prompt_text)
            scenarios = [
                BenchmarkScenarioDefinition(
                    name="target_only",
                    mode="target_only",
                    run_once=lambda prompt_ids=prompt_ids: generate_autoregressive_result(
                        target,
                        prompt_ids,
                        decode_config=shared_config.decode,
                        sampling_config=shared_config.sampling,
                        seed=shared_config.seed,
                    ),
                ),
                *[
                    BenchmarkScenarioDefinition(
                        name=f"speculative_{variant_name}",
                        mode="speculative",
                        run_once=lambda decoder=decoders[variant_name], prompt_ids=prompt_ids: (
                            decoder.generate(
                                prompt_ids,
                                collect_traces=False,
                            )
                        ),
                    )
                    for variant_name in variant_names
                ],
            ]
            interleaved = _run_interleaved_benchmark_scenarios(
                scenarios,
                warmup_runs=warmup_runs,
                repeat_runs=repeat_runs,
            )
            prompt_target_only = interleaved.scenarios["target_only"]
            prompt_target_only_first = interleaved.first_results["target_only"]
            prompt_target_only_by_reference = _build_target_only_reference_results(
                target,
                prompt_ids,
                decode_config=shared_config.decode,
                sampling_config=shared_config.sampling,
                seed=shared_config.seed,
                primary_result=prompt_target_only_first,
            )
            target_only_runs.extend(prompt_target_only.runs)

            prompt_speculative_by_variant: dict[str, dict] = {}
            prompt_speculative_runs_by_variant: dict[str, list[dict]] = {}
            prompt_speculative_stats_by_variant: dict[str, dict] = {}
            prompt_comparison_by_variant: dict[str, dict] = {}
            prompt_correctness_by_variant: dict[str, dict] = {}
            prompt_effect_vs_heuristic_by_variant: dict[str, dict] = {}

            for variant_name in variant_names:
                scenario_key = f"speculative_{variant_name}"
                scenario = interleaved.scenarios[scenario_key]
                speculative_runs_by_variant[variant_name].extend(scenario.runs)
                correctness = _build_correctness_report(
                    target,
                    target_only_by_reference=prompt_target_only_by_reference,
                    speculative=interleaved.first_results[scenario_key],
                    primary_reference_kernel=target_only_reference_kernel,
                )
                correctness_by_variant[variant_name].append(correctness)
                prompt_speculative_by_variant[variant_name] = asdict(scenario.summary)
                prompt_speculative_runs_by_variant[variant_name] = [
                    asdict(run) for run in scenario.runs
                ]
                prompt_speculative_stats_by_variant[variant_name] = (
                    _build_benchmark_stats_payload(
                        scenario.runs,
                        model_load_sec=model_load_sec,
                    )
                )
                prompt_comparison_by_variant[variant_name] = asdict(
                    _build_comparison_against_target_only(
                        target_only=prompt_target_only.summary,
                        speculative=scenario.summary,
                    )
                )
                prompt_correctness_by_variant[variant_name] = asdict(correctness)
                if variant_name == "heuristic":
                    continue
                prompt_effect_vs_heuristic_by_variant[variant_name] = (
                    _build_round_controller_effect_vs_heuristic(
                        heuristic=interleaved.scenarios["speculative_heuristic"].summary,
                        round_controller=scenario.summary,
                        heuristic_runs=interleaved.scenarios["speculative_heuristic"].runs,
                        round_controller_runs=scenario.runs,
                    )
                )

            prompt_key = f"prompt_{prompt_index}"
            prompt_runs[prompt_key] = {
                "prompt_preview": prompt_text[:120],
                "prompt_length_tokens": len(prompt_ids),
                "target_only": asdict(prompt_target_only.summary),
                "target_only_runs": [asdict(run) for run in prompt_target_only.runs],
                "target_only_stats": _build_benchmark_stats_payload(
                    prompt_target_only.runs,
                    model_load_sec=model_load_sec,
                ),
                "speculative_by_variant": prompt_speculative_by_variant,
                "speculative_runs_by_variant": prompt_speculative_runs_by_variant,
                "speculative_stats_by_variant": prompt_speculative_stats_by_variant,
                "comparison_by_variant": prompt_comparison_by_variant,
                "correctness_by_variant": prompt_correctness_by_variant,
                "effect_vs_heuristic_by_variant": prompt_effect_vs_heuristic_by_variant,
                "measurement_cycles": interleaved.cycle_orders,
            }

        target_only_summary = _summarize_benchmark_runs(target_only_runs)
        speculative_by_variant_payload: dict[str, dict] = {}
        speculative_runs_by_variant_payload: dict[str, list[dict]] = {}
        speculative_stats_by_variant_payload: dict[str, dict] = {}
        comparison_by_variant_payload: dict[str, dict] = {}
        correctness_by_variant_payload: dict[str, dict] = {}
        effect_vs_heuristic_by_variant_payload: dict[str, dict] = {}
        ranking_rows: list[dict[str, object]] = []

        heuristic_summary = _summarize_benchmark_runs(speculative_runs_by_variant["heuristic"])
        for variant_name in variant_names:
            variant_runs = speculative_runs_by_variant[variant_name]
            variant_summary = _summarize_benchmark_runs(variant_runs)
            speculative_by_variant_payload[variant_name] = asdict(variant_summary)
            speculative_runs_by_variant_payload[variant_name] = [
                asdict(run) for run in variant_runs
            ]
            speculative_stats_by_variant_payload[variant_name] = (
                _build_benchmark_stats_payload(
                    variant_runs,
                    model_load_sec=model_load_sec,
                )
            )
            comparison_by_variant_payload[variant_name] = asdict(
                _build_comparison_against_target_only(
                    target_only=target_only_summary,
                    speculative=variant_summary,
                )
            )
            correctness_by_variant_payload[variant_name] = (
                _build_prompt_set_correctness_report_payload(
                    correctness_by_variant[variant_name],
                    primary_reference_kernel=target_only_reference_kernel,
                )
            )
            if variant_name != "heuristic":
                effect_vs_heuristic_by_variant_payload[variant_name] = (
                    _build_round_controller_effect_vs_heuristic(
                        heuristic=heuristic_summary,
                        round_controller=variant_summary,
                        heuristic_runs=speculative_runs_by_variant["heuristic"],
                        round_controller_runs=variant_runs,
                    )
                )

            ranking_row = {
                "variant_name": variant_name,
                "wall_time_sec": variant_summary.wall_time_sec,
                "tokens_per_sec": variant_summary.tokens_per_sec,
                "target_model_calls": variant_summary.target_model_calls,
                "draft_model_calls": variant_summary.draft_model_calls,
                "acceptance_rate": variant_summary.acceptance_rate,
            }
            if variant_name == "heuristic":
                ranking_row["wall_time_sec_saved_vs_heuristic"] = 0.0
                ranking_row["tokens_per_sec_ratio_vs_heuristic"] = 1.0
            else:
                effect_vs_heuristic = effect_vs_heuristic_by_variant_payload[variant_name]
                ranking_row["wall_time_sec_saved_vs_heuristic"] = effect_vs_heuristic[
                    "wall_time_sec_saved_by_round_controller"
                ]
                ranking_row["tokens_per_sec_ratio_vs_heuristic"] = effect_vs_heuristic[
                    "tokens_per_sec_ratio_round_controller_vs_heuristic"
                ]
            ranking_rows.append(ranking_row)

        ranking_rows.sort(
            key=lambda row: (
                float(row["wall_time_sec"]),
                -float(row["tokens_per_sec"]),
                int(row["target_model_calls"]),
                int(row["draft_model_calls"]),
                str(row["variant_name"]),
            )
        )
        for rank, row in enumerate(ranking_rows, start=1):
            row["rank_by_wall_time_sec"] = rank

        payload = {
            "config": {
                "runtime": shared_config.runtime,
                "prompt_count": len(prompt_texts),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "gamma": shared_config.decode.gamma,
                **_shared_generation_config_payload(shared_config),
                "target_only_reference_kernel": resolve_target_only_reference_kernel(
                    shared_config.decode
                ),
                "draft_model": shared_config.draft_model.model_name,
                "target_model": shared_config.target_model.model_name,
                "draft_cache_implementation": shared_config.draft_model.cache_implementation,
                "draft_compile_enabled": shared_config.draft_model.compile_enabled,
                "draft_compile_backend": shared_config.draft_model.compile_backend,
                "draft_compile_mode": shared_config.draft_model.compile_mode,
                "target_cache_implementation": shared_config.target_model.cache_implementation,
                "target_compile_enabled": shared_config.target_model.compile_enabled,
                "target_compile_backend": shared_config.target_model.compile_backend,
                "target_compile_mode": shared_config.target_model.compile_mode,
                "comparison_baseline_variant": "heuristic",
                "comparison_variants": variant_names,
                "measurement_style": (
                    "single_process_shared_models_interleaved_proposal_policy_prompt_set_compare"
                ),
            },
            "variant_decode_configs": {
                "heuristic": _heuristic_decode_config_payload(heuristic_config.decode),
                **{
                    variant_name: _round_controller_decode_config_payload(
                        controller_variant_configs[variant_name].decode
                    )
                    for variant_name in controller_variant_configs
                },
            },
            "target_only": asdict(target_only_summary),
            "target_only_runs": [asdict(run) for run in target_only_runs],
            "target_only_stats": _build_benchmark_stats_payload(
                target_only_runs,
                model_load_sec=model_load_sec,
            ),
            "speculative_by_variant": speculative_by_variant_payload,
            "speculative_runs_by_variant": speculative_runs_by_variant_payload,
            "speculative_stats_by_variant": speculative_stats_by_variant_payload,
            "comparison_by_variant": comparison_by_variant_payload,
            "correctness_by_variant": correctness_by_variant_payload,
            "effect_vs_heuristic_by_variant": effect_vs_heuristic_by_variant_payload,
            "ranked_variants_by_wall_time_sec": ranking_rows,
            "best_variant_by_wall_time_sec": None if not ranking_rows else ranking_rows[0],
            "prompt_runs": prompt_runs,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_proposal_policy_prompt_set_compare",
    )
    return payload, output_path


def benchmark_transformers_proposal_policy_joint_search_configs(
    heuristic_config: TransformersRunConfig,
    round_controller_config: TransformersRunConfig,
    *,
    future_token_value_ms_values: list[float],
    verify_cost_schedules_ms_by_proposal_length: list[list[float]],
    warmup_runs: int = 1,
    repeat_runs: int = 5,
    output_dir: str | Path = "outputs/analysis/proposal_policy_joint_search",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    shared_config = _validate_proposal_policy_compare_configs(
        heuristic_config=heuristic_config,
        round_controller_config=round_controller_config,
    )
    if round_controller_config.decode.proposal_cost_model_mode != "round":
        raise ValueError(
            "Proposal-policy joint search currently requires "
            "decode.proposal_cost_model_mode='round'."
        )

    normalized_future_token_values = _normalize_positive_float_values(
        future_token_value_ms_values,
        value_label="future_token_value_ms",
    )
    normalized_verify_cost_schedules = _normalize_verify_cost_schedules(
        verify_cost_schedules_ms_by_proposal_length
    )
    variant_specs = _build_proposal_policy_joint_search_variant_specs(
        normalized_future_token_values,
        normalized_verify_cost_schedules,
    )

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(shared_config.draft_model)
    target = HFModelAdapter.from_pretrained(shared_config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(shared_config.prompt)

    decoders: dict[str, SpeculativeDecoder] = {
        "heuristic": SpeculativeDecoder(
            draft,
            target,
            decode_config=heuristic_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
        )
    }
    variant_decode_configs: dict[str, DecodeConfig] = {}
    for spec in variant_specs:
        variant_decode_config = replace(
            round_controller_config.decode,
            proposal_cost_model_future_token_value_ms=spec.future_token_value_ms,
            proposal_cost_model_target_verify_ms=None,
            proposal_cost_model_target_verify_ms_by_proposal_length=list(
                spec.verify_cost_schedule_ms_by_proposal_length
            ),
        )
        variant_decode_configs[spec.name] = variant_decode_config
        decoders[spec.name] = SpeculativeDecoder(
            draft,
            target,
            decode_config=variant_decode_config,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
        )

    scenarios = [
        BenchmarkScenarioDefinition(
            name="target_only",
            mode="target_only",
            run_once=lambda: generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=shared_config.decode,
                sampling_config=shared_config.sampling,
                seed=shared_config.seed,
            ),
        ),
        BenchmarkScenarioDefinition(
            name="speculative_heuristic",
            mode="speculative",
            run_once=lambda: decoders["heuristic"].generate(
                prompt_ids,
                collect_traces=False,
            ),
        ),
        *[
            BenchmarkScenarioDefinition(
                name=f"speculative_{spec.name}",
                mode="speculative",
                run_once=lambda decoder=decoders[spec.name]: decoder.generate(
                    prompt_ids,
                    collect_traces=False,
                ),
            )
            for spec in variant_specs
        ],
    ]

    try:
        interleaved = _run_interleaved_benchmark_scenarios(
            scenarios,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only = interleaved.scenarios["target_only"]
        target_only_first = interleaved.first_results["target_only"]
        target_only_reference_kernel = resolve_target_only_reference_kernel(
            shared_config.decode
        )
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=shared_config.decode,
            sampling_config=shared_config.sampling,
            seed=shared_config.seed,
            primary_result=target_only_first,
        )
        heuristic = interleaved.scenarios["speculative_heuristic"]
        heuristic_correctness = _build_correctness_report(
            target,
            target_only_by_reference=target_only_by_reference,
            speculative=interleaved.first_results["speculative_heuristic"],
            primary_reference_kernel=target_only_reference_kernel,
        )
        joint_variants: dict[str, dict] = {}
        ranking_rows: list[dict[str, object]] = []

        for spec in variant_specs:
            scenario_key = f"speculative_{spec.name}"
            scenario = interleaved.scenarios[scenario_key]
            comparison_vs_target_only = _build_comparison_against_target_only(
                target_only=target_only.summary,
                speculative=scenario.summary,
            )
            correctness = _build_correctness_report(
                target,
                target_only_by_reference=target_only_by_reference,
                speculative=interleaved.first_results[scenario_key],
                primary_reference_kernel=target_only_reference_kernel,
            )
            effect_vs_heuristic = _build_round_controller_effect_vs_heuristic(
                heuristic=heuristic.summary,
                round_controller=scenario.summary,
                heuristic_runs=heuristic.runs,
                round_controller_runs=scenario.runs,
            )
            joint_variants[spec.name] = {
                "future_token_value_ms": spec.future_token_value_ms,
                "verify_cost_schedule_index": spec.verify_cost_schedule_index,
                "proposal_cost_model_target_verify_ms_by_proposal_length": list(
                    spec.verify_cost_schedule_ms_by_proposal_length
                ),
                "decode_config": _round_controller_decode_config_payload(
                    variant_decode_configs[spec.name]
                ),
                "summary": asdict(scenario.summary),
                "runs": [asdict(run) for run in scenario.runs],
                "stats": _build_benchmark_stats_payload(
                    scenario.runs,
                    model_load_sec=model_load_sec,
                ),
                "comparison_vs_target_only": asdict(comparison_vs_target_only),
                "correctness": asdict(correctness),
                "effect_vs_heuristic": effect_vs_heuristic,
            }
            ranking_rows.append(
                {
                    "variant_name": spec.name,
                    "future_token_value_ms": spec.future_token_value_ms,
                    "verify_cost_schedule_index": spec.verify_cost_schedule_index,
                    "proposal_cost_model_target_verify_ms_by_proposal_length": list(
                        spec.verify_cost_schedule_ms_by_proposal_length
                    ),
                    "wall_time_sec": scenario.summary.wall_time_sec,
                    "tokens_per_sec": scenario.summary.tokens_per_sec,
                    "target_model_calls": scenario.summary.target_model_calls,
                    "draft_model_calls": scenario.summary.draft_model_calls,
                    "acceptance_rate": scenario.summary.acceptance_rate,
                    "wall_time_sec_saved_vs_heuristic": effect_vs_heuristic[
                        "wall_time_sec_saved_by_round_controller"
                    ],
                    "wall_time_sec_saved_vs_target_only": round(
                        target_only.summary.wall_time_sec - scenario.summary.wall_time_sec,
                        6,
                    ),
                    "tokens_per_sec_ratio_vs_heuristic": effect_vs_heuristic[
                        "tokens_per_sec_ratio_round_controller_vs_heuristic"
                    ],
                }
            )

        ranking_rows.sort(
            key=lambda row: (
                float(row["wall_time_sec"]),
                -float(row["tokens_per_sec"]),
                int(row["target_model_calls"]),
                int(row["draft_model_calls"]),
                str(row["variant_name"]),
            )
        )
        for rank, row in enumerate(ranking_rows, start=1):
            row["rank_by_wall_time_sec"] = rank

        payload = {
            "config": {
                "runtime": shared_config.runtime,
                "prompt": shared_config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma": shared_config.decode.gamma,
                **_shared_generation_config_payload(shared_config),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": shared_config.draft_model.model_name,
                "target_model": shared_config.target_model.model_name,
                "draft_cache_implementation": shared_config.draft_model.cache_implementation,
                "draft_compile_enabled": shared_config.draft_model.compile_enabled,
                "draft_compile_backend": shared_config.draft_model.compile_backend,
                "draft_compile_mode": shared_config.draft_model.compile_mode,
                "target_cache_implementation": shared_config.target_model.cache_implementation,
                "target_compile_enabled": shared_config.target_model.compile_enabled,
                "target_compile_backend": shared_config.target_model.compile_backend,
                "target_compile_mode": shared_config.target_model.compile_mode,
                "comparison_baseline_variant": "heuristic",
                "future_token_value_ms_values": normalized_future_token_values,
                "verify_cost_schedules_ms_by_proposal_length": [
                    list(schedule) for schedule in normalized_verify_cost_schedules
                ],
                "joint_variant_count": len(variant_specs),
                "measurement_style": (
                    "single_process_shared_models_interleaved_proposal_policy_joint_search"
                ),
            },
            "heuristic_decode_config": _heuristic_decode_config_payload(
                heuristic_config.decode
            ),
            "round_controller_base_decode_config": _round_controller_decode_config_payload(
                round_controller_config.decode
            ),
            "target_only": asdict(target_only.summary),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "target_only_stats": _build_benchmark_stats_payload(
                target_only.runs,
                model_load_sec=model_load_sec,
            ),
            "heuristic": asdict(heuristic.summary),
            "heuristic_runs": [asdict(run) for run in heuristic.runs],
            "heuristic_stats": _build_benchmark_stats_payload(
                heuristic.runs,
                model_load_sec=model_load_sec,
            ),
            "heuristic_vs_target_only": asdict(
                _build_comparison_against_target_only(
                    target_only=target_only.summary,
                    speculative=heuristic.summary,
                )
            ),
            "heuristic_correctness": asdict(heuristic_correctness),
            "joint_variants": joint_variants,
            "ranked_variants_by_wall_time_sec": ranking_rows,
            "best_variant_by_wall_time_sec": (
                None if not ranking_rows else ranking_rows[0]
            ),
            "measurement_cycles": interleaved.cycle_orders,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_proposal_policy_joint_search",
    )
    return payload, output_path


def benchmark_transformers_draft_layer_sweep_config(
    config: TransformersRunConfig,
    *,
    max_decoder_layers: list[int],
    round_single_step_after_correction: bool = False,
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    normalized_layers = _normalize_positive_int_values(
        max_decoder_layers,
        value_label="max_decoder_layers",
    )
    decode_config = replace(
        config.decode,
        round_single_step_after_correction=round_single_step_after_correction,
    )
    variant_draft_model_configs = _build_draft_layer_sweep_variant_model_configs(
        config.draft_model,
        max_decoder_layers=normalized_layers,
    )

    target_started = time.perf_counter()
    target = HFModelAdapter.from_pretrained(config.target_model)
    target_model_load_sec = time.perf_counter() - target_started
    prompt_ids = target.encode(config.prompt)

    def run_target_only_once() -> GenerationResult:
        return generate_autoregressive_result(
            target,
            prompt_ids,
            decode_config=decode_config,
            sampling_config=config.sampling,
            seed=config.seed,
        )

    try:
        target_only, target_only_first = _run_benchmark_scenario_with_first_result(
            mode="target_only",
            run_once=run_target_only_once,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only_reference_kernel = resolve_target_only_reference_kernel(decode_config)
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=decode_config,
            sampling_config=config.sampling,
            seed=config.seed,
            primary_result=target_only_first,
        )

        speculative_by_variant: dict[str, dict] = {}
        speculative_runs_by_variant: dict[str, list[dict]] = {}
        speculative_stats_by_variant: dict[str, dict] = {}
        comparison_by_variant: dict[str, dict] = {}
        correctness_by_variant: dict[str, dict] = {}

        for variant_name, draft_model_config in variant_draft_model_configs.items():
            draft_started = time.perf_counter()
            draft = HFModelAdapter.from_pretrained(draft_model_config)
            draft_model_load_sec = time.perf_counter() - draft_started
            decoder = SpeculativeDecoder(
                draft,
                target,
                decode_config=decode_config,
                sampling_config=config.sampling,
                seed=config.seed,
            )

            def run_speculative_once(local_decoder=decoder) -> GenerationResult:
                return local_decoder.generate(prompt_ids, collect_traces=False)

            try:
                scenario, first_result = _run_benchmark_scenario_with_first_result(
                    mode="speculative",
                    run_once=run_speculative_once,
                    warmup_runs=warmup_runs,
                    repeat_runs=repeat_runs,
                )
                speculative_by_variant[variant_name] = asdict(scenario.summary)
                speculative_runs_by_variant[variant_name] = [
                    asdict(run) for run in scenario.runs
                ]
                speculative_stats_by_variant[variant_name] = {
                    "wall_time_std_sec": scenario.wall_time_std_sec,
                    "tokens_per_sec_std": scenario.tokens_per_sec_std,
                    "draft_model_load_sec": draft_model_load_sec,
                }
                comparison_by_variant[variant_name] = asdict(
                    _build_comparison_against_target_only(
                        target_only=target_only.summary,
                        speculative=scenario.summary,
                    )
                )
                correctness_by_variant[variant_name] = asdict(
                    _build_correctness_report(
                        target,
                        target_only_by_reference=target_only_by_reference,
                        speculative=first_result,
                        primary_reference_kernel=target_only_reference_kernel,
                    )
                )
            finally:
                _release_models(draft)

        payload = {
            "config": {
                "runtime": config.runtime,
                "prompt": config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma": decode_config.gamma,
                **_shared_generation_config_payload(
                    replace(config, decode=decode_config)
                ),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": config.draft_model.model_name,
                "target_model": config.target_model.model_name,
                "draft_cache_implementation": config.draft_model.cache_implementation,
                "draft_compile_enabled": config.draft_model.compile_enabled,
                "draft_compile_backend": config.draft_model.compile_backend,
                "draft_compile_mode": config.draft_model.compile_mode,
                "target_cache_implementation": config.target_model.cache_implementation,
                "target_compile_enabled": config.target_model.compile_enabled,
                "target_compile_backend": config.target_model.compile_backend,
                "target_compile_mode": config.target_model.compile_mode,
                "comparison_variants": list(variant_draft_model_configs),
                "measurement_style": (
                    "single_process_shared_target_sequential_draft_layer_sweep"
                ),
            },
            "variant_draft_model_configs": {
                variant_name: {
                    "model_name": draft_model_config.model_name,
                    "max_decoder_layers": draft_model_config.max_decoder_layers,
                    "quantization": draft_model_config.quantization,
                }
                for variant_name, draft_model_config in variant_draft_model_configs.items()
            },
            "target_only": asdict(target_only.summary),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "target_only_stats": {
                "wall_time_std_sec": target_only.wall_time_std_sec,
                "tokens_per_sec_std": target_only.tokens_per_sec_std,
                "target_model_load_sec": target_model_load_sec,
            },
            "speculative_by_variant": speculative_by_variant,
            "speculative_runs_by_variant": speculative_runs_by_variant,
            "speculative_stats_by_variant": speculative_stats_by_variant,
            "comparison_by_variant": comparison_by_variant,
            "correctness_by_variant": correctness_by_variant,
        }
    finally:
        _release_models(target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_draft_layer_sweep",
    )
    return payload, output_path


def benchmark_transformers_gamma_sweep_config(
    config: TransformersRunConfig,
    *,
    gamma_values: list[int],
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    normalized_gammas = _normalize_gamma_values(gamma_values)
    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)
    scenarios = [
        BenchmarkScenarioDefinition(
            name="target_only",
            mode="target_only",
            run_once=lambda: generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=config.decode,
                sampling_config=config.sampling,
                seed=config.seed,
            ),
        )
    ]

    decoders: dict[int, SpeculativeDecoder] = {}
    for gamma in normalized_gammas:
        decode_config = replace(config.decode, gamma=gamma)
        decoders[gamma] = SpeculativeDecoder(
            draft,
            target,
            decode_config=decode_config,
            sampling_config=config.sampling,
            seed=config.seed,
        )
        scenarios.append(
            BenchmarkScenarioDefinition(
                name=f"gamma_{gamma}",
                mode="speculative",
                run_once=lambda decoder=decoders[gamma]: decoder.generate(
                    prompt_ids,
                    collect_traces=False,
                ),
            )
        )

    try:
        interleaved = _run_interleaved_benchmark_scenarios(
            scenarios,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        target_only = interleaved.scenarios["target_only"]
        target_only_first = interleaved.first_results["target_only"]
        target_only_reference_kernel = resolve_target_only_reference_kernel(config.decode)
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
            primary_result=target_only_first,
        )
        comparisons: dict[str, dict] = {}
        speculative_by_gamma: dict[str, dict] = {}
        speculative_runs_by_gamma: dict[str, list[dict]] = {}
        speculative_stats_by_gamma: dict[str, dict] = {}
        correctness_by_gamma: dict[str, dict] = {}

        for gamma in normalized_gammas:
            scenario_key = f"gamma_{gamma}"
            scenario = interleaved.scenarios[scenario_key]
            speculative_by_gamma[str(gamma)] = asdict(scenario.summary)
            speculative_runs_by_gamma[str(gamma)] = [asdict(run) for run in scenario.runs]
            speculative_stats_by_gamma[str(gamma)] = {
                "wall_time_std_sec": scenario.wall_time_std_sec,
                "tokens_per_sec_std": scenario.tokens_per_sec_std,
                "model_load_sec": model_load_sec,
            }
            comparisons[str(gamma)] = asdict(
                _build_comparison_against_target_only(
                    target_only=target_only.summary,
                    speculative=scenario.summary,
                )
            )
            correctness_by_gamma[str(gamma)] = asdict(
                _build_correctness_report(
                    target,
                    target_only_by_reference=target_only_by_reference,
                    speculative=interleaved.first_results[scenario_key],
                    primary_reference_kernel=target_only_reference_kernel,
                )
            )

        payload = {
            "config": {
                "runtime": config.runtime,
                "prompt": config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma_values": normalized_gammas,
                **_shared_generation_config_payload(config),
                "warmup_runs": warmup_runs,
                "repeat_runs": repeat_runs,
                "target_only_reference_kernel": target_only_reference_kernel,
                "draft_model": config.draft_model.model_name,
                "target_model": config.target_model.model_name,
                "draft_cache_implementation": config.draft_model.cache_implementation,
                "draft_compile_enabled": config.draft_model.compile_enabled,
                "draft_compile_backend": config.draft_model.compile_backend,
                "draft_compile_mode": config.draft_model.compile_mode,
                "target_cache_implementation": config.target_model.cache_implementation,
                "target_compile_enabled": config.target_model.compile_enabled,
                "target_compile_backend": config.target_model.compile_backend,
                "target_compile_mode": config.target_model.compile_mode,
                "measurement_style": "single_process_shared_models_interleaved",
            },
            "target_only": asdict(target_only.summary),
            "target_only_runs": [asdict(run) for run in target_only.runs],
            "target_only_stats": {
                "wall_time_std_sec": target_only.wall_time_std_sec,
                "tokens_per_sec_std": target_only.tokens_per_sec_std,
                "model_load_sec": model_load_sec,
            },
            "speculative_by_gamma": speculative_by_gamma,
            "speculative_runs_by_gamma": speculative_runs_by_gamma,
            "speculative_stats_by_gamma": speculative_stats_by_gamma,
            "comparison_by_gamma": comparisons,
            "correctness_by_gamma": correctness_by_gamma,
            "measurement_cycles": interleaved.cycle_orders,
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark_gamma_sweep",
    )
    return payload, output_path


def analyze_transformers_draft_verify_tradeoff_config(
    config: TransformersRunConfig,
    *,
    gamma_values: list[int],
    benchmark_warmup_runs: int = 1,
    benchmark_repeat_runs: int = 3,
    breakdown_warmup_runs: int = 1,
    breakdown_prefix_token_count: int = 64,
    output_dir: str | Path = "outputs/analyses",
) -> tuple[dict, Path]:
    if config.sampling.strategy != "greedy":
        raise ValueError(
            "Draft verify tradeoff analysis currently supports only greedy decoding."
        )
    if config.decode.target_verify_mode != "cached_batched":
        raise ValueError(
            "Draft verify tradeoff analysis currently expects "
            "decode.target_verify_mode='cached_batched'."
        )

    normalized_gammas = _normalize_gamma_values(gamma_values)
    benchmark_payload, benchmark_output_path = benchmark_transformers_gamma_sweep_config(
        config,
        gamma_values=normalized_gammas,
        warmup_runs=benchmark_warmup_runs,
        repeat_runs=benchmark_repeat_runs,
        output_dir=Path(output_dir) / "benchmarks",
    )

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)
    shadow_draft_config = replace(config.draft_model, compile_enabled=False)
    shadow_started = time.perf_counter()
    shadow_draft = HFModelAdapter.from_pretrained(shadow_draft_config)
    shadow_model_load_sec = time.perf_counter() - shadow_started

    try:
        draft_supports_rewind = draft.start_session(prompt_ids).supports_rewind
        analysis_by_gamma: dict[str, dict] = {}
        replay_token_counts_needed: set[int] = set()
        catchup_token_counts_needed: set[int] = set()
        counts_by_gamma: dict[str, dict] = {}

        for gamma in normalized_gammas:
            decode_config = replace(config.decode, gamma=gamma)
            decoder = SpeculativeDecoder(
                draft,
                target,
                decode_config=decode_config,
                sampling_config=config.sampling,
                seed=config.seed,
            )
            for _ in range(breakdown_warmup_runs):
                _synchronize_cuda()
                decoder.generate(prompt_ids, collect_traces=False)
                _synchronize_cuda()

            _synchronize_cuda()
            result = decoder.generate(prompt_ids, collect_traces=True)
            _synchronize_cuda()
            operation_counts = _derive_draft_operation_counts(
                result,
                draft_supports_rewind=draft_supports_rewind,
            )
            counts_by_gamma[str(gamma)] = operation_counts
            replay_token_counts_needed.update(
                int(token_count_text)
                for token_count_text in operation_counts["rejection_replay_token_histogram"]
            )
            if operation_counts["all_accepted_catchup_calls"] > 0:
                catchup_token_counts_needed.add(2)
            analysis_by_gamma[str(gamma)] = {
                "target_model_calls": result.metrics.target_model_calls,
                "target_verify_calls": max(0, result.metrics.target_model_calls - 1),
                "draft_model_calls": result.metrics.draft_model_calls,
                "acceptance_rate": result.metrics.acceptance_rate,
                "tokens_per_target_call": result.metrics.tokens_per_target_call,
                "operation_counts": operation_counts,
            }

        shadow_operation_costs = {
            "append_token_1": asdict(
                probe_hf_session_forward_breakdown(
                    shadow_draft,
                    base_text=config.prompt,
                    role="draft_shadow",
                    prefix_token_count=breakdown_prefix_token_count,
                    token_count=1,
                    operation_name="append_token",
                    warmup_iterations=1,
                    measure_iterations=3,
                )
            )
        }
        for token_count in sorted(replay_token_counts_needed | catchup_token_counts_needed):
            shadow_operation_costs[f"append_tokens_{token_count}"] = asdict(
                probe_hf_session_forward_breakdown(
                    shadow_draft,
                    base_text=config.prompt,
                    role="draft_shadow",
                    prefix_token_count=breakdown_prefix_token_count,
                    token_count=token_count,
                    operation_name="append_tokens",
                    warmup_iterations=1,
                    measure_iterations=3,
                )
            )

        shadow_decoder_layer_cost_ms = _build_shadow_decoder_layer_cost_ms(shadow_operation_costs)
        for gamma_text, entry in analysis_by_gamma.items():
            operation_counts = counts_by_gamma[gamma_text]
            estimated_by_label = _estimate_draft_decoder_layer_time_ms_by_label(
                operation_counts,
                shadow_decoder_layer_cost_ms=shadow_decoder_layer_cost_ms,
            )
            entry["draft_decoder_layer_time_ms_by_label"] = estimated_by_label
            entry["draft_decoder_layer_time_ms_total"] = round(sum(estimated_by_label.values()), 6)
            entry["shadow_operation_cost_ms"] = shadow_decoder_layer_cost_ms
    finally:
        _release_models(draft, target, shadow_draft)

    baseline_gamma_text = str(normalized_gammas[0])
    tradeoff_vs_baseline = _build_draft_verify_tradeoff_vs_baseline(
        analysis_by_gamma,
        baseline_gamma_text=baseline_gamma_text,
    )

    payload = {
        "config": {
            "runtime": config.runtime,
            "prompt": config.prompt,
            "prompt_length_tokens": len(prompt_ids),
            "gamma_values": normalized_gammas,
            **_shared_generation_config_payload(config),
            "benchmark_warmup_runs": benchmark_warmup_runs,
            "benchmark_repeat_runs": benchmark_repeat_runs,
            "breakdown_warmup_runs": breakdown_warmup_runs,
            "breakdown_prefix_token_count": breakdown_prefix_token_count,
            "draft_model": config.draft_model.model_name,
            "target_model": config.target_model.model_name,
            "draft_cache_implementation": config.draft_model.cache_implementation,
            "target_cache_implementation": config.target_model.cache_implementation,
            "draft_compile_enabled": config.draft_model.compile_enabled,
            "draft_compile_backend": config.draft_model.compile_backend,
            "draft_compile_mode": config.draft_model.compile_mode,
            "target_compile_enabled": config.target_model.compile_enabled,
            "target_compile_backend": config.target_model.compile_backend,
            "target_compile_mode": config.target_model.compile_mode,
            "draft_supports_rewind": draft_supports_rewind,
            "shadow_draft_compile_enabled": shadow_draft_config.compile_enabled,
            "analysis_style": "benchmark_gamma_sweep_plus_shadow_draft_forward_breakdown",
        },
        "benchmark_artifact_path": str(benchmark_output_path),
        "benchmark": benchmark_payload,
        "draft_breakdown_by_gamma": analysis_by_gamma,
        "tradeoff_vs_baseline": tradeoff_vs_baseline,
        "analysis_model_load_sec": model_load_sec,
        "shadow_draft_model_load_sec": shadow_model_load_sec,
        "shadow_operation_breakdown_costs": shadow_operation_costs,
    }
    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="draft_verify_tradeoff_analysis",
    )
    return payload, output_path


def analyze_transformers_round_traces_config(
    config: TransformersRunConfig,
    *,
    warmup_runs: int = 1,
    output_dir: str | Path = "outputs/analysis",
) -> tuple[dict, Path]:
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=config.decode,
        sampling_config=config.sampling,
        seed=config.seed,
    )

    try:
        for _ in range(warmup_runs):
            _synchronize_cuda()
            decoder.generate(prompt_ids, collect_traces=False)
            _synchronize_cuda()

        _reset_peak_memory_stats()
        _synchronize_cuda()
        started = time.perf_counter()
        result = decoder.generate(prompt_ids, collect_traces=True)
        _synchronize_cuda()
        elapsed = time.perf_counter() - started

        payload = {
            "config": {
                "runtime": config.runtime,
                "prompt": config.prompt,
                "prompt_length_tokens": len(prompt_ids),
                "gamma": config.decode.gamma,
                **_shared_generation_config_payload(config),
                "warmup_runs": warmup_runs,
                "draft_model": config.draft_model.model_name,
                "target_model": config.target_model.model_name,
                "draft_cache_implementation": config.draft_model.cache_implementation,
                "draft_compile_enabled": config.draft_model.compile_enabled,
                "draft_compile_backend": config.draft_model.compile_backend,
                "draft_compile_mode": config.draft_model.compile_mode,
                "target_cache_implementation": config.target_model.cache_implementation,
                "target_compile_enabled": config.target_model.compile_enabled,
                "target_compile_backend": config.target_model.compile_backend,
                "target_compile_mode": config.target_model.compile_mode,
                "analysis_style": "single_run_round_trace_analysis",
            },
            "model_load_sec": round(model_load_sec, 6),
            "speculative": {
                "generated_tokens": len(result.generated_token_ids),
                "wall_time_sec": round(elapsed, 6),
                "tokens_per_sec": round(
                    len(result.generated_token_ids) / elapsed if elapsed > 0 else 0.0,
                    6,
                ),
                "target_model_calls": result.metrics.target_model_calls,
                "draft_model_calls": result.metrics.draft_model_calls,
                "acceptance_rate": round(result.metrics.acceptance_rate, 6),
                "tokens_per_target_call": round(result.metrics.tokens_per_target_call, 6),
                "peak_gpu_memory_gb": _read_peak_gpu_memory_gb(),
                "generated_text_preview": result.text[:240],
            },
            "round_trace_analysis": _analyze_round_traces(result),
        }
    finally:
        _release_models(draft, target)

    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="round_trace_analysis",
    )
    return payload, output_path


def calibrate_transformers_acceptance_model_config(
    config: TransformersRunConfig,
    *,
    max_decoder_layers: list[int] | None = None,
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    gap_bin_width: float = 0.5,
    max_gap: float = 8.0,
    smoothing_alpha: float = 2.0,
    min_bin_samples: int = 4,
    min_step_samples: int = 4,
    low_accept_max_accepted_tokens: int = 1,
    output_dir: str | Path = "outputs/analysis",
) -> tuple[dict, Path]:
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")

    draft_variants = (
        {"base_draft": config.draft_model}
        if not max_decoder_layers
        else _build_draft_layer_sweep_variant_model_configs(
            config.draft_model,
            max_decoder_layers=_normalize_positive_int_values(
                max_decoder_layers,
                value_label="layers",
            ),
        )
    )
    started = time.perf_counter()
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)
    builder = GapAcceptanceCalibrationBuilder(
        gap_bin_width=gap_bin_width,
        max_gap=max_gap,
        smoothing_alpha=smoothing_alpha,
        min_bin_samples=min_bin_samples,
        min_step_samples=min_step_samples,
        low_accept_max_accepted_tokens=low_accept_max_accepted_tokens,
    )
    collection_summary: dict[str, dict[str, object]] = {}

    try:
        for variant_name, draft_model_config in draft_variants.items():
            draft = HFModelAdapter.from_pretrained(draft_model_config)
            layer_variant_label = resolve_draft_layer_variant_label(draft)
            decoder = SpeculativeDecoder(
                draft,
                target,
                decode_config=config.decode,
                sampling_config=config.sampling,
                seed=config.seed,
            )
            variant_results: list[GenerationResult] = []
            try:
                for _ in range(warmup_runs):
                    _synchronize_cuda()
                    decoder.generate(prompt_ids, collect_traces=False)
                    _synchronize_cuda()
                for _ in range(repeat_runs):
                    _synchronize_cuda()
                    result = decoder.generate(
                        prompt_ids,
                        collect_traces=True,
                        collect_greedy_proposal_logit_gaps=True,
                    )
                    _synchronize_cuda()
                    variant_results.append(result)
                    builder.add_generation_result(
                        result,
                        layer_variant_label=layer_variant_label,
                    )
            finally:
                _release_models(draft)

            total_rounds = sum(len(result.round_traces) for result in variant_results)
            speculative_rounds = sum(
                sum(trace.round_mode == "speculative" for trace in result.round_traces)
                for result in variant_results
            )
            verified_gap_examples = sum(
                sum(len(trace.acceptance_probabilities) for trace in result.round_traces)
                for result in variant_results
            )
            collection_summary[variant_name] = {
                "layer_variant_label": layer_variant_label,
                "max_decoder_layers": draft_model_config.max_decoder_layers,
                "run_count": repeat_runs,
                "round_count": total_rounds,
                "speculative_round_count": speculative_rounds,
                "verified_gap_example_count": verified_gap_examples,
                "acceptance_rate_mean": round(
                    _mean(result.metrics.acceptance_rate for result in variant_results),
                    6,
                ),
                "draft_model_calls_mean": _rounded_mean(
                    result.metrics.draft_model_calls for result in variant_results
                ),
                "target_model_calls_mean": _rounded_mean(
                    result.metrics.target_model_calls for result in variant_results
                ),
            }
    finally:
        _release_models(target)

    calibration_payload = builder.build_payload()
    payload = {
        "config": {
            "runtime": config.runtime,
            "prompt": config.prompt,
            "prompt_length_tokens": len(prompt_ids),
            **_shared_generation_config_payload(config),
            "warmup_runs": warmup_runs,
            "repeat_runs": repeat_runs,
            "draft_model": config.draft_model.model_name,
            "target_model": config.target_model.model_name,
            "analysis_style": "acceptance_calibration_from_round_traces",
        },
        "model_load_sec": round(model_load_sec, 6),
        "draft_variants": collection_summary,
        "calibration": calibration_payload,
    }
    output_path = _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="acceptance_calibration",
    )
    return payload, output_path


def fit_transformers_learned_round_controller_config(
    config: TransformersRunConfig,
    *,
    prompts: Sequence[str] | None = None,
    warmup_runs: int = 1,
    repeat_runs: int = 1,
    model_type: LearnedRoundControllerModelType = "linear",
    total_length_target_mode: LearnedRoundControllerTotalLengthTargetMode = "gain_vs_stop",
    total_length_training_style: LearnedRoundControllerTotalLengthTrainingStyle = (
        "action_selector"
    ),
    total_length_selector_regret_weight: float = (
        LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT
    ),
    hidden_dim: int = 8,
    epochs: int = 200,
    learning_rate: float = 0.05,
    validation_fraction: float = 0.25,
    output_dir: str | Path = "outputs/analysis/learned_round_controller",
) -> tuple[dict, Path, Path]:
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")
    if repeat_runs <= 0:
        raise ValueError("repeat_runs must be > 0")
    round_selection_mode = config.decode.proposal_cost_model_round_selection_mode
    if round_selection_mode not in {"learned_binary", "learned_total_length"}:
        raise ValueError(
            "fit_transformers_learned_round_controller_config requires "
            "decode.proposal_cost_model_round_selection_mode to be one of: "
            "learned_binary, learned_total_length."
        )

    prompt_texts = [prompt.strip() for prompt in (prompts or [config.prompt]) if prompt.strip()]
    if not prompt_texts:
        raise ValueError("Provide at least one non-empty prompt for learned-controller fitting.")

    collection_decode_config = replace(
        config.decode,
        proposal_logit_gap_threshold=None,
        proposal_logit_gap_start_step=1,
        proposal_cost_model_controller=False,
        proposal_cost_model_round_start_target_only_gate=False,
    )
    collect_controller_training_timings = (
        round_selection_mode == "learned_total_length"
        and total_length_target_mode in {"runtime_aligned", "wall_clock_aligned"}
    )

    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    target_only_step_measurement: dict[str, object] | None = None
    if (
        round_selection_mode == "learned_total_length"
        and total_length_target_mode == "wall_clock_aligned"
    ):
        measured_target_only_step_ms, target_only_step_measurement = (
            _estimate_target_only_step_ms_from_prompt_set(
                target=target,
                prompt_texts=prompt_texts,
                decode_config=collection_decode_config,
                sampling_config=config.sampling,
                seed=config.seed,
                warmup_runs=warmup_runs,
                repeat_runs=repeat_runs,
            )
        )
        collection_decode_config = replace(
            collection_decode_config,
            proposal_cost_model_target_only_step_ms=measured_target_only_step_ms,
        )
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=collection_decode_config,
        sampling_config=config.sampling,
        seed=config.seed,
    )
    collected_results: list[GenerationResult] = []
    per_prompt_summary: dict[str, dict[str, object]] = {}
    draft_layer_variant_label = resolve_draft_layer_variant_label(draft)

    try:
        for prompt_index, prompt_text in enumerate(prompt_texts, start=1):
            prompt_ids = target.encode(prompt_text)
            for _ in range(warmup_runs):
                _synchronize_cuda()
                decoder.generate(prompt_ids, collect_traces=False)
                _synchronize_cuda()

            prompt_results: list[GenerationResult] = []
            for _ in range(repeat_runs):
                _synchronize_cuda()
                result = decoder.generate(
                    prompt_ids,
                    collect_traces=True,
                    collect_greedy_proposal_logit_gaps=True,
                    collect_controller_training_timings=collect_controller_training_timings,
                )
                _synchronize_cuda()
                prompt_results.append(result)
                collected_results.append(result)

            per_prompt_summary[f"prompt_{prompt_index}"] = {
                "prompt_preview": prompt_text[:120],
                "prompt_length_tokens": len(prompt_ids),
                "run_count": repeat_runs,
                "round_count": sum(len(result.round_traces) for result in prompt_results),
                "acceptance_rate_mean": round(
                    _mean(result.metrics.acceptance_rate for result in prompt_results),
                    6,
                ),
                "draft_model_calls_mean": _rounded_mean(
                    result.metrics.draft_model_calls for result in prompt_results
                ),
                "target_model_calls_mean": _rounded_mean(
                    result.metrics.target_model_calls for result in prompt_results
                ),
            }
    finally:
        _release_models(draft, target)

    eos_token_id = target.eos_token_id
    acceptance_model: GapAcceptanceCalibrationModel | None = None
    if round_selection_mode == "learned_total_length":
        calibration_path = collection_decode_config.proposal_cost_model_acceptance_calibration_path
        if calibration_path is None:
            raise ValueError(
                "decode.proposal_cost_model_acceptance_calibration_path is required for "
                "learned_total_length fitting."
            )
        acceptance_model = GapAcceptanceCalibrationModel.load(calibration_path)

    if round_selection_mode == "learned_total_length":
        examples = build_learned_round_controller_total_length_examples(
            results=collected_results,
            decode_config=collection_decode_config,
            eos_token_id=eos_token_id,
            acceptance_calibration_model=acceptance_model,
            draft_layer_variant_label=draft_layer_variant_label,
        )
        artifact = fit_learned_round_controller_total_length(
            examples=examples,
            model_type=model_type,
            target_mode=total_length_target_mode,
            training_style=total_length_training_style,
            selector_regret_weight=total_length_selector_regret_weight,
            hidden_dim=hidden_dim,
            seed=config.seed,
            epochs=epochs,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
        )
    else:
        examples = build_learned_round_controller_examples(
            results=collected_results,
            decode_config=collection_decode_config,
            eos_token_id=eos_token_id,
        )
        artifact = fit_learned_round_controller(
            examples=examples,
            model_type=model_type,
            hidden_dim=hidden_dim,
            seed=config.seed,
            epochs=epochs,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
        )

    timestamp_text = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if round_selection_mode == "learned_total_length":
        dataset_payload = build_learned_round_controller_total_length_dataset_payload(
            examples=examples,
            model_type=model_type,
            target_mode=total_length_target_mode,
            training_style=total_length_training_style,
            selector_regret_weight=total_length_selector_regret_weight,
        )
    else:
        dataset_payload = build_learned_round_controller_dataset_payload(
            examples=examples,
            model_type=model_type,
        )
    dataset_path = _build_unique_json_output_path(
        output_dir=output_dir,
        filename_prefix="learned_round_controller_dataset",
        timestamp_text=timestamp_text,
    )
    dataset_path.write_text(
        json.dumps(dataset_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    artifact_path = _build_unique_json_output_path(
        output_dir=output_dir,
        filename_prefix="learned_round_controller_artifact",
        timestamp_text=timestamp_text,
    )
    artifact.save(artifact_path)

    payload = {
        "config": {
            "runtime": config.runtime,
            "prompt": config.prompt,
            **_shared_generation_config_payload(config),
            "round_selection_mode": round_selection_mode,
            "warmup_runs": warmup_runs,
            "repeat_runs": repeat_runs,
            "model_type": model_type,
            "total_length_target_mode": (
                total_length_target_mode
                if round_selection_mode == "learned_total_length"
                else None
            ),
            "total_length_training_style": (
                total_length_training_style
                if round_selection_mode == "learned_total_length"
                else None
            ),
            "total_length_selector_regret_weight": (
                total_length_selector_regret_weight
                if round_selection_mode == "learned_total_length"
                else None
            ),
            "collect_controller_training_timings": collect_controller_training_timings,
            "hidden_dim": hidden_dim if model_type == "mlp" else None,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "validation_fraction": validation_fraction,
            "analysis_style": "learned_round_controller_fit_from_round_traces",
        },
        "collection_decode_config": _shared_generation_config_payload(
            TransformersRunConfig(
                runtime=config.runtime,
                draft_model=config.draft_model,
                target_model=config.target_model,
                decode=collection_decode_config,
                sampling=config.sampling,
                prompt=config.prompt,
                seed=config.seed,
            )
        ),
        "target_only_step_measurement": target_only_step_measurement,
        "model_load_sec": round(model_load_sec, 6),
        "prompt_count": len(prompt_texts),
        "prompt_runs": per_prompt_summary,
        "collection_summary": {
            "generation_count": len(collected_results),
            "example_count": len(examples),
            "draft_layer_variant_label": draft_layer_variant_label,
            "target_only_step_ms_for_fit": (
                collection_decode_config.proposal_cost_model_target_only_step_ms
            ),
            "target_only_step_ms_source": (
                "measured_prompt_set"
                if target_only_step_measurement is not None
                else (
                    "configured"
                    if collection_decode_config.proposal_cost_model_target_only_step_ms
                    is not None
                    else None
                )
            ),
            "acceptance_rate_mean": round(
                _mean(result.metrics.acceptance_rate for result in collected_results),
                6,
            ),
            "draft_model_calls_mean": _rounded_mean(
                result.metrics.draft_model_calls for result in collected_results
            ),
            "target_model_calls_mean": _rounded_mean(
                result.metrics.target_model_calls for result in collected_results
            ),
            "speculative_round_count_total": sum(
                sum(trace.round_mode == "speculative" for trace in result.round_traces)
                for result in collected_results
            ),
            "timed_target_verify_round_count": sum(
                sum(
                    1
                    for trace in result.round_traces
                    if trace.target_verify_runtime_ms is not None
                )
                for result in collected_results
            ),
        },
        "training_summary": artifact.training_summary,
        "artifact_path": str(artifact_path),
        "dataset_path": str(dataset_path),
    }
    output_path = _build_unique_json_output_path(
        output_dir=output_dir,
        filename_prefix="learned_round_controller_fit",
        timestamp_text=timestamp_text,
    )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, output_path, artifact_path


def profile_transformers_config(
    config: TransformersRunConfig,
    *,
    mode: ProfileMode = "both",
    warmup_runs: int = 1,
    output_dir: str | Path = "outputs/profiles",
) -> tuple[dict, Path]:
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0")
    if mode not in {"target_only", "speculative", "both"}:
        raise ValueError("mode must be one of: target_only, speculative, both")

    prompt_length_tokens = _measure_prompt_length_tokens(config)
    payload = {
        "config": {
            "runtime": config.runtime,
            "prompt": config.prompt,
            "prompt_length_tokens": prompt_length_tokens,
            "gamma": config.decode.gamma,
            **_shared_generation_config_payload(config),
            "target_only_reference_kernel": resolve_target_only_reference_kernel(config.decode),
            "draft_cache_implementation": config.draft_model.cache_implementation,
            "draft_compile_enabled": config.draft_model.compile_enabled,
            "draft_compile_backend": config.draft_model.compile_backend,
            "draft_compile_mode": config.draft_model.compile_mode,
            "target_cache_implementation": config.target_model.cache_implementation,
            "target_compile_enabled": config.target_model.compile_enabled,
            "target_compile_backend": config.target_model.compile_backend,
            "target_compile_mode": config.target_model.compile_mode,
            "mode": mode,
            "warmup_runs": warmup_runs,
        }
    }

    if mode in {"target_only", "both"}:
        payload["target_only"] = _profile_target_only(config, warmup_runs=warmup_runs)
    if mode in {"speculative", "both"}:
        payload["speculative"] = _profile_speculative(config, warmup_runs=warmup_runs)

    output_path = _write_profile_payload(payload, output_dir=output_dir)
    return payload, output_path


def _benchmark_target_only(
    config: TransformersRunConfig,
    *,
    warmup_runs: int,
    repeat_runs: int,
) -> BenchmarkScenario:
    started = time.perf_counter()
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    prompt_ids = target.encode(config.prompt)

    def run_once() -> GenerationResult:
        return generate_autoregressive_result(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
        )

    try:
        scenario = _run_benchmark_scenario(
            mode="target_only",
            run_once=run_once,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        return BenchmarkScenario(
            summary=scenario.summary,
            runs=scenario.runs,
            wall_time_std_sec=scenario.wall_time_std_sec,
            tokens_per_sec_std=scenario.tokens_per_sec_std,
            model_load_sec=model_load_sec,
        )
    finally:
        _release_models(target)


def _profile_target_only(
    config: TransformersRunConfig,
    *,
    warmup_runs: int,
) -> dict:
    target = HFModelAdapter.from_pretrained(config.target_model)
    prompt_ids = target.encode(config.prompt)

    def run_once() -> GenerationResult:
        return generate_autoregressive_result(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
        )

    try:
        return _run_profiled_scenario(
            mode="target_only",
            run_once=run_once,
            warmup_runs=warmup_runs,
        )
    finally:
        _release_models(target)


def _benchmark_speculative(
    config: TransformersRunConfig,
    *,
    warmup_runs: int,
    repeat_runs: int,
) -> BenchmarkScenario:
    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=config.decode,
        sampling_config=config.sampling,
        seed=config.seed,
    )
    model_load_sec = time.perf_counter() - started

    def run_once() -> GenerationResult:
        return decoder.generate_from_text(config.prompt, collect_traces=False)

    try:
        scenario = _run_benchmark_scenario(
            mode="speculative",
            run_once=run_once,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
        )
        return BenchmarkScenario(
            summary=scenario.summary,
            runs=scenario.runs,
            wall_time_std_sec=scenario.wall_time_std_sec,
            tokens_per_sec_std=scenario.tokens_per_sec_std,
            model_load_sec=model_load_sec,
        )
    finally:
        _release_models(draft, target)


def _profile_speculative(
    config: TransformersRunConfig,
    *,
    warmup_runs: int,
) -> dict:
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=config.decode,
        sampling_config=config.sampling,
        seed=config.seed,
    )

    def run_once() -> GenerationResult:
        return decoder.generate_from_text(config.prompt, collect_traces=False)

    try:
        return _run_profiled_scenario(
            mode="speculative",
            run_once=run_once,
            warmup_runs=warmup_runs,
        )
    finally:
        _release_models(draft, target)


def _run_interleaved_benchmark_scenarios(
    scenarios: list[BenchmarkScenarioDefinition],
    *,
    warmup_runs: int,
    repeat_runs: int,
) -> InterleavedBenchmarkResult:
    for _ in range(warmup_runs):
        for scenario in scenarios:
            _synchronize_cuda()
            scenario.run_once()
            _synchronize_cuda()

    runs_by_name: dict[str, list[BenchmarkRunResult]] = {
        scenario.name: [] for scenario in scenarios
    }
    first_results: dict[str, GenerationResult] = {}
    cycle_orders: list[list[str]] = []
    for cycle_index in range(repeat_runs):
        ordered = _order_scenarios_for_cycle(scenarios, cycle_index)
        cycle_orders.append([scenario.name for scenario in ordered])
        for scenario in ordered:
            run_result, generation_result = _measure_benchmark_run(
                mode=scenario.mode,
                run_once=scenario.run_once,
            )
            runs_by_name[scenario.name].append(run_result)
            first_results.setdefault(scenario.name, generation_result)

    summarized = {
        scenario.name: BenchmarkScenario(
            summary=_summarize_benchmark_runs(runs_by_name[scenario.name]),
            runs=runs_by_name[scenario.name],
            wall_time_std_sec=_std(run.wall_time_sec for run in runs_by_name[scenario.name]),
            tokens_per_sec_std=_std(run.tokens_per_sec for run in runs_by_name[scenario.name]),
            model_load_sec=0.0,
        )
        for scenario in scenarios
    }
    return InterleavedBenchmarkResult(
        scenarios=summarized,
        first_results=first_results,
        cycle_orders=cycle_orders,
    )


def _run_benchmark_scenario(
    *,
    mode: str,
    run_once,
    warmup_runs: int,
    repeat_runs: int,
) -> BenchmarkScenario:
    scenario, _ = _run_benchmark_scenario_with_first_result(
        mode=mode,
        run_once=run_once,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
    )
    return scenario


def _run_benchmark_scenario_with_first_result(
    *,
    mode: str,
    run_once,
    warmup_runs: int,
    repeat_runs: int,
) -> tuple[BenchmarkScenario, GenerationResult]:
    for _ in range(warmup_runs):
        _synchronize_cuda()
        run_once()
        _synchronize_cuda()

    runs: list[BenchmarkRunResult] = []
    first_result: GenerationResult | None = None
    for _ in range(repeat_runs):
        run_result, generation_result = _measure_benchmark_run(mode=mode, run_once=run_once)
        runs.append(run_result)
        if first_result is None:
            first_result = generation_result

    if first_result is None:
        raise ValueError("Expected at least one measured benchmark run.")

    return (
        BenchmarkScenario(
            summary=_summarize_benchmark_runs(runs),
            runs=runs,
            wall_time_std_sec=_std(run.wall_time_sec for run in runs),
            tokens_per_sec_std=_std(run.tokens_per_sec for run in runs),
            model_load_sec=0.0,
        ),
        first_result,
    )


def _run_profiled_scenario(
    *,
    mode: str,
    run_once,
    warmup_runs: int,
) -> dict:
    for _ in range(warmup_runs):
        _synchronize_cuda()
        run_once()
        _synchronize_cuda()

    _reset_peak_memory_stats()
    with profiling_session(synchronize_cuda_by_default=False) as profiler:
        _synchronize_cuda()
        started = time.perf_counter()
        result = run_once()
        _synchronize_cuda()
        elapsed = time.perf_counter() - started

    return {
        "mode": mode,
        "generated_tokens": len(result.generated_token_ids),
        "wall_time_sec": elapsed,
        "tokens_per_sec": len(result.generated_token_ids) / elapsed if elapsed > 0 else 0.0,
        "target_model_calls": result.metrics.target_model_calls,
        "draft_model_calls": result.metrics.draft_model_calls,
        "acceptance_rate": (
            result.metrics.acceptance_rate if mode == "speculative" else None
        ),
        "tokens_per_target_call": result.metrics.tokens_per_target_call,
        "peak_gpu_memory_gb": _read_peak_gpu_memory_gb(),
        "generated_text_preview": result.text[:240],
        "profile": profiler.build_payload(total_wall_time_sec=elapsed),
    }


def _derive_draft_operation_counts(
    result: GenerationResult,
    *,
    draft_supports_rewind: bool,
) -> dict:
    traces = result.round_traces
    proposal_append_token_calls = sum(
        max(0, len(trace.draft_token_ids) - 1) for trace in traces
    )
    rejection_rounds = [trace for trace in traces if trace.correction_token_id is not None]
    rejection_replay_histogram: dict[str, int] = {}
    for trace in rejection_rounds:
        replay_token_count = int((trace.rejection_index or 0) + 1)
        key = str(replay_token_count)
        rejection_replay_histogram[key] = rejection_replay_histogram.get(key, 0) + 1

    all_accepted_extra_rounds = sum(trace.extra_token_id is not None for trace in traces)
    final_round_skipped_catchup = bool(traces and traces[-1].extra_token_id is not None)
    catchup_calls = max(0, all_accepted_extra_rounds - int(final_round_skipped_catchup))
    target_only_rounds = sum(trace.target_only_token_id is not None for trace in traces)
    final_round_skipped_target_only_catchup = bool(
        traces and traces[-1].target_only_token_id is not None
    )
    return {
        "proposal_append_token_calls": proposal_append_token_calls,
        "rejection_rounds": len(rejection_rounds),
        "rejection_path_label": (
            "draft.rejection_recovery_append_token"
            if draft_supports_rewind
            else "draft.rejection_replay_append_tokens"
        ),
        "rejection_replay_token_histogram": rejection_replay_histogram,
        "all_accepted_extra_rounds": all_accepted_extra_rounds,
        "all_accepted_catchup_calls": catchup_calls,
        "final_round_skipped_catchup": final_round_skipped_catchup,
        "target_only_rounds": target_only_rounds,
        "target_only_catchup_calls": max(
            0,
            target_only_rounds - int(final_round_skipped_target_only_catchup),
        ),
        "final_round_skipped_target_only_catchup": (
            final_round_skipped_target_only_catchup
        ),
        "round_count": len(traces),
    }


def _build_decoder_layer_time_ms_by_label(
    group_stats_by_label: dict[str, list],
) -> dict[str, float]:
    return {
        label: round(_decoder_layer_time_ms(group_stats), 6)
        for label, group_stats in group_stats_by_label.items()
    }


def _decoder_layer_time_ms(group_stats: list) -> float:
    for stat in group_stats:
        if stat.name == "decoder_layers_total":
            return stat.total_wall_time_sec * 1000.0
    return 0.0


def _total_decoder_layer_time_ms(group_stats_by_label: dict[str, list]) -> float:
    return round(
        sum(_decoder_layer_time_ms(group_stats) for group_stats in group_stats_by_label.values()),
        6,
    )


def _build_draft_verify_tradeoff_vs_baseline(
    analysis_by_gamma: dict[str, dict],
    *,
    baseline_gamma_text: str,
) -> dict[str, dict]:
    baseline = analysis_by_gamma[baseline_gamma_text]
    baseline_verify_calls = int(baseline["target_verify_calls"])
    baseline_layer_total_ms = float(baseline["draft_decoder_layer_time_ms_total"])
    baseline_layer_by_label = {
        label: float(value)
        for label, value in baseline["draft_decoder_layer_time_ms_by_label"].items()
    }
    comparisons: dict[str, dict] = {}
    for gamma_text, payload in analysis_by_gamma.items():
        current_verify_calls = int(payload["target_verify_calls"])
        current_layer_total_ms = float(payload["draft_decoder_layer_time_ms_total"])
        saved_verify_calls = baseline_verify_calls - current_verify_calls
        extra_layer_ms = current_layer_total_ms - baseline_layer_total_ms
        label_deltas = {
            label: round(
                float(payload["draft_decoder_layer_time_ms_by_label"].get(label, 0.0))
                - baseline_layer_by_label.get(label, 0.0),
                6,
            )
            for label in sorted(
                set(payload["draft_decoder_layer_time_ms_by_label"]) | set(baseline_layer_by_label)
            )
        }
        comparisons[gamma_text] = {
            "baseline_gamma": int(baseline_gamma_text),
            "saved_target_verify_calls_vs_baseline": saved_verify_calls,
            "extra_draft_decoder_layer_time_ms_vs_baseline": round(extra_layer_ms, 6),
            "extra_draft_decoder_layer_time_ms_per_saved_target_verify": (
                round(extra_layer_ms / saved_verify_calls, 6)
                if saved_verify_calls > 0
                else None
            ),
            "draft_decoder_layer_time_ms_delta_by_label": label_deltas,
        }
    return comparisons


def _build_shadow_decoder_layer_cost_ms(
    shadow_operation_costs: dict[str, dict],
) -> dict[str, float]:
    costs: dict[str, float] = {}
    for key, payload in shadow_operation_costs.items():
        group_stats = payload["module_group_stats"]
        decoder_layer_stat = next(
            (stat for stat in group_stats if stat["name"] == "decoder_layers_total"),
            None,
        )
        costs[key] = (
            float(decoder_layer_stat["avg_wall_time_sec"]) * 1000.0
            if decoder_layer_stat is not None
            else 0.0
        )
    return costs


def _estimate_draft_decoder_layer_time_ms_by_label(
    operation_counts: dict,
    *,
    shadow_decoder_layer_cost_ms: dict[str, float],
) -> dict[str, float]:
    proposal_calls = int(operation_counts["proposal_append_token_calls"])
    catchup_calls = int(operation_counts["all_accepted_catchup_calls"])
    target_only_catchup_calls = int(operation_counts.get("target_only_catchup_calls", 0))
    estimated = {
        "draft.proposal_append_token": round(
            proposal_calls * shadow_decoder_layer_cost_ms.get("append_token_1", 0.0),
            6,
        ),
        "draft.all_accepted_catchup_append_tokens": round(
            catchup_calls * shadow_decoder_layer_cost_ms.get("append_tokens_2", 0.0),
            6,
        ),
        "draft.target_only_catchup_append_token": round(
            target_only_catchup_calls * shadow_decoder_layer_cost_ms.get("append_token_1", 0.0),
            6,
        ),
    }
    if operation_counts["rejection_path_label"] == "draft.rejection_recovery_append_token":
        estimated["draft.rejection_recovery_append_token"] = round(
            int(operation_counts["rejection_rounds"])
            * shadow_decoder_layer_cost_ms.get("append_token_1", 0.0),
            6,
        )
    else:
        replay_total_ms = 0.0
        for (
            token_count_text,
            call_count,
        ) in operation_counts["rejection_replay_token_histogram"].items():
            replay_total_ms += int(call_count) * shadow_decoder_layer_cost_ms.get(
                f"append_tokens_{token_count_text}",
                0.0,
            )
        estimated["draft.rejection_replay_append_tokens"] = round(replay_total_ms, 6)
    return estimated


def _analyze_round_traces(result: GenerationResult) -> dict[str, object]:
    traces = result.round_traces
    accepted_counts = [len(trace.accepted_token_ids) for trace in traces]
    proposal_lengths = [len(trace.draft_token_ids) for trace in traces]
    rejection_rounds = sum(trace.correction_token_id is not None for trace in traces)
    extra_token_rounds = sum(trace.extra_token_id is not None for trace in traces)
    transition_histogram: Counter[str] = Counter()
    for current_trace, next_trace in zip(traces, traces[1:], strict=False):
        transition_histogram[
            f"{len(current_trace.accepted_token_ids)}->{len(next_trace.accepted_token_ids)}"
        ] += 1

    max_candidate_threshold = max(
        0,
        min(
            max(accepted_counts, default=0),
            max(proposal_lengths, default=0) - 1,
        ),
    )
    low_accept_candidate_analysis = {
        str(threshold): _build_low_accept_candidate_summary(
            traces,
            max_accepted_tokens=threshold,
        )
        for threshold in range(max_candidate_threshold + 1)
    }

    return {
        "round_count": len(traces),
        "accepted_count_histogram": _stringify_counter(Counter(accepted_counts)),
        "proposal_length_histogram": _stringify_counter(Counter(proposal_lengths)),
        "round_mode_histogram": _stringify_counter(
            Counter(trace.round_mode for trace in traces)
        ),
        "gating_reason_histogram": _stringify_counter(
            Counter((trace.gating_reason or "none") for trace in traces)
        ),
        "rejection_rounds": rejection_rounds,
        "extra_token_rounds": extra_token_rounds,
        "acceptance_transition_histogram": dict(sorted(transition_histogram.items())),
        "low_accept_candidate_analysis": low_accept_candidate_analysis,
    }


def _build_low_accept_candidate_summary(
    traces: list,
    *,
    max_accepted_tokens: int,
) -> dict[str, object]:
    matching_round_indices: list[int] = []
    matching_round_indices_with_next: list[int] = []
    next_round_accepted_histogram: Counter[int] = Counter()
    next_round_full_accept_count = 0
    next_round_low_accept_count = 0

    for trace_index, trace in enumerate(traces):
        if not _is_low_accept_candidate_trace(
            trace,
            max_accepted_tokens=max_accepted_tokens,
        ):
            continue
        matching_round_indices.append(trace.round_index)
        if trace_index >= len(traces) - 1:
            continue
        matching_round_indices_with_next.append(trace.round_index)
        next_trace = traces[trace_index + 1]
        next_round_accepted_count = len(next_trace.accepted_token_ids)
        next_round_accepted_histogram[next_round_accepted_count] += 1
        if _is_full_accept_trace(next_trace):
            next_round_full_accept_count += 1
        if _is_low_accept_candidate_trace(
            next_trace,
            max_accepted_tokens=max_accepted_tokens,
        ):
            next_round_low_accept_count += 1

    matching_with_next_round = len(matching_round_indices_with_next)
    return {
        "max_accepted_tokens": max_accepted_tokens,
        "matching_rounds_total": len(matching_round_indices),
        "matching_round_indices": matching_round_indices,
        "matching_rounds_with_next_round": matching_with_next_round,
        "matching_round_indices_with_next_round": matching_round_indices_with_next,
        "trailing_matching_rounds_without_next_round": (
            len(matching_round_indices) - matching_with_next_round
        ),
        "next_round_accepted_count_histogram": _stringify_counter(
            next_round_accepted_histogram
        ),
        "next_round_full_accept_count": next_round_full_accept_count,
        "next_round_full_accept_ratio": (
            round(next_round_full_accept_count / matching_with_next_round, 6)
            if matching_with_next_round > 0
            else None
        ),
        "next_round_low_accept_count": next_round_low_accept_count,
        "next_round_low_accept_ratio": (
            round(next_round_low_accept_count / matching_with_next_round, 6)
            if matching_with_next_round > 0
            else None
        ),
    }


def _is_low_accept_candidate_trace(trace, *, max_accepted_tokens: int) -> bool:
    return (
        trace.correction_token_id is not None
        and len(trace.accepted_token_ids) <= max_accepted_tokens
    )


def _is_full_accept_trace(trace) -> bool:
    return (
        trace.correction_token_id is None
        and len(trace.accepted_token_ids) == len(trace.draft_token_ids)
    )


def _stringify_counter(counter: Counter) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter)}


def _write_benchmark_payload(payload: dict, *, output_dir: str | Path) -> Path:
    return _write_benchmark_payload_with_prefix(
        payload,
        output_dir=output_dir,
        filename_prefix="benchmark",
    )


def _write_benchmark_payload_with_prefix(
    payload: dict,
    *,
    output_dir: str | Path,
    filename_prefix: str,
) -> Path:
    output_path = _build_unique_json_output_path(
        output_dir=output_dir,
        filename_prefix=filename_prefix,
    )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _write_profile_payload(payload: dict, *, output_dir: str | Path) -> Path:
    output_path = _build_unique_json_output_path(
        output_dir=output_dir,
        filename_prefix="profile",
    )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _build_unique_json_output_path(
    *,
    output_dir: str | Path,
    filename_prefix: str,
    timestamp_text: str | None = None,
) -> Path:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    resolved_timestamp = timestamp_text or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_root / f"{filename_prefix}_{resolved_timestamp}.json"
    collision_index = 1
    while output_path.exists():
        output_path = output_root / (
            f"{filename_prefix}_{resolved_timestamp}_{collision_index}.json"
        )
        collision_index += 1
    return output_path


def _release_models(*models) -> None:
    for model in models:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _synchronize_cuda() -> None:
    if not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_index)


def _estimate_target_only_step_ms_from_prompt_set(
    *,
    target: HFModelAdapter,
    prompt_texts: Sequence[str],
    decode_config: DecodeConfig,
    sampling_config,
    seed: int | None,
    warmup_runs: int,
    repeat_runs: int,
) -> tuple[float, dict[str, object]]:
    prompt_measurements: dict[str, dict[str, object]] = {}
    aggregate_wall_time_ms = 0.0
    aggregate_generated_tokens = 0

    for prompt_index, prompt_text in enumerate(prompt_texts, start=1):
        prompt_ids = target.encode(prompt_text)

        def run_once(prompt_ids=prompt_ids) -> GenerationResult:
            return generate_autoregressive_result(
                target,
                prompt_ids,
                decode_config=decode_config,
                sampling_config=sampling_config,
                seed=seed,
            )

        for _ in range(warmup_runs):
            _synchronize_cuda()
            run_once()
            _synchronize_cuda()

        run_payloads: list[dict[str, float | int]] = []
        prompt_wall_time_ms = 0.0
        prompt_generated_tokens = 0
        for _ in range(repeat_runs):
            _synchronize_cuda()
            started = time.perf_counter()
            result = run_once()
            _synchronize_cuda()
            elapsed_sec = time.perf_counter() - started
            generated_tokens = len(result.generated_token_ids)
            elapsed_ms = elapsed_sec * 1000.0
            step_ms = elapsed_ms / generated_tokens if generated_tokens > 0 else 0.0
            run_payloads.append(
                {
                    "wall_time_sec": round(elapsed_sec, 6),
                    "generated_tokens": generated_tokens,
                    "target_only_step_ms": round(step_ms, 6),
                }
            )
            prompt_wall_time_ms += elapsed_ms
            prompt_generated_tokens += generated_tokens
            aggregate_wall_time_ms += elapsed_ms
            aggregate_generated_tokens += generated_tokens

        prompt_measurements[f"prompt_{prompt_index}"] = {
            "prompt_preview": prompt_text[:120],
            "prompt_length_tokens": len(prompt_ids),
            "run_count": repeat_runs,
            "aggregate_wall_time_ms": round(prompt_wall_time_ms, 6),
            "aggregate_generated_tokens": prompt_generated_tokens,
            "aggregate_target_only_step_ms": (
                round(prompt_wall_time_ms / prompt_generated_tokens, 6)
                if prompt_generated_tokens > 0
                else None
            ),
            "runs": run_payloads,
        }

    if aggregate_generated_tokens <= 0:
        raise RuntimeError(
            "Wall-clock aligned fitting requires target-only generations with at least "
            "one emitted token."
        )

    estimated_target_only_step_ms = aggregate_wall_time_ms / aggregate_generated_tokens
    return estimated_target_only_step_ms, {
        "estimated_target_only_step_ms": round(estimated_target_only_step_ms, 6),
        "aggregate_wall_time_ms": round(aggregate_wall_time_ms, 6),
        "aggregate_generated_tokens": aggregate_generated_tokens,
        "prompt_runs": prompt_measurements,
    }


def _reset_peak_memory_stats() -> None:
    if not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device_index)


def _read_peak_gpu_memory_gb() -> float | None:
    if not torch.cuda.is_available():
        return None
    total_bytes = 0
    for device_index in range(torch.cuda.device_count()):
        total_bytes += torch.cuda.max_memory_allocated(device_index)
    return round(total_bytes / (1024**3), 4)


def _measure_benchmark_run(
    *,
    mode: str,
    run_once,
) -> tuple[BenchmarkRunResult, GenerationResult]:
    _reset_peak_memory_stats()
    _synchronize_cuda()
    started = time.perf_counter()
    result = run_once()
    _synchronize_cuda()
    elapsed = time.perf_counter() - started
    return (
        BenchmarkRunResult(
            mode=mode,
            generated_tokens=len(result.generated_token_ids),
            wall_time_sec=elapsed,
            tokens_per_sec=(len(result.generated_token_ids) / elapsed if elapsed > 0 else 0.0),
            target_model_calls=result.metrics.target_model_calls,
            draft_model_calls=result.metrics.draft_model_calls,
            acceptance_rate=result.metrics.acceptance_rate if mode == "speculative" else None,
            tokens_per_target_call=result.metrics.tokens_per_target_call,
            peak_gpu_memory_gb=_read_peak_gpu_memory_gb(),
            generated_text_preview=result.text[:240],
        ),
        result,
    )


def _summarize_benchmark_runs(runs: list[BenchmarkRunResult]) -> BenchmarkRunResult:
    if not runs:
        raise ValueError("Expected at least one benchmark run to summarize.")
    return BenchmarkRunResult(
        mode=runs[0].mode,
        generated_tokens=_rounded_mean(run.generated_tokens for run in runs),
        wall_time_sec=_mean(run.wall_time_sec for run in runs),
        tokens_per_sec=_mean(run.tokens_per_sec for run in runs),
        target_model_calls=_rounded_mean(run.target_model_calls for run in runs),
        draft_model_calls=_rounded_mean(run.draft_model_calls for run in runs),
        acceptance_rate=_mean_optional(run.acceptance_rate for run in runs),
        tokens_per_target_call=_mean(run.tokens_per_target_call for run in runs),
        peak_gpu_memory_gb=_mean_optional(run.peak_gpu_memory_gb for run in runs),
        generated_text_preview=runs[0].generated_text_preview,
    )


def _order_scenarios_for_cycle(
    scenarios: list[BenchmarkScenarioDefinition],
    cycle_index: int,
) -> list[BenchmarkScenarioDefinition]:
    if cycle_index % 2 == 0:
        return list(scenarios)
    return list(reversed(scenarios))


def _build_correctness(
    target: HFModelAdapter,
    target_only: GenerationResult,
    speculative: GenerationResult,
) -> BenchmarkCorrectness:
    return BenchmarkCorrectness(
        token_ids_match=speculative.generated_token_ids == target_only.generated_token_ids,
        generated_text_match=(
            target.decode(speculative.generated_token_ids)
            == target.decode(target_only.generated_token_ids)
        ),
        full_text_match=speculative.text == target_only.text,
    )


def _generate_target_only_reference_result(
    target: HFModelAdapter,
    prompt_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config,
    seed: int | None,
    reference_kernel: CorrectnessReferenceKernel,
) -> GenerationResult:
    if reference_kernel == "exact_full_forward":
        return generate_autoregressive_exact_result(
            target,
            prompt_ids,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=seed,
        )
    if reference_kernel == "incremental_cached":
        return generate_autoregressive_incremental_result(
            target,
            prompt_ids,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=seed,
        )
    raise ValueError(f"Unsupported correctness reference kernel: {reference_kernel}")


def _build_target_only_reference_results(
    target: HFModelAdapter,
    prompt_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config,
    seed: int | None,
    primary_result: GenerationResult | None = None,
) -> dict[CorrectnessReferenceKernel, GenerationResult]:
    primary_reference_kernel = resolve_target_only_reference_kernel(decode_config)
    references: dict[CorrectnessReferenceKernel, GenerationResult] = {}
    if primary_result is not None:
        references[primary_reference_kernel] = primary_result

    for reference_kernel in CORRECTNESS_REFERENCE_KERNELS:
        if reference_kernel in references:
            continue
        if not isinstance(target, HFModelAdapter):
            references[reference_kernel] = references[primary_reference_kernel]
            continue
        references[reference_kernel] = _generate_target_only_reference_result(
            target,
            prompt_ids,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=seed,
            reference_kernel=reference_kernel,
        )
    return references


def _build_correctness_report(
    target: HFModelAdapter,
    *,
    target_only_by_reference: dict[CorrectnessReferenceKernel, GenerationResult],
    speculative: GenerationResult,
    primary_reference_kernel: CorrectnessReferenceKernel,
) -> BenchmarkCorrectnessReport:
    by_reference_kernel = {
        reference_kernel: _build_correctness(
            target,
            target_only,
            speculative,
        )
        for reference_kernel, target_only in target_only_by_reference.items()
    }
    primary_correctness = by_reference_kernel[primary_reference_kernel]
    return BenchmarkCorrectnessReport(
        reference_kernel=primary_reference_kernel,
        token_ids_match=primary_correctness.token_ids_match,
        generated_text_match=primary_correctness.generated_text_match,
        full_text_match=primary_correctness.full_text_match,
        by_reference_kernel=by_reference_kernel,
    )


def _build_comparison_against_target_only(
    *,
    target_only: BenchmarkRunResult,
    speculative: BenchmarkRunResult,
) -> BenchmarkComparison:
    return BenchmarkComparison(
        speedup_vs_target_only=(
            target_only.wall_time_sec / speculative.wall_time_sec
            if speculative.wall_time_sec > 0
            else 0.0
        ),
        tokens_per_sec_ratio=(
            speculative.tokens_per_sec / target_only.tokens_per_sec
            if target_only.tokens_per_sec > 0
            else 0.0
        ),
        target_call_reduction_ratio=(
            1.0
            - (speculative.target_model_calls / target_only.target_model_calls)
            if target_only.target_model_calls > 0
            else 0.0
        ),
        extra_peak_gpu_memory_gb=_optional_difference(
            speculative.peak_gpu_memory_gb,
            target_only.peak_gpu_memory_gb,
        ),
    )


def _build_logit_gap_compare_variant_decode_configs(
    decode_config: DecodeConfig,
    *,
    heuristic_threshold: float | None = None,
    heuristic_start_step: int | None = None,
) -> dict[str, DecodeConfig]:
    resolved_threshold = (
        decode_config.proposal_logit_gap_threshold
        if heuristic_threshold is None
        else float(heuristic_threshold)
    )
    if resolved_threshold is None:
        raise ValueError(
            "Logit-gap compare benchmark requires decode.proposal_logit_gap_threshold."
        )
    resolved_start_step = (
        decode_config.proposal_logit_gap_start_step
        if heuristic_start_step is None
        else int(heuristic_start_step)
    )
    logit_gap_on = replace(
        decode_config,
        proposal_logit_gap_threshold=resolved_threshold,
        proposal_logit_gap_start_step=resolved_start_step,
    )
    return {
        "logit_gap_on": logit_gap_on,
        "logit_gap_off": replace(
            logit_gap_on,
            proposal_logit_gap_threshold=None,
            proposal_logit_gap_start_step=1,
        ),
    }


def _build_round_gating_compare_variant_decode_configs(
    decode_config: DecodeConfig,
) -> dict[str, DecodeConfig]:
    return {
        "after_correction_off": replace(
            decode_config,
            round_single_step_after_correction=False,
        ),
        "after_correction_on": replace(
            decode_config,
            round_single_step_after_correction=True,
        ),
    }


def _validate_proposal_policy_compare_configs(
    *,
    heuristic_config: TransformersRunConfig,
    round_controller_config: TransformersRunConfig,
    require_prompt_match: bool = True,
) -> TransformersRunConfig:
    if heuristic_config.sampling.strategy != "greedy":
        raise ValueError(
            "Proposal-policy compare benchmark currently supports only greedy decoding."
        )
    if round_controller_config.sampling.strategy != "greedy":
        raise ValueError(
            "Proposal-policy compare benchmark currently supports only greedy decoding."
        )
    if heuristic_config.decode.proposal_logit_gap_threshold is None:
        raise ValueError(
            "Heuristic config must enable decode.proposal_logit_gap_threshold for "
            "proposal-policy compare."
        )
    if heuristic_config.decode.proposal_cost_model_controller:
        raise ValueError(
            "Heuristic config must not enable decode.proposal_cost_model_controller."
        )
    if not round_controller_config.decode.proposal_cost_model_controller:
        raise ValueError(
            "Round-controller config must enable decode.proposal_cost_model_controller."
        )

    mismatches: list[str] = []
    if heuristic_config.runtime != round_controller_config.runtime:
        mismatches.append("runtime")
    if heuristic_config.draft_model != round_controller_config.draft_model:
        mismatches.append("draft_model")
    if heuristic_config.target_model != round_controller_config.target_model:
        mismatches.append("target_model")
    if require_prompt_match and heuristic_config.prompt != round_controller_config.prompt:
        mismatches.append("prompt")
    if heuristic_config.sampling != round_controller_config.sampling:
        mismatches.append("sampling")
    if heuristic_config.seed != round_controller_config.seed:
        mismatches.append("seed")

    shared_decode_fields = [
        "gamma",
        "adaptive_gamma_min",
        "adaptive_gamma_max",
        "max_new_tokens",
        "stop_on_eos",
        "target_verify_mode",
        "round_single_step_after_correction",
        "round_single_step_logit_gap_threshold",
        "round_single_step_after_zero_accept_rounds",
        "round_single_step_after_low_accept_rounds",
        "round_single_step_low_accept_max_accepted_tokens",
        "round_single_step_cooldown_rounds",
    ]
    for field_name in shared_decode_fields:
        if (
            getattr(heuristic_config.decode, field_name)
            != getattr(round_controller_config.decode, field_name)
        ):
            mismatches.append(f"decode.{field_name}")

    if mismatches:
        raise ValueError(
            "Proposal-policy compare requires matching shared settings across "
            f"configs: {', '.join(mismatches)}."
        )
    return heuristic_config


def _validate_proposal_policy_prompt_set_variant_configs(
    *,
    heuristic_config: TransformersRunConfig,
    controller_variant_configs: dict[str, TransformersRunConfig],
) -> TransformersRunConfig:
    if not controller_variant_configs:
        raise ValueError("Provide at least one controller variant config.")

    for variant_name, variant_config in controller_variant_configs.items():
        if variant_name in {"target_only", "heuristic"}:
            raise ValueError(
                "Controller variant names must not reuse reserved names: "
                "'target_only' or 'heuristic'."
            )
        _validate_proposal_policy_compare_configs(
            heuristic_config=heuristic_config,
            round_controller_config=variant_config,
            require_prompt_match=False,
        )
    return heuristic_config


def _build_draft_layer_sweep_variant_model_configs(
    draft_model_config: HFModelConfig,
    *,
    max_decoder_layers: list[int],
) -> dict[str, HFModelConfig]:
    variants = {
        "base_draft": draft_model_config,
    }
    for layer_count in max_decoder_layers:
        variants[f"layers_{layer_count}"] = replace(
            draft_model_config,
            max_decoder_layers=layer_count,
        )
    return variants


def _build_logit_gap_effect_vs_off(
    *,
    logit_gap_on: BenchmarkRunResult,
    logit_gap_off: BenchmarkRunResult,
) -> dict[str, float | int | None]:
    return {
        "wall_time_sec_saved_by_logit_gap_on": round(
            logit_gap_off.wall_time_sec - logit_gap_on.wall_time_sec,
            6,
        ),
        "tokens_per_sec_ratio_logit_gap_on_vs_off": round(
            (
                logit_gap_on.tokens_per_sec / logit_gap_off.tokens_per_sec
                if logit_gap_off.tokens_per_sec > 0
                else 0.0
            ),
            6,
        ),
        "target_model_calls_added_by_logit_gap_on": (
            logit_gap_on.target_model_calls - logit_gap_off.target_model_calls
        ),
        "draft_model_calls_saved_by_logit_gap_on": (
            logit_gap_off.draft_model_calls - logit_gap_on.draft_model_calls
        ),
        "acceptance_rate_delta_logit_gap_on_vs_off": (
            None
            if (
                logit_gap_on.acceptance_rate is None
                or logit_gap_off.acceptance_rate is None
            )
            else round(
                logit_gap_on.acceptance_rate - logit_gap_off.acceptance_rate,
                6,
            )
        ),
    }


def _build_round_gating_effect_vs_off(
    *,
    after_correction_on: BenchmarkRunResult,
    after_correction_off: BenchmarkRunResult,
) -> dict[str, float | int | None]:
    return {
        "wall_time_sec_added_by_after_correction_on": round(
            after_correction_on.wall_time_sec - after_correction_off.wall_time_sec,
            6,
        ),
        "tokens_per_sec_ratio_after_correction_on_vs_off": round(
            (
                after_correction_on.tokens_per_sec / after_correction_off.tokens_per_sec
                if after_correction_off.tokens_per_sec > 0
                else 0.0
            ),
            6,
        ),
        "target_model_calls_added_by_after_correction_on": (
            after_correction_on.target_model_calls - after_correction_off.target_model_calls
        ),
        "draft_model_calls_added_by_after_correction_on": (
            after_correction_on.draft_model_calls - after_correction_off.draft_model_calls
        ),
        "acceptance_rate_delta_after_correction_on_vs_off": (
            None
            if (
                after_correction_on.acceptance_rate is None
                or after_correction_off.acceptance_rate is None
            )
            else round(
                after_correction_on.acceptance_rate
                - after_correction_off.acceptance_rate,
                6,
            )
        ),
    }


def _build_round_controller_effect_vs_heuristic(
    *,
    heuristic: BenchmarkRunResult,
    round_controller: BenchmarkRunResult,
    heuristic_runs: Sequence[BenchmarkRunResult] | None = None,
    round_controller_runs: Sequence[BenchmarkRunResult] | None = None,
) -> dict[str, float | int | None | list[float]]:
    payload: dict[str, float | int | None | list[float]] = {
        "wall_time_sec_saved_by_round_controller": round(
            heuristic.wall_time_sec - round_controller.wall_time_sec,
            6,
        ),
        "tokens_per_sec_ratio_round_controller_vs_heuristic": round(
            (
                round_controller.tokens_per_sec / heuristic.tokens_per_sec
                if heuristic.tokens_per_sec > 0
                else 0.0
            ),
            6,
        ),
        "target_model_calls_saved_by_round_controller": (
            heuristic.target_model_calls - round_controller.target_model_calls
        ),
        "draft_model_calls_added_by_round_controller": (
            round_controller.draft_model_calls - heuristic.draft_model_calls
        ),
        "acceptance_rate_delta_round_controller_vs_heuristic": (
            None
            if heuristic.acceptance_rate is None or round_controller.acceptance_rate is None
            else round(
                round_controller.acceptance_rate - heuristic.acceptance_rate,
                6,
            )
        ),
    }
    if heuristic_runs is not None and round_controller_runs is not None:
        payload.update(
            _build_paired_cycle_wall_time_delta_payload(
                baseline_runs=heuristic_runs,
                variant_runs=round_controller_runs,
                delta_label="paired_cycle_wall_time_delta_sec_round_controller_minus_heuristic",
            )
        )
    return payload


def _build_prompt_set_correctness_payload(
    correctness_records: Sequence[BenchmarkCorrectness],
) -> dict[str, int | bool]:
    if not correctness_records:
        raise ValueError("Expected at least one correctness record.")
    return {
        "prompt_count": len(correctness_records),
        "matching_token_ids_prompt_count": sum(
            correctness.token_ids_match for correctness in correctness_records
        ),
        "matching_generated_text_prompt_count": sum(
            correctness.generated_text_match for correctness in correctness_records
        ),
        "matching_full_text_prompt_count": sum(
            correctness.full_text_match for correctness in correctness_records
        ),
        "all_prompts_token_ids_match": all(
            correctness.token_ids_match for correctness in correctness_records
        ),
        "all_prompts_generated_text_match": all(
            correctness.generated_text_match for correctness in correctness_records
        ),
        "all_prompts_full_text_match": all(
            correctness.full_text_match for correctness in correctness_records
        ),
    }


def _build_prompt_set_correctness_report_payload(
    correctness_records: Sequence[BenchmarkCorrectnessReport],
    *,
    primary_reference_kernel: CorrectnessReferenceKernel,
) -> dict[str, object]:
    if not correctness_records:
        raise ValueError("Expected at least one correctness record.")

    by_reference_kernel = {
        reference_kernel: _build_prompt_set_correctness_payload(
            [record.by_reference_kernel[reference_kernel] for record in correctness_records]
        )
        for reference_kernel in CORRECTNESS_REFERENCE_KERNELS
    }
    primary_payload = by_reference_kernel[primary_reference_kernel]
    return {
        "reference_kernel": primary_reference_kernel,
        **primary_payload,
        "by_reference_kernel": by_reference_kernel,
    }


def _format_positive_float_slug(value: float) -> str:
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    if not text:
        text = "0"
    return text.replace(".", "_")


def _normalize_positive_float_values(
    values: list[float],
    *,
    value_label: str,
) -> list[float]:
    normalized: list[float] = []
    seen: set[float] = set()
    for raw_value in values:
        value = float(raw_value)
        if value <= 0.0:
            raise ValueError(f"{value_label} values must be > 0")
        if value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    if not normalized:
        raise ValueError(f"Provide at least one {value_label} value.")
    return normalized


def _normalize_verify_cost_schedules(
    schedules: list[list[float]],
) -> list[tuple[float, ...]]:
    normalized: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()
    for schedule in schedules:
        normalized_schedule = tuple(float(value) for value in schedule)
        if not normalized_schedule:
            raise ValueError("verify_cost_schedules must not contain empty schedules.")
        for value in normalized_schedule:
            if value < 0.0:
                raise ValueError("verify_cost_schedules values must be >= 0.")
        if normalized_schedule in seen:
            continue
        seen.add(normalized_schedule)
        normalized.append(normalized_schedule)
    if not normalized:
        raise ValueError("Provide at least one verify cost schedule.")
    return normalized


def _build_proposal_policy_joint_search_variant_specs(
    future_token_value_ms_values: list[float],
    verify_cost_schedules_ms_by_proposal_length: list[tuple[float, ...]],
) -> list[ProposalPolicyJointSearchVariantSpec]:
    variants: list[ProposalPolicyJointSearchVariantSpec] = []
    for schedule_index, schedule in enumerate(
        verify_cost_schedules_ms_by_proposal_length,
        start=1,
    ):
        for future_token_value_ms in future_token_value_ms_values:
            variants.append(
                ProposalPolicyJointSearchVariantSpec(
                    name=(
                        "fv_"
                        f"{_format_positive_float_slug(future_token_value_ms)}"
                        f"__schedule_{schedule_index}"
                    ),
                    future_token_value_ms=future_token_value_ms,
                    verify_cost_schedule_index=schedule_index,
                    verify_cost_schedule_ms_by_proposal_length=schedule,
                )
            )
    return variants


def _normalize_gamma_values(gamma_values: list[int]) -> list[int]:
    normalized: list[int] = []
    seen: set[int] = set()
    for gamma in gamma_values:
        value = int(gamma)
        if value <= 0:
            raise ValueError("gamma values must be > 0")
        if value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    if not normalized:
        raise ValueError("Provide at least one gamma value.")
    return normalized


def _normalize_positive_int_values(
    values: list[int],
    *,
    value_label: str,
) -> list[int]:
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_value in values:
        value = int(raw_value)
        if value <= 0:
            raise ValueError(f"{value_label} values must be > 0")
        if value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    if not normalized:
        raise ValueError(f"Provide at least one {value_label} value.")
    return normalized


def _mean(values) -> float:
    data = list(values)
    return float(statistics.mean(data))


def _median(values) -> float:
    data = list(values)
    return float(statistics.median(data))


def _mad(values) -> float:
    data = list(values)
    if not data:
        return 0.0
    median = _median(data)
    return float(statistics.median(abs(value - median) for value in data))


def _rounded_mean(values) -> int:
    return int(round(_mean(values)))


def _mean_optional(values) -> float | None:
    data = [value for value in values if value is not None]
    if not data:
        return None
    return float(statistics.mean(data))


def _std(values) -> float:
    data = list(values)
    if len(data) <= 1:
        return 0.0
    return float(statistics.stdev(data))


def _build_benchmark_stats_payload(
    runs: Sequence[BenchmarkRunResult],
    *,
    model_load_sec: float,
) -> dict[str, float | int]:
    if not runs:
        raise ValueError("Expected at least one benchmark run to build stats.")
    wall_times = [run.wall_time_sec for run in runs]
    tokens_per_sec = [run.tokens_per_sec for run in runs]
    generated_tokens = [run.generated_tokens for run in runs]
    total_wall_time_sec = sum(wall_times)
    total_generated_tokens = sum(generated_tokens)
    aggregate_tokens_per_sec = (
        total_generated_tokens / total_wall_time_sec if total_wall_time_sec > 0 else 0.0
    )
    return {
        "run_count": len(runs),
        "wall_time_mean_sec": _mean(wall_times),
        "wall_time_median_sec": _median(wall_times),
        "wall_time_mad_sec": _mad(wall_times),
        "wall_time_std_sec": _std(wall_times),
        "wall_time_min_sec": min(wall_times),
        "wall_time_max_sec": max(wall_times),
        "tokens_per_sec_mean": _mean(tokens_per_sec),
        "tokens_per_sec_median": _median(tokens_per_sec),
        "tokens_per_sec_mad": _mad(tokens_per_sec),
        "tokens_per_sec_std": _std(tokens_per_sec),
        "tokens_per_sec_min": min(tokens_per_sec),
        "tokens_per_sec_max": max(tokens_per_sec),
        "aggregate_tokens_per_sec": aggregate_tokens_per_sec,
        "model_load_sec": model_load_sec,
    }


def _build_paired_cycle_wall_time_delta_payload(
    *,
    baseline_runs: Sequence[BenchmarkRunResult],
    variant_runs: Sequence[BenchmarkRunResult],
    delta_label: str,
) -> dict[str, float | list[float]]:
    if len(baseline_runs) != len(variant_runs):
        raise ValueError("Paired-cycle comparisons require equal run counts.")
    if not baseline_runs:
        raise ValueError("Paired-cycle comparisons require at least one run.")
    deltas = [
        round(variant_run.wall_time_sec - baseline_run.wall_time_sec, 6)
        for baseline_run, variant_run in zip(baseline_runs, variant_runs, strict=True)
    ]
    return {
        delta_label: deltas,
        f"{delta_label}_mean": round(_mean(deltas), 6),
        f"{delta_label}_median": round(_median(deltas), 6),
        f"{delta_label}_mad": round(_mad(deltas), 6),
        f"{delta_label}_std": round(_std(deltas), 6),
    }


def _optional_difference(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def _measure_prompt_length_tokens(config: TransformersRunConfig) -> int:
    target = HFModelAdapter.from_pretrained(config.target_model)
    try:
        return len(target.encode(config.prompt))
    finally:
        _release_models(target)


def _measure_correctness(config: TransformersRunConfig) -> BenchmarkCorrectnessReport:
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    prompt_ids = target.encode(config.prompt)
    decoder = SpeculativeDecoder(
        draft,
        target,
        decode_config=config.decode,
        sampling_config=config.sampling,
        seed=config.seed,
    )

    try:
        target_only = generate_autoregressive_result(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
        )
        target_only_reference_kernel = resolve_target_only_reference_kernel(config.decode)
        target_only_by_reference = _build_target_only_reference_results(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
            primary_result=target_only,
        )
        return _build_correctness_report(
            target,
            target_only_by_reference=target_only_by_reference,
            speculative=decoder.generate(prompt_ids, collect_traces=False),
            primary_reference_kernel=target_only_reference_kernel,
        )
    finally:
        _release_models(draft, target)
