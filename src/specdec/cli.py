from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from .adapters.hf import HFModelAdapter
from .adapters.onnx import ONNXModelAdapter
from .adapters.toy import BigramModelAdapter
from .autoregressive import generate_autoregressive, generate_autoregressive_result
from .benchmarking import (
    analyze_transformers_draft_verify_tradeoff_config,
    analyze_transformers_round_traces_config,
    benchmark_transformers_config,
    benchmark_transformers_draft_layer_sweep_config,
    benchmark_transformers_gamma_sweep_config,
    benchmark_transformers_logit_gap_compare_config,
    benchmark_transformers_proposal_policy_compare_configs,
    benchmark_transformers_proposal_policy_joint_search_configs,
    benchmark_transformers_proposal_policy_prompt_set_compare_configs,
    benchmark_transformers_round_gating_compare_config,
    calibrate_transformers_acceptance_model_config,
    fit_transformers_learned_round_controller_config,
    profile_transformers_config,
)
from .config import (
    DecodeConfig,
    HFModelConfig,
    SamplingConfig,
    TransformersRunConfig,
    load_transformers_run_config,
)
from .decoder import SpeculativeDecoder
from .learned_controller import LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT
from .probing import (
    probe_transformers_cache_alignment,
    probe_transformers_decode_runtime,
    probe_transformers_session_forward_breakdown,
    probe_transformers_target_verify_forward_breakdown,
)

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)
console = Console()


def _parse_float_schedule_option(raw_value: str) -> list[float]:
    text = raw_value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        raise typer.BadParameter("Verify cost schedule must not be empty.")

    values: list[float] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise typer.BadParameter(
                "Verify cost schedule entries must be comma-separated floats."
            )
        try:
            values.append(float(token))
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid verify cost schedule value: {token}"
            ) from exc
    return values


def _print_json_payload(payload: object) -> None:
    unicode_json = json.dumps(payload, ensure_ascii=False)
    ascii_json = json.dumps(payload, ensure_ascii=True)
    stream_encoding = getattr(console.file, "encoding", None) or sys.stdout.encoding
    if stream_encoding:
        try:
            unicode_json.encode(stream_encoding)
        except UnicodeEncodeError:
            print(ascii_json)
            return
    try:
        console.print_json(unicode_json)
    except UnicodeEncodeError:
        print(ascii_json)


def _format_prompt_set_correctness_reference_summary(reference_payload: dict[str, object]) -> str:
    prompt_count = int(reference_payload["prompt_count"])
    return "\n".join(
        [
            (
                f'ids {reference_payload["matching_token_ids_prompt_count"]}'
                f"/{prompt_count}"
            ),
            (
                f'gen {reference_payload["matching_generated_text_prompt_count"]}'
                f"/{prompt_count}"
            ),
            (
                f'full {reference_payload["matching_full_text_prompt_count"]}'
                f"/{prompt_count}"
            ),
        ]
    )


@app.command("check-env")
def check_env() -> None:
    payload = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    _print_json_payload(payload)


@app.command("toy-demo")
def toy_demo(
    strategy: Annotated[str, typer.Option()] = "greedy",
    gamma: Annotated[int, typer.Option()] = 2,
    max_new_tokens: Annotated[int, typer.Option()] = 4,
    seed: Annotated[int, typer.Option()] = 7,
) -> None:
    draft_model, target_model = _build_demo_models()
    sampling_config = SamplingConfig(strategy=strategy)
    decode_config = DecodeConfig(gamma=gamma, max_new_tokens=max_new_tokens)

    speculative = SpeculativeDecoder(
        draft_model,
        target_model,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    )
    speculative_result = speculative.generate([])
    baseline_ids = generate_autoregressive(
        target_model,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    )

    table = Table(title="Toy Demo")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Strategy", strategy)
    table.add_row("Speculative tokens", str(speculative_result.generated_token_ids))
    table.add_row("Speculative text", target_model.decode(speculative_result.generated_token_ids))
    table.add_row("Target-only tokens", str(baseline_ids))
    table.add_row("Target-only text", target_model.decode(baseline_ids))
    table.add_row("Acceptance rate", f"{speculative_result.metrics.acceptance_rate:.2%}")
    table.add_row(
        "Tokens / target call",
        f"{speculative_result.metrics.tokens_per_target_call:.2f}",
    )
    console.print(table)


@app.command("hf-generate")
def hf_generate(
    draft_model: Annotated[str, typer.Option(help="Hugging Face draft model name.")],
    target_model: Annotated[str, typer.Option(help="Hugging Face target model name.")],
    prompt: Annotated[str, typer.Option(help="Prompt text.")],
    strategy: Annotated[str, typer.Option()] = "greedy",
    gamma: Annotated[int, typer.Option()] = 4,
    max_new_tokens: Annotated[int, typer.Option()] = 32,
    seed: Annotated[int, typer.Option()] = 7,
    torch_dtype: Annotated[str, typer.Option()] = "auto",
    device_map: Annotated[str, typer.Option()] = "auto",
) -> None:
    run_config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(
            model_name=draft_model,
            device_map=device_map,
            torch_dtype=torch_dtype,
        ),
        target_model=HFModelConfig(
            model_name=target_model,
            device_map=device_map,
            torch_dtype=torch_dtype,
        ),
        decode=DecodeConfig(gamma=gamma, max_new_tokens=max_new_tokens),
        sampling=SamplingConfig(strategy=strategy),
        prompt=prompt,
        seed=seed,
    )
    _run_transformers_config(run_config)


@app.command("run-config")
def run_config(
    config: Annotated[Path, typer.Option(help="YAML config file to run.")],
) -> None:
    parsed = load_transformers_run_config(config)
    _run_transformers_config(parsed)


@app.command("onnx-draft-spike")
def onnx_draft_spike(
    onnx_repo_id: Annotated[
        str,
        typer.Option(help="Hugging Face repo id for the ONNX draft model."),
    ] = "onnx-community/SmolLM2-135M-ONNX",
    onnx_model_filename: Annotated[
        str,
        typer.Option(help="Path to the ONNX graph inside the repo."),
    ] = "onnx/model_int8.onnx",
    onnx_provider: Annotated[
        str,
        typer.Option(help="Execution provider for the ONNX draft model."),
    ] = "CPUExecutionProvider",
    target_model: Annotated[
        str,
        typer.Option(help="Hugging Face target model name."),
    ] = "HuggingFaceTB/SmolLM2-1.7B",
    prompt: Annotated[str, typer.Option(help="Prompt text.")] = "Speculative decoding is",
    gamma: Annotated[int, typer.Option()] = 2,
    max_new_tokens: Annotated[int, typer.Option()] = 64,
    append_steps: Annotated[
        int,
        typer.Option(help="How many append_token calls to average in the microbenchmark."),
    ] = 20,
    seed: Annotated[int, typer.Option()] = 7,
    target_torch_dtype: Annotated[str, typer.Option()] = "bfloat16",
    target_device_map: Annotated[str, typer.Option()] = "auto",
) -> None:
    sampling_config = SamplingConfig(strategy="greedy", temperature=1.0)
    decode_config = DecodeConfig(
        gamma=gamma,
        max_new_tokens=max_new_tokens,
        target_verify_mode="cached_batched",
    )
    draft_adapter = ONNXModelAdapter.from_pretrained(
        onnx_repo_id,
        onnx_model_filename=onnx_model_filename,
        providers=[onnx_provider],
    )
    target_adapter = HFModelAdapter.from_pretrained(
        HFModelConfig(
            model_name=target_model,
            device_map=target_device_map,
            torch_dtype=target_torch_dtype,
            cache_implementation="dynamic",
        )
    )
    prompt_ids = target_adapter.encode(prompt)

    draft_start_ms, draft_append_ms = _measure_adapter_session_runtime(
        draft_adapter,
        prompt_ids,
        append_steps=append_steps,
    )
    hf_draft_adapter = HFModelAdapter.from_pretrained(
        HFModelConfig(
            model_name="HuggingFaceTB/SmolLM2-135M",
            device_map=target_device_map,
            torch_dtype=target_torch_dtype,
            cache_implementation="dynamic",
        )
    )
    hf_start_ms, hf_append_ms = _measure_adapter_session_runtime(
        hf_draft_adapter,
        prompt_ids,
        append_steps=append_steps,
    )

    decoder = SpeculativeDecoder(
        draft_adapter,
        target_adapter,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    )
    speculative_start = time.perf_counter()
    speculative_result = decoder.generate(prompt_ids, collect_traces=False)
    _sync_cuda_if_needed()
    speculative_wall_time = time.perf_counter() - speculative_start

    target_only_start = time.perf_counter()
    target_only_result = generate_autoregressive_result(
        target_adapter,
        prompt_ids,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    )
    _sync_cuda_if_needed()
    target_only_wall_time = time.perf_counter() - target_only_start

    micro_table = Table(title="ONNX Draft Session Microbenchmark")
    micro_table.add_column("Path")
    micro_table.add_column("Providers")
    micro_table.add_column("start_session (ms)")
    micro_table.add_column("append_token avg (ms)")
    micro_table.add_row(
        "onnx draft",
        ", ".join(draft_adapter.provider_names),
        f"{draft_start_ms:.3f}",
        f"{draft_append_ms:.3f}",
    )
    micro_table.add_row(
        "hf draft",
        "torch",
        f"{hf_start_ms:.3f}",
        f"{hf_append_ms:.3f}",
    )

    run_table = Table(title="ONNX Draft Spike")
    run_table.add_column("Mode")
    run_table.add_column("Wall Time (s)")
    run_table.add_column("Target Calls")
    run_table.add_column("Draft Calls")
    run_table.add_column("Acceptance")
    run_table.add_column("Generated Preview")
    run_table.add_row(
        "target_only",
        f"{target_only_wall_time:.3f}",
        str(target_only_result.metrics.target_model_calls),
        str(target_only_result.metrics.draft_model_calls),
        "N/A",
        target_adapter.decode(target_only_result.generated_token_ids)[:80],
    )
    run_table.add_row(
        "speculative(onnx_draft)",
        f"{speculative_wall_time:.3f}",
        str(speculative_result.metrics.target_model_calls),
        str(speculative_result.metrics.draft_model_calls),
        f"{speculative_result.metrics.acceptance_rate:.2%}",
        target_adapter.decode(speculative_result.generated_token_ids)[:80],
    )

    payload = {
        "prompt": prompt,
        "onnx_repo_id": onnx_repo_id,
        "onnx_model_filename": onnx_model_filename,
        "onnx_provider": onnx_provider,
        "draft_model": draft_adapter.model_name,
        "target_model": target_adapter.model_name,
        "microbenchmark": {
            "onnx_draft_start_session_ms": draft_start_ms,
            "onnx_draft_append_token_avg_ms": draft_append_ms,
            "hf_draft_start_session_ms": hf_start_ms,
            "hf_draft_append_token_avg_ms": hf_append_ms,
        },
        "target_only": {
            "wall_time_sec": target_only_wall_time,
            "target_model_calls": target_only_result.metrics.target_model_calls,
        },
        "speculative": {
            "wall_time_sec": speculative_wall_time,
            "target_model_calls": speculative_result.metrics.target_model_calls,
            "draft_model_calls": speculative_result.metrics.draft_model_calls,
            "acceptance_rate": speculative_result.metrics.acceptance_rate,
            "tokens_per_target_call": speculative_result.metrics.tokens_per_target_call,
        },
        "correctness": {
            "token_ids_match": (
                speculative_result.generated_token_ids == target_only_result.generated_token_ids
            ),
            "generated_text_match": (
                target_adapter.decode(speculative_result.generated_token_ids)
                == target_adapter.decode(target_only_result.generated_token_ids)
            ),
        },
    }
    console.print(micro_table)
    console.print(run_table)
    _print_json_payload(payload)


@app.command("benchmark-config")
def benchmark_config(
    config: Annotated[Path, typer.Option(help="YAML config file to benchmark.")],
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per mode.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per mode.")] = 3,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = benchmark_transformers_config(
        parsed,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    table = Table(title="Benchmark Summary")
    table.add_column("Mode")
    table.add_column("Wall Time (s)")
    table.add_column("Tokens/s")
    table.add_column("Target Calls")
    table.add_column("Draft Calls")
    table.add_column("Acceptance")
    table.add_column("Tok/Target Call")
    table.add_column("Peak GPU GB")
    for key in ("target_only", "speculative"):
        run = payload[key]
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        peak = "N/A" if run["peak_gpu_memory_gb"] is None else f'{run["peak_gpu_memory_gb"]:.3f}'
        table.add_row(
            run["mode"],
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
            peak,
        )

    console.print(table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("benchmark-tree-config")
def benchmark_tree_config(
    config: Annotated[Path, typer.Option(help="YAML config (both models need cuda_graph_decode).")],
    variant: Annotated[
        list[str],
        typer.Option(help="Repeatable: name=chain:G or name=tree:dDEPTHwWIDTHbBRANCHnNODES."),
    ],
    prompt_file: Annotated[
        Path | None, typer.Option(help="One prompt per line; defaults to the config prompt.")
    ] = None,
    include_maintained: Annotated[
        bool, typer.Option(help="Also time the maintained SpeculativeDecoder.")
    ] = False,
    warmup_runs: Annotated[int, typer.Option(help="Warmup runs per prompt.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Measured runs per prompt.")] = 3,
    output_dir: Annotated[Path, typer.Option(help="Directory for JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    from .tree_benchmark import benchmark_tree_variants, parse_tree_variant

    parsed = load_transformers_run_config(config)
    prompts = (
        [line.strip() for line in prompt_file.read_text(encoding="utf-8").splitlines()
         if line.strip()]
        if prompt_file is not None
        else [parsed.prompt]
    )
    variants = dict(parse_tree_variant(spec) for spec in variant)
    payload, output_path = benchmark_tree_variants(
        parsed,
        variants=variants,
        prompts=prompts,
        include_maintained=include_maintained,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )
    table = Table(title=f"Tree Benchmark ({len(prompts)} prompts)")
    for column in ("Scenario", "Wall (s)", "Speedup", "Target", "Draft", "Acc/round",
                   "Nodes/round", "=exact", "=incr"):
        table.add_column(column)
    for name, row in payload["summary"].items():
        table.add_row(
            name,
            f"{row['wall_time_sec']:.3f}",
            f"{row['speedup_vs_target_only']:.3f}",
            str(row["target_calls"]),
            str(row["draft_calls"]),
            f"{row.get('mean_accepted_per_round', float('nan')):.2f}",
            f"{row.get('mean_verified_nodes_per_round', float('nan')):.1f}",
            f"{row['matches']['exact_full_forward']}/{len(prompts)}",
            f"{row['matches']['incremental_cached']}/{len(prompts)}",
        )
    console.print(table)
    console.print(f"Saved: {output_path}")


@app.command("benchmark-gamma-sweep-config")
def benchmark_gamma_sweep_config(
    config: Annotated[Path, typer.Option(help="YAML config file to benchmark.")],
    gammas: Annotated[
        list[int],
        typer.Option(help="Gamma values to compare in one shared-process sweep."),
    ],
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per scenario.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per scenario.")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = benchmark_transformers_gamma_sweep_config(
        parsed,
        gamma_values=gammas,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    table = Table(title="Gamma Sweep Summary")
    table.add_column("Scenario")
    table.add_column("Wall Time (s)")
    table.add_column("Tokens/s")
    table.add_column("Target Calls")
    table.add_column("Draft Calls")
    table.add_column("Acceptance")
    table.add_column("Tok/Target Call")
    table.add_column("Peak GPU GB")

    target_only = payload["target_only"]
    peak = (
        "N/A"
        if target_only["peak_gpu_memory_gb"] is None
        else f'{target_only["peak_gpu_memory_gb"]:.3f}'
    )
    table.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
        f'{target_only["tokens_per_target_call"]:.3f}',
        peak,
    )

    for gamma_text, run in payload["speculative_by_gamma"].items():
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        peak = "N/A" if run["peak_gpu_memory_gb"] is None else f'{run["peak_gpu_memory_gb"]:.3f}'
        table.add_row(
            f"speculative(gamma={gamma_text})",
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
            peak,
        )

    console.print(table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("benchmark-logit-gap-compare-config")
def benchmark_logit_gap_compare_config(
    config: Annotated[Path, typer.Option(help="YAML config file to benchmark.")],
    heuristic_threshold: Annotated[
        float | None,
        typer.Option(
            help="Optional greedy logit-gap threshold override for the logit-gap-on scenario."
        ),
    ] = None,
    heuristic_start_step: Annotated[
        int | None,
        typer.Option(
            help="Optional 1-based proposal depth override for the logit-gap-on scenario."
        ),
    ] = None,
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per scenario.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per scenario.")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = benchmark_transformers_logit_gap_compare_config(
        parsed,
        heuristic_threshold=heuristic_threshold,
        heuristic_start_step=heuristic_start_step,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    table = Table(title="Logit-Gap Compare Summary")
    table.add_column("Scenario")
    table.add_column("Wall Time (s)")
    table.add_column("Tokens/s")
    table.add_column("Target Calls")
    table.add_column("Draft Calls")
    table.add_column("Acceptance")
    table.add_column("Tok/Target Call")
    table.add_column("Peak GPU GB")

    target_only = payload["target_only"]
    target_peak = (
        "N/A"
        if target_only["peak_gpu_memory_gb"] is None
        else f'{target_only["peak_gpu_memory_gb"]:.3f}'
    )
    table.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
        f'{target_only["tokens_per_target_call"]:.3f}',
        target_peak,
    )

    for variant_name, run in payload["speculative_by_variant"].items():
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        peak = "N/A" if run["peak_gpu_memory_gb"] is None else f'{run["peak_gpu_memory_gb"]:.3f}'
        table.add_row(
            variant_name,
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
            peak,
        )

    effect = payload["logit_gap_on_vs_off"]
    effect_table = Table(title="Logit-Gap On vs Off")
    effect_table.add_column("Metric")
    effect_table.add_column("Value")
    effect_table.add_row(
        "Wall Time Saved By On (s)",
        f'{effect["wall_time_sec_saved_by_logit_gap_on"]:.6f}',
    )
    effect_table.add_row(
        "Tokens/s Ratio On vs Off",
        f'{effect["tokens_per_sec_ratio_logit_gap_on_vs_off"]:.6f}',
    )
    effect_table.add_row(
        "Target Calls Added By On",
        str(effect["target_model_calls_added_by_logit_gap_on"]),
    )
    effect_table.add_row(
        "Draft Calls Saved By On",
        str(effect["draft_model_calls_saved_by_logit_gap_on"]),
    )
    acceptance_delta = effect["acceptance_rate_delta_logit_gap_on_vs_off"]
    effect_table.add_row(
        "Acceptance Delta On vs Off",
        "N/A" if acceptance_delta is None else f"{acceptance_delta:.6f}",
    )

    console.print(table)
    console.print(effect_table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("benchmark-round-gating-compare-config")
def benchmark_round_gating_compare_config(
    config: Annotated[Path, typer.Option(help="YAML config file to benchmark.")],
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per scenario.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per scenario.")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = benchmark_transformers_round_gating_compare_config(
        parsed,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    table = Table(title="Round-Gating Compare Summary")
    table.add_column("Scenario")
    table.add_column("Wall Time (s)")
    table.add_column("Tokens/s")
    table.add_column("Target Calls")
    table.add_column("Draft Calls")
    table.add_column("Acceptance")
    table.add_column("Tok/Target Call")
    table.add_column("Peak GPU GB")

    target_only = payload["target_only"]
    target_peak = (
        "N/A"
        if target_only["peak_gpu_memory_gb"] is None
        else f'{target_only["peak_gpu_memory_gb"]:.3f}'
    )
    table.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
        f'{target_only["tokens_per_target_call"]:.3f}',
        target_peak,
    )

    for variant_name, run in payload["speculative_by_variant"].items():
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        peak = "N/A" if run["peak_gpu_memory_gb"] is None else f'{run["peak_gpu_memory_gb"]:.3f}'
        table.add_row(
            variant_name,
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
            peak,
        )

    effect = payload["after_correction_on_vs_off"]
    effect_table = Table(title="After-Correction On vs Off")
    effect_table.add_column("Metric")
    effect_table.add_column("Value")
    effect_table.add_row(
        "Wall Time Added By On (s)",
        f'{effect["wall_time_sec_added_by_after_correction_on"]:.6f}',
    )
    effect_table.add_row(
        "Tokens/s Ratio On vs Off",
        f'{effect["tokens_per_sec_ratio_after_correction_on_vs_off"]:.6f}',
    )
    effect_table.add_row(
        "Target Calls Added By On",
        str(effect["target_model_calls_added_by_after_correction_on"]),
    )
    effect_table.add_row(
        "Draft Calls Added By On",
        str(effect["draft_model_calls_added_by_after_correction_on"]),
    )
    acceptance_delta = effect["acceptance_rate_delta_after_correction_on_vs_off"]
    effect_table.add_row(
        "Acceptance Delta On vs Off",
        "N/A" if acceptance_delta is None else f"{acceptance_delta:.6f}",
    )

    console.print(table)
    console.print(effect_table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("benchmark-proposal-policy-compare-config")
def benchmark_proposal_policy_compare_config(
    heuristic_config: Annotated[Path, typer.Option(help="Heuristic YAML config file.")],
    round_controller_config: Annotated[
        Path, typer.Option(help="Round-controller YAML config file.")
    ],
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per scenario.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per scenario.")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    heuristic = load_transformers_run_config(heuristic_config)
    round_controller = load_transformers_run_config(round_controller_config)
    payload, output_path = benchmark_transformers_proposal_policy_compare_configs(
        heuristic,
        round_controller,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    table = Table(title="Proposal-Policy Compare Summary")
    table.add_column("Scenario")
    table.add_column("Wall Time (s)")
    table.add_column("Tokens/s")
    table.add_column("Target Calls")
    table.add_column("Draft Calls")
    table.add_column("Acceptance")
    table.add_column("Tok/Target Call")
    table.add_column("Peak GPU GB")

    target_only = payload["target_only"]
    target_peak = (
        "N/A"
        if target_only["peak_gpu_memory_gb"] is None
        else f'{target_only["peak_gpu_memory_gb"]:.3f}'
    )
    table.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
        f'{target_only["tokens_per_target_call"]:.3f}',
        target_peak,
    )

    for variant_name, run in payload["speculative_by_variant"].items():
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        peak = "N/A" if run["peak_gpu_memory_gb"] is None else f'{run["peak_gpu_memory_gb"]:.3f}'
        table.add_row(
            variant_name,
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
            peak,
        )

    effect = payload["round_controller_vs_heuristic"]
    effect_table = Table(title="Round-Controller vs Heuristic")
    effect_table.add_column("Metric")
    effect_table.add_column("Value")
    effect_table.add_row(
        "Wall Time Saved By Controller (s)",
        f'{effect["wall_time_sec_saved_by_round_controller"]:.6f}',
    )
    effect_table.add_row(
        "Tokens/s Ratio Controller vs Heuristic",
        f'{effect["tokens_per_sec_ratio_round_controller_vs_heuristic"]:.6f}',
    )
    effect_table.add_row(
        "Target Calls Saved By Controller",
        str(effect["target_model_calls_saved_by_round_controller"]),
    )
    effect_table.add_row(
        "Draft Calls Added By Controller",
        str(effect["draft_model_calls_added_by_round_controller"]),
    )
    acceptance_delta = effect["acceptance_rate_delta_round_controller_vs_heuristic"]
    effect_table.add_row(
        "Acceptance Delta Controller vs Heuristic",
        "N/A" if acceptance_delta is None else f"{acceptance_delta:.6f}",
    )
    paired_mean = effect.get(
        "paired_cycle_wall_time_delta_sec_round_controller_minus_heuristic_mean"
    )
    paired_median = effect.get(
        "paired_cycle_wall_time_delta_sec_round_controller_minus_heuristic_median"
    )
    paired_mad = effect.get(
        "paired_cycle_wall_time_delta_sec_round_controller_minus_heuristic_mad"
    )
    effect_table.add_row(
        "Paired Cycle Δ Mean (s)",
        "N/A" if paired_mean is None else f"{paired_mean:.6f}",
    )
    effect_table.add_row(
        "Paired Cycle Δ Median (s)",
        "N/A" if paired_median is None else f"{paired_median:.6f}",
    )
    effect_table.add_row(
        "Paired Cycle Δ MAD (s)",
        "N/A" if paired_mad is None else f"{paired_mad:.6f}",
    )

    console.print(table)
    console.print(effect_table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("benchmark-proposal-policy-prompt-set-compare-config")
def benchmark_proposal_policy_prompt_set_compare_config(
    heuristic_config: Annotated[Path, typer.Option(help="Heuristic YAML config file.")],
    controller_config: Annotated[
        list[Path],
        typer.Option(help="One or more controller YAML config files."),
    ],
    prompt_file: Annotated[
        Path,
        typer.Option(help="UTF-8 text file containing one prompt per line."),
    ],
    variant_name: Annotated[
        list[str] | None,
        typer.Option(
            help=(
                "Optional display names for controller configs. "
                "When omitted, each config stem is used."
            )
        ),
    ] = None,
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per prompt.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per prompt.")] = 3,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for benchmark JSON output."),
    ] = Path("outputs/analysis/proposal_policy_prompt_set_compare"),
) -> None:
    if not controller_config:
        raise typer.BadParameter("Provide at least one --controller-config.")
    if variant_name is not None and len(variant_name) != len(controller_config):
        raise typer.BadParameter(
            "--variant-name count must match --controller-config count."
        )

    resolved_variant_names = (
        variant_name if variant_name else [path.stem for path in controller_config]
    )
    if len(set(resolved_variant_names)) != len(resolved_variant_names):
        raise typer.BadParameter("Variant names must be unique.")

    prompts = [
        line.strip()
        for line in prompt_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise typer.BadParameter("Prompt file must contain at least one non-empty line.")

    heuristic = load_transformers_run_config(heuristic_config)
    controller_variants = {
        name: load_transformers_run_config(path)
        for name, path in zip(
            resolved_variant_names,
            controller_config,
            strict=True,
        )
    }
    payload, output_path = benchmark_transformers_proposal_policy_prompt_set_compare_configs(
        heuristic,
        controller_variants,
        prompts=prompts,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    summary = Table(title="Proposal-Policy Prompt-Set Compare Summary")
    summary.add_column("Scenario")
    summary.add_column("Wall Time (s)")
    summary.add_column("Tokens/s")
    summary.add_column("Target Calls")
    summary.add_column("Draft Calls")
    summary.add_column("Acceptance")
    summary.add_column("Tok/Target Call")

    target_only = payload["target_only"]
    summary.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
        f'{target_only["tokens_per_target_call"]:.3f}',
    )
    for variant_name_text, run in payload["speculative_by_variant"].items():
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        summary.add_row(
            variant_name_text,
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
        )

    ranking = Table(title="Variant Ranking By Aggregate Wall Time")
    ranking.add_column("Rank")
    ranking.add_column("Variant")
    ranking.add_column("Wall Time (s)")
    ranking.add_column("Tok/s")
    ranking.add_column("Saved vs Heuristic (s)")
    for row in payload["ranked_variants_by_wall_time_sec"]:
        ranking.add_row(
            str(row["rank_by_wall_time_sec"]),
            str(row["variant_name"]),
            f'{row["wall_time_sec"]:.3f}',
            f'{row["tokens_per_sec"]:.3f}',
            f'{row["wall_time_sec_saved_vs_heuristic"]:.6f}',
        )

    correctness = Table(title="Prompt-Set Correctness")
    correctness.add_column("Variant")
    correctness.add_column("Primary Ref")
    correctness.add_column("Exact Full Forward")
    correctness.add_column("Incremental Cached")
    for variant_name_text, correctness_payload in payload["correctness_by_variant"].items():
        by_reference_kernel = correctness_payload.get("by_reference_kernel", {})
        exact_payload = by_reference_kernel.get("exact_full_forward", correctness_payload)
        incremental_payload = by_reference_kernel.get("incremental_cached", correctness_payload)
        correctness.add_row(
            variant_name_text,
            str(correctness_payload.get("reference_kernel", "N/A")),
            _format_prompt_set_correctness_reference_summary(exact_payload),
            _format_prompt_set_correctness_reference_summary(incremental_payload),
        )

    console.print(summary)
    console.print(ranking)
    console.print(correctness)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("benchmark-proposal-policy-joint-search-config")
def benchmark_proposal_policy_joint_search_config(
    heuristic_config: Annotated[Path, typer.Option(help="Heuristic YAML config file.")],
    round_controller_config: Annotated[
        Path, typer.Option(help="Round-controller YAML config file.")
    ],
    future_token_value_ms: Annotated[
        list[float],
        typer.Option(
            help=(
                "Candidate proposal_cost_model_future_token_value_ms values. "
                "Repeat this option for multiple values."
            )
        ),
    ],
    verify_cost_schedule: Annotated[
        list[str],
        typer.Option(
            help=(
                "Candidate verify-cost schedules as comma-separated floats, "
                "for example: --verify-cost-schedule 18.4,24.0"
            )
        ),
    ],
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per scenario.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per scenario.")] = 3,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/analysis/proposal_policy_joint_search"
    ),
) -> None:
    heuristic = load_transformers_run_config(heuristic_config)
    round_controller = load_transformers_run_config(round_controller_config)
    verify_cost_schedules = [
        _parse_float_schedule_option(raw_value) for raw_value in verify_cost_schedule
    ]
    payload, output_path = benchmark_transformers_proposal_policy_joint_search_configs(
        heuristic,
        round_controller,
        future_token_value_ms_values=future_token_value_ms,
        verify_cost_schedules_ms_by_proposal_length=verify_cost_schedules,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    baseline_table = Table(title="Proposal-Policy Joint Search Baselines")
    baseline_table.add_column("Scenario")
    baseline_table.add_column("Wall Time (s)")
    baseline_table.add_column("Tokens/s")
    baseline_table.add_column("Target Calls")
    baseline_table.add_column("Draft Calls")
    baseline_table.add_column("Acceptance")

    target_only = payload["target_only"]
    heuristic_run = payload["heuristic"]
    baseline_table.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
    )
    baseline_table.add_row(
        "heuristic",
        f'{heuristic_run["wall_time_sec"]:.3f}',
        f'{heuristic_run["tokens_per_sec"]:.3f}',
        str(heuristic_run["target_model_calls"]),
        str(heuristic_run["draft_model_calls"]),
        (
            "N/A"
            if heuristic_run["acceptance_rate"] is None
            else f'{heuristic_run["acceptance_rate"]:.2%}'
        ),
    )

    ranking_table = Table(title="Proposal-Policy Joint Search Ranking")
    ranking_table.add_column("Rank")
    ranking_table.add_column("Variant")
    ranking_table.add_column("Future Value (ms)")
    ranking_table.add_column("Verify Schedule")
    ranking_table.add_column("Wall Time (s)")
    ranking_table.add_column("Δ vs Heuristic (s)")
    ranking_table.add_column("Tokens/s")
    ranking_table.add_column("Target Calls")
    ranking_table.add_column("Draft Calls")
    ranking_table.add_column("Acceptance")

    for row in payload["ranked_variants_by_wall_time_sec"]:
        acceptance = (
            "N/A" if row["acceptance_rate"] is None else f'{row["acceptance_rate"]:.2%}'
        )
        verify_schedule = ",".join(
            f"{value:.4f}"
            for value in row["proposal_cost_model_target_verify_ms_by_proposal_length"]
        )
        ranking_table.add_row(
            str(row["rank_by_wall_time_sec"]),
            str(row["variant_name"]),
            f'{row["future_token_value_ms"]:.4f}',
            verify_schedule,
            f'{row["wall_time_sec"]:.3f}',
            f'{row["wall_time_sec_saved_vs_heuristic"]:.6f}',
            f'{row["tokens_per_sec"]:.3f}',
            str(row["target_model_calls"]),
            str(row["draft_model_calls"]),
            acceptance,
        )

    console.print(baseline_table)
    console.print(ranking_table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("analyze-round-traces-config")
def analyze_round_traces_config(
    config: Annotated[Path, typer.Option(help="YAML config file to analyze.")],
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs before analysis.")] = 1,
    output_dir: Annotated[Path, typer.Option(help="Directory for analysis JSON output.")] = Path(
        "outputs/analysis"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = analyze_transformers_round_traces_config(
        parsed,
        warmup_runs=warmup_runs,
        output_dir=output_dir,
    )

    speculative = payload["speculative"]
    analysis = payload["round_trace_analysis"]
    summary = Table(title="Round Trace Analysis Summary")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Wall Time (s)", f'{speculative["wall_time_sec"]:.3f}')
    summary.add_row("Tokens/s", f'{speculative["tokens_per_sec"]:.3f}')
    summary.add_row("Target Calls", str(speculative["target_model_calls"]))
    summary.add_row("Draft Calls", str(speculative["draft_model_calls"]))
    summary.add_row("Acceptance", f'{speculative["acceptance_rate"]:.2%}')
    summary.add_row("Tok/Target Call", f'{speculative["tokens_per_target_call"]:.3f}')
    summary.add_row("Round Count", str(analysis["round_count"]))
    summary.add_row(
        "Accepted Histogram",
        json.dumps(analysis["accepted_count_histogram"], ensure_ascii=False),
    )
    summary.add_row(
        "Proposal Histogram",
        json.dumps(analysis["proposal_length_histogram"], ensure_ascii=False),
    )

    candidate_table = Table(title="Low-Accept Candidate Follow-Through")
    candidate_table.add_column("Max Accepted")
    candidate_table.add_column("Matches")
    candidate_table.add_column("With Next")
    candidate_table.add_column("Next Full Accept Ratio")
    candidate_table.add_column("Next Low-Accept Ratio")
    candidate_table.add_column("Next Accepted Histogram")
    for max_accepted, candidate in payload["round_trace_analysis"][
        "low_accept_candidate_analysis"
    ].items():
        candidate_table.add_row(
            max_accepted,
            str(candidate["matching_rounds_total"]),
            str(candidate["matching_rounds_with_next_round"]),
            (
                "N/A"
                if candidate["next_round_full_accept_ratio"] is None
                else f'{candidate["next_round_full_accept_ratio"]:.2%}'
            ),
            (
                "N/A"
                if candidate["next_round_low_accept_ratio"] is None
                else f'{candidate["next_round_low_accept_ratio"]:.2%}'
            ),
            json.dumps(candidate["next_round_accepted_count_histogram"], ensure_ascii=False),
        )

    console.print(summary)
    console.print(candidate_table)
    console.print(f"Saved analysis JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("calibrate-acceptance-config")
def calibrate_acceptance_config(
    config: Annotated[Path, typer.Option(help="YAML config file to analyze.")],
    max_decoder_layers: Annotated[
        list[int] | None,
        typer.Option(
            help=(
                "Optional cropped draft variants to include alongside the base draft. "
                "Repeat the option to pass multiple values."
            )
        ),
    ] = None,
    warmup_runs: Annotated[
        int,
        typer.Option(help="Warmup runs per draft variant before collecting traces."),
    ] = 1,
    repeat_runs: Annotated[
        int,
        typer.Option(help="Collected speculative runs per draft variant."),
    ] = 3,
    gap_bin_width: Annotated[
        float,
        typer.Option(help="Gap bin width used by the acceptance calibration artifact."),
    ] = 0.5,
    max_gap: Annotated[
        float,
        typer.Option(help="Maximum clamped logit-gap value stored in the artifact."),
    ] = 8.0,
    smoothing_alpha: Annotated[
        float,
        typer.Option(help="Laplace-style smoothing coefficient for calibration counts."),
    ] = 2.0,
    min_bin_samples: Annotated[
        int,
        typer.Option(help="Minimum samples before a gap bin is trusted directly."),
    ] = 4,
    min_step_samples: Annotated[
        int,
        typer.Option(help="Minimum samples before a step-level prior is trusted directly."),
    ] = 4,
    low_accept_max_accepted_tokens: Annotated[
        int,
        typer.Option(help="Accepted-token cutoff used when naming low-accept round states."),
    ] = 1,
    output_dir: Annotated[Path, typer.Option(help="Directory for analysis JSON output.")] = Path(
        "outputs/analysis"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = calibrate_transformers_acceptance_model_config(
        parsed,
        max_decoder_layers=max_decoder_layers,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        gap_bin_width=gap_bin_width,
        max_gap=max_gap,
        smoothing_alpha=smoothing_alpha,
        min_bin_samples=min_bin_samples,
        min_step_samples=min_step_samples,
        low_accept_max_accepted_tokens=low_accept_max_accepted_tokens,
        output_dir=output_dir,
    )

    summary = Table(title="Acceptance Calibration Summary")
    summary.add_column("Variant")
    summary.add_column("Layer Label")
    summary.add_column("Runs")
    summary.add_column("Spec Rounds")
    summary.add_column("Gap Examples")
    summary.add_column("Acceptance")
    for variant_name, variant_summary in payload["draft_variants"].items():
        summary.add_row(
            variant_name,
            str(variant_summary["layer_variant_label"]),
            str(variant_summary["run_count"]),
            str(variant_summary["speculative_round_count"]),
            str(variant_summary["verified_gap_example_count"]),
            f'{variant_summary["acceptance_rate_mean"]:.2%}',
        )

    metadata = payload["calibration"]["metadata"]
    metadata_table = Table(title="Calibration Metadata")
    metadata_table.add_column("Field")
    metadata_table.add_column("Value")
    metadata_table.add_row("Gap Bin Width", str(metadata["gap_bin_width"]))
    metadata_table.add_row("Max Gap", str(metadata["max_gap"]))
    metadata_table.add_row("Smoothing Alpha", str(metadata["smoothing_alpha"]))
    metadata_table.add_row("Min Bin Samples", str(metadata["min_bin_samples"]))
    metadata_table.add_row("Min Step Samples", str(metadata["min_step_samples"]))
    metadata_table.add_row(
        "Low-Accept Cutoff",
        str(metadata["low_accept_max_accepted_tokens"]),
    )

    console.print(summary)
    console.print(metadata_table)
    console.print(f"Saved calibration JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("fit-learned-round-controller-config")
def fit_learned_round_controller_config(
    config: Annotated[Path, typer.Option(help="YAML config file to use for data collection.")],
    prompt_file: Annotated[
        Path | None,
        typer.Option(
            help=(
                "Optional UTF-8 text file containing one prompt per line. "
                "When omitted, the prompt from the YAML config is used."
            )
        ),
    ] = None,
    warmup_runs: Annotated[
        int,
        typer.Option(help="Warmup runs per prompt before collecting traces."),
    ] = 1,
    repeat_runs: Annotated[
        int,
        typer.Option(help="Collected speculative runs per prompt."),
    ] = 1,
    model_type: Annotated[
        str,
        typer.Option(help="Offline learned-controller model type: linear or mlp."),
    ] = "linear",
    total_length_target_mode: Annotated[
        str,
        typer.Option(
            help=(
                "Target mode used only for learned_total_length fitting: "
                "utility_proxy, gain_vs_stop, runtime_aligned, or wall_clock_aligned."
            )
        ),
    ] = "gain_vs_stop",
    total_length_training_style: Annotated[
        str,
        typer.Option(
            help=(
                "Training style used only for learned_total_length fitting: "
                "regression, action_selector, action_selector_cost_sensitive, "
                "or action_selector_hybrid."
            )
        ),
    ] = "action_selector",
    total_length_selector_regret_weight: Annotated[
        float,
        typer.Option(
            help=(
                "Expected-regret regularizer weight used by the "
                "action_selector_hybrid training style."
            )
        ),
    ] = LEARNED_ROUND_CONTROLLER_HYBRID_REGRET_WEIGHT_DEFAULT,
    hidden_dim: Annotated[
        int,
        typer.Option(help="Hidden width used only for the mlp controller."),
    ] = 8,
    epochs: Annotated[
        int,
        typer.Option(help="Offline optimization epochs."),
    ] = 200,
    learning_rate: Annotated[
        float,
        typer.Option(help="Offline optimization learning rate."),
    ] = 0.05,
    validation_fraction: Annotated[
        float,
        typer.Option(help="Validation split fraction used during fitting."),
    ] = 0.25,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for the fit report, dataset, and artifact JSON files."),
    ] = Path("outputs/analysis/learned_round_controller"),
) -> None:
    parsed = load_transformers_run_config(config)
    prompts = (
        [
            line.strip()
            for line in prompt_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if prompt_file is not None
        else None
    )
    payload, output_path, artifact_path = fit_transformers_learned_round_controller_config(
        parsed,
        prompts=prompts,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        model_type=model_type,  # type: ignore[arg-type]
        total_length_target_mode=total_length_target_mode,  # type: ignore[arg-type]
        total_length_training_style=(  # type: ignore[arg-type]
            total_length_training_style
        ),
        total_length_selector_regret_weight=total_length_selector_regret_weight,
        hidden_dim=hidden_dim,
        epochs=epochs,
        learning_rate=learning_rate,
        validation_fraction=validation_fraction,
        output_dir=output_dir,
    )

    summary = Table(title="Learned Round Controller Fit")
    summary.add_column("Field")
    summary.add_column("Value")
    training_summary = payload["training_summary"]
    summary.add_row("Model Type", str(payload["config"]["model_type"]))
    summary.add_row("Objective", str(training_summary.get("objective_type", "unknown")))
    if payload["config"].get("total_length_target_mode") is not None:
        summary.add_row(
            "Target Mode",
            str(payload["config"]["total_length_target_mode"]),
        )
    if payload["config"].get("total_length_training_style") is not None:
        summary.add_row(
            "Training Style",
            str(payload["config"]["total_length_training_style"]),
        )
    if training_summary.get("selector_regret_weight") is not None:
        summary.add_row(
            "Selector Regret Weight",
            str(training_summary["selector_regret_weight"]),
        )
    summary.add_row("Prompt Count", str(payload["prompt_count"]))
    summary.add_row(
        "Generation Count",
        str(payload["collection_summary"]["generation_count"]),
    )
    summary.add_row("Example Count", str(payload["collection_summary"]["example_count"]))
    if "positive_label_ratio" in training_summary:
        summary.add_row(
            "Positive Label Ratio",
            str(training_summary["positive_label_ratio"]),
        )
    if "validation_selection_accuracy" in training_summary:
        summary.add_row(
            "Validation Selection Acc",
            str(training_summary["validation_selection_accuracy"]),
        )
    summary.add_row(
        "Validation Policy Gain (ms)",
        str(training_summary.get("validation_policy_gain_ms")),
    )
    if "validation_regret_ms" in training_summary:
        summary.add_row(
            "Validation Regret (ms)",
            str(training_summary["validation_regret_ms"]),
        )
    if "threshold" in training_summary:
        summary.add_row("Threshold", str(training_summary["threshold"]))

    console.print(summary)
    console.print(f"Saved fit report JSON to: {output_path}")
    console.print(f"Saved learned controller artifact to: {artifact_path}")
    _print_json_payload(payload)


@app.command("benchmark-draft-layer-sweep-config")
def benchmark_draft_layer_sweep_config(
    config: Annotated[Path, typer.Option(help="YAML config file to benchmark.")],
    layer_counts: Annotated[
        list[int],
        typer.Option(
            help="Draft max_decoder_layers values to compare against the configured base."
        ),
    ],
    round_single_step_after_correction: Annotated[
        bool,
        typer.Option(help="Whether to enable the safe after-correction single-step gate."),
    ] = False,
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs per scenario.")] = 1,
    repeat_runs: Annotated[int, typer.Option(help="Number of measured runs per scenario.")] = 3,
    output_dir: Annotated[Path, typer.Option(help="Directory for benchmark JSON output.")] = Path(
        "outputs/benchmarks"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = benchmark_transformers_draft_layer_sweep_config(
        parsed,
        max_decoder_layers=layer_counts,
        round_single_step_after_correction=round_single_step_after_correction,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_dir=output_dir,
    )

    table = Table(title="Draft Layer Sweep Summary")
    table.add_column("Scenario")
    table.add_column("Wall Time (s)")
    table.add_column("Tokens/s")
    table.add_column("Target Calls")
    table.add_column("Draft Calls")
    table.add_column("Acceptance")
    table.add_column("Tok/Target Call")
    table.add_column("Peak GPU GB")

    target_only = payload["target_only"]
    target_peak = (
        "N/A"
        if target_only["peak_gpu_memory_gb"] is None
        else f'{target_only["peak_gpu_memory_gb"]:.3f}'
    )
    table.add_row(
        "target_only",
        f'{target_only["wall_time_sec"]:.3f}',
        f'{target_only["tokens_per_sec"]:.3f}',
        str(target_only["target_model_calls"]),
        str(target_only["draft_model_calls"]),
        "N/A",
        f'{target_only["tokens_per_target_call"]:.3f}',
        target_peak,
    )

    for variant_name, run in payload["speculative_by_variant"].items():
        acceptance = "N/A" if run["acceptance_rate"] is None else f'{run["acceptance_rate"]:.2%}'
        peak = "N/A" if run["peak_gpu_memory_gb"] is None else f'{run["peak_gpu_memory_gb"]:.3f}'
        table.add_row(
            variant_name,
            f'{run["wall_time_sec"]:.3f}',
            f'{run["tokens_per_sec"]:.3f}',
            str(run["target_model_calls"]),
            str(run["draft_model_calls"]),
            acceptance,
            f'{run["tokens_per_target_call"]:.3f}',
            peak,
        )

    console.print(table)
    console.print(f"Saved benchmark JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("profile-config")
def profile_config(
    config: Annotated[Path, typer.Option(help="YAML config file to profile.")],
    mode: Annotated[
        str,
        typer.Option(help="Which mode to profile: target_only, speculative, or both."),
    ] = "both",
    warmup_runs: Annotated[int, typer.Option(help="Number of warmup runs before profiling.")] = 1,
    top_n: Annotated[int, typer.Option(help="How many timed steps to display per mode.")] = 12,
    output_dir: Annotated[Path, typer.Option(help="Directory for profiling JSON output.")] = Path(
        "outputs/profiles"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = profile_transformers_config(
        parsed,
        mode=mode,
        warmup_runs=warmup_runs,
        output_dir=output_dir,
    )

    for key in ("target_only", "speculative"):
        if key not in payload:
            continue
        run = payload[key]
        table = Table(title=f"Profile Summary: {run['mode']}")
        table.add_column("Step")
        table.add_column("Calls")
        table.add_column("Total ms")
        table.add_column("Self ms")
        table.add_column("Wall Share")
        for stat in run["profile"]["stats"][:top_n]:
            table.add_row(
                stat["name"],
                str(stat["call_count"]),
                f'{stat["total_wall_time_sec"] * 1000:.3f}',
                f'{stat["self_wall_time_sec"] * 1000:.3f}',
                f'{stat["share_of_wall_time"]:.2%}',
            )
        console.print(table)

    console.print(f"Saved profile JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("analyze-draft-verify-tradeoff-config")
def analyze_draft_verify_tradeoff_config(
    config: Annotated[Path, typer.Option(help="YAML config file to analyze.")],
    gammas: Annotated[
        list[int],
        typer.Option(help="Gamma values to compare in one shared-process tradeoff analysis."),
    ],
    benchmark_warmup_runs: Annotated[
        int,
        typer.Option(help="Warmup runs per scenario for the embedded gamma sweep benchmark."),
    ] = 1,
    benchmark_repeat_runs: Annotated[
        int,
        typer.Option(help="Measured runs per scenario for the embedded gamma sweep benchmark."),
    ] = 3,
    breakdown_warmup_runs: Annotated[
        int,
        typer.Option(help="Uninstrumented warmup runs per gamma before collecting traces."),
    ] = 1,
    breakdown_prefix_token_count: Annotated[
        int,
        typer.Option(help="Fixed prefix token count used for the shadow draft breakdown probes."),
    ] = 64,
    output_dir: Annotated[Path, typer.Option(help="Directory for analysis JSON output.")] = Path(
        "outputs/analyses"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = analyze_transformers_draft_verify_tradeoff_config(
        parsed,
        gamma_values=gammas,
        benchmark_warmup_runs=benchmark_warmup_runs,
        benchmark_repeat_runs=benchmark_repeat_runs,
        breakdown_warmup_runs=breakdown_warmup_runs,
        breakdown_prefix_token_count=breakdown_prefix_token_count,
        output_dir=output_dir,
    )

    benchmark = payload["benchmark"]
    breakdown_by_gamma = payload["draft_breakdown_by_gamma"]
    tradeoff_vs_baseline = payload["tradeoff_vs_baseline"]

    summary_table = Table(title="Draft Verify Tradeoff Summary")
    summary_table.add_column("Gamma")
    summary_table.add_column("Wall Time (s)")
    summary_table.add_column("Target Verify")
    summary_table.add_column("Draft Calls")
    summary_table.add_column("Draft Layer ms*")
    summary_table.add_column("Proposal ms*")
    summary_table.add_column("Catch-up ms*")
    summary_table.add_column("Replay ms*")
    for gamma_text in benchmark["speculative_by_gamma"]:
        benchmark_run = benchmark["speculative_by_gamma"][gamma_text]
        breakdown = breakdown_by_gamma[gamma_text]
        layer_by_label = breakdown["draft_decoder_layer_time_ms_by_label"]
        replay_ms = (
            float(layer_by_label.get("draft.rejection_replay_append_tokens", 0.0))
            + float(layer_by_label.get("draft.rejection_recovery_append_token", 0.0))
        )
        summary_table.add_row(
            gamma_text,
            f'{benchmark_run["wall_time_sec"]:.3f}',
            str(breakdown["target_verify_calls"]),
            str(breakdown["draft_model_calls"]),
            f'{breakdown["draft_decoder_layer_time_ms_total"]:.3f}',
            f'{layer_by_label.get("draft.proposal_append_token", 0.0):.3f}',
            f'{layer_by_label.get("draft.all_accepted_catchup_append_tokens", 0.0):.3f}',
            f"{replay_ms:.3f}",
        )
    console.print(summary_table)
    console.print("* Draft layer times are estimated from a shadow eager draft breakdown probe.")

    tradeoff_table = Table(title="Per Saved Target Verify Cost")
    tradeoff_table.add_column("Gamma")
    tradeoff_table.add_column("Saved Verify")
    tradeoff_table.add_column("Extra Draft Layer ms")
    tradeoff_table.add_column("ms / Saved Verify")
    for gamma_text, comparison in tradeoff_vs_baseline.items():
        per_saved = comparison["extra_draft_decoder_layer_time_ms_per_saved_target_verify"]
        tradeoff_table.add_row(
            gamma_text,
            str(comparison["saved_target_verify_calls_vs_baseline"]),
            f'{comparison["extra_draft_decoder_layer_time_ms_vs_baseline"]:.3f}',
            "N/A" if per_saved is None else f"{per_saved:.3f}",
        )
    console.print(tradeoff_table)

    console.print(f"Saved draft verify tradeoff JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("probe-cache-config")
def probe_cache_config(
    config: Annotated[Path, typer.Option(help="YAML config file to probe.")],
    model_role: Annotated[
        str,
        typer.Option(help="Which model to probe: draft, target, or both."),
    ] = "both",
    probe_text: Annotated[str | None, typer.Option(help="Optional probe text override.")] = None,
    prefix_token_count: Annotated[int, typer.Option(help="Prefix token count for the probe.")] = 8,
    chunk_token_count: Annotated[int, typer.Option(help="Chunk token count for the probe.")] = 4,
) -> None:
    parsed = load_transformers_run_config(config)
    payload = probe_transformers_cache_alignment(
        parsed,
        model_role=model_role,
        probe_text=probe_text,
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
    )

    table = Table(title="Cache Alignment Probe")
    table.add_column("Role")
    table.add_column("Model")
    table.add_column("Prefix Diff")
    table.add_column("Single Diff")
    table.add_column("Single Top-1")
    table.add_column("Multi Max Diff")
    table.add_column("Multi Mean Diff")
    table.add_column("Multi Top-1")

    for result in payload["models"]:
        table.add_row(
            result["role"],
            result["model_name"],
            f'{result["prefix_prechunk_max_abs_diff"]:.6f}',
            f'{result["single_append_max_abs_diff"]:.6f}',
            str(result["single_append_argmax_match"]),
            f'{result["multi_append_max_abs_diff"]:.6f}',
            f'{result["multi_append_mean_abs_diff"]:.6f}',
            f'{result["multi_append_argmax_match_count"]}/{result["chunk_token_count"]}',
        )

    console.print(table)
    _print_json_payload(payload)


@app.command("probe-runtime-config")
def probe_runtime_config(
    config: Annotated[Path, typer.Option(help="YAML config file to probe.")],
    model_role: Annotated[
        str,
        typer.Option(help="Which model to probe: draft, target, or both."),
    ] = "draft",
    probe_text: Annotated[str | None, typer.Option(help="Optional probe text override.")] = None,
    prefix_token_count: Annotated[int, typer.Option(help="Prefix token count for the probe.")] = 16,
    chunk_token_count: Annotated[int, typer.Option(help="Chunk token count for the probe.")] = 4,
    warmup_iterations: Annotated[
        int,
        typer.Option(help="Warmup iterations per kernel before timing."),
    ] = 8,
    measure_iterations: Annotated[
        int,
        typer.Option(help="Measured iterations per kernel."),
    ] = 32,
    output_dir: Annotated[Path, typer.Option(help="Directory for probe JSON output.")] = Path(
        "outputs/probes"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = probe_transformers_decode_runtime(
        parsed,
        model_role=model_role,
        probe_text=probe_text,
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        output_dir=output_dir,
    )

    for model in payload["models"]:
        table = Table(title=f"Runtime Probe: {model['role']}")
        table.add_column("Kernel")
        table.add_column("Mean ms")
        table.add_column("Median ms")
        table.add_column("Std ms")
        table.add_column("Tok/s")
        table.add_column("Max Diff")
        table.add_column("Top-1 Match")
        for kernel in model["kernels"]:
            tokens_per_sec = (
                "N/A"
                if kernel["tokens_per_sec"] is None
                else f'{kernel["tokens_per_sec"]:.2f}'
            )
            max_diff = (
                "N/A"
                if kernel["max_abs_diff_vs_reference"] is None
                else f'{kernel["max_abs_diff_vs_reference"]:.6f}'
            )
            comparison_count = kernel.get("comparison_position_count_vs_reference")
            if comparison_count is None:
                comparison_count = kernel["comparison_sample_count_vs_reference"]
            argmax_match = (
                "N/A"
                if kernel["argmax_match_count_vs_reference"] is None
                else f"{kernel['argmax_match_count_vs_reference']}/{comparison_count}"
            )
            table.add_row(
                kernel["kernel_name"],
                f'{kernel["mean_wall_time_sec"] * 1000:.3f}',
                f'{kernel["median_wall_time_sec"] * 1000:.3f}',
                f'{kernel["std_wall_time_sec"] * 1000:.3f}',
                tokens_per_sec,
                max_diff,
                argmax_match,
            )
        console.print(table)

    console.print(f"Saved runtime probe JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("probe-target-verify-breakdown-config")
def probe_target_verify_breakdown_config(
    config: Annotated[Path, typer.Option(help="YAML config file to probe.")],
    probe_text: Annotated[str | None, typer.Option(help="Optional probe text override.")] = None,
    prefix_token_count: Annotated[int, typer.Option(help="Prefix token count for the probe.")] = 16,
    chunk_token_count: Annotated[int, typer.Option(help="Chunk token count for the probe.")] = 4,
    warmup_iterations: Annotated[
        int,
        typer.Option(help="Warmup iterations before timing module breakdown."),
    ] = 1,
    measure_iterations: Annotated[
        int,
        typer.Option(help="Measured iterations for module breakdown."),
    ] = 4,
    output_dir: Annotated[Path, typer.Option(help="Directory for probe JSON output.")] = Path(
        "outputs/probes"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = probe_transformers_target_verify_forward_breakdown(
        parsed,
        probe_text=probe_text,
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        output_dir=output_dir,
    )

    result = payload["result"]

    wrapper_table = Table(title="Target Verify Wrapper Breakdown")
    wrapper_table.add_column("Step")
    wrapper_table.add_column("Calls")
    wrapper_table.add_column("Total ms")
    wrapper_table.add_column("Self ms")
    wrapper_table.add_column("Share")
    for stat in result["wrapper_profile_stats"]:
        wrapper_table.add_row(
            stat["name"],
            str(stat["call_count"]),
            f'{stat["total_wall_time_sec"] * 1000:.3f}',
            f'{stat["self_wall_time_sec"] * 1000:.3f}',
            f'{stat["share_of_wall_time"]:.2%}',
        )
    console.print(wrapper_table)

    module_table = Table(title="Target Verify Forward Module Breakdown")
    module_table.add_column("Module")
    module_table.add_column("Calls")
    module_table.add_column("Total ms")
    module_table.add_column("Avg ms")
    module_table.add_column("Share")
    for stat in result["module_group_stats"]:
        module_table.add_row(
            stat["name"],
            str(stat["call_count"]),
            f'{stat["total_wall_time_sec"] * 1000:.3f}',
            f'{stat["avg_wall_time_sec"] * 1000:.3f}',
            f'{stat["share_of_total_measured_sec"]:.2%}',
        )
    console.print(module_table)

    console.print(f"Saved target verify breakdown JSON to: {output_path}")
    _print_json_payload(payload)


@app.command("probe-session-breakdown-config")
def probe_session_breakdown_config(
    config: Annotated[Path, typer.Option(help="YAML config file to probe.")],
    model_role: Annotated[
        str,
        typer.Option(help="Which model to probe: draft, target, or both."),
    ] = "draft",
    operation_name: Annotated[
        str,
        typer.Option(help="Which session operation to probe: append_token or append_tokens."),
    ] = "append_token",
    token_count: Annotated[
        int,
        typer.Option(help="How many tokens the session operation consumes per call."),
    ] = 1,
    probe_text: Annotated[str | None, typer.Option(help="Optional probe text override.")] = None,
    prefix_token_count: Annotated[int, typer.Option(help="Prefix token count for the probe.")] = 64,
    warmup_iterations: Annotated[
        int,
        typer.Option(help="Warmup iterations before timing wrapper/module breakdown."),
    ] = 1,
    measure_iterations: Annotated[
        int,
        typer.Option(help="Measured iterations for wrapper/module breakdown."),
    ] = 4,
    output_dir: Annotated[Path, typer.Option(help="Directory for probe JSON output.")] = Path(
        "outputs/probes"
    ),
) -> None:
    parsed = load_transformers_run_config(config)
    payload, output_path = probe_transformers_session_forward_breakdown(
        parsed,
        model_role=model_role,
        probe_text=probe_text,
        prefix_token_count=prefix_token_count,
        token_count=token_count,
        operation_name=operation_name,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        output_dir=output_dir,
    )

    for result in payload["results"]:
        wrapper_table = Table(
            title=f"Session Wrapper Breakdown: {result['role']} {result['operation_name']}"
        )
        wrapper_table.add_column("Step")
        wrapper_table.add_column("Calls")
        wrapper_table.add_column("Total ms")
        wrapper_table.add_column("Self ms")
        wrapper_table.add_column("Share")
        for stat in result["wrapper_profile_stats"]:
            wrapper_table.add_row(
                stat["name"],
                str(stat["call_count"]),
                f'{stat["total_wall_time_sec"] * 1000:.3f}',
                f'{stat["self_wall_time_sec"] * 1000:.3f}',
                f'{stat["share_of_wall_time"]:.2%}',
            )
        console.print(wrapper_table)

        module_table = Table(
            title=f"Session Forward Module Breakdown: {result['role']} {result['operation_name']}"
        )
        module_table.add_column("Module")
        module_table.add_column("Calls")
        module_table.add_column("Total ms")
        module_table.add_column("Avg ms")
        module_table.add_column("Share")
        for stat in result["module_group_stats"]:
            module_table.add_row(
                stat["name"],
                str(stat["call_count"]),
                f'{stat["total_wall_time_sec"] * 1000:.3f}',
                f'{stat["avg_wall_time_sec"] * 1000:.3f}',
                f'{stat["share_of_total_measured_sec"]:.2%}',
            )
        console.print(module_table)

    console.print(f"Saved session breakdown JSON to: {output_path}")
    _print_json_payload(payload)


def main() -> None:
    app()


def _run_transformers_config(config: TransformersRunConfig) -> None:
    draft_adapter = HFModelAdapter.from_pretrained(config.draft_model)
    target_adapter = HFModelAdapter.from_pretrained(config.target_model)
    decoder = SpeculativeDecoder(
        draft_adapter,
        target_adapter,
        decode_config=config.decode,
        sampling_config=config.sampling,
        seed=config.seed,
    )
    result = decoder.generate_from_text(config.prompt)
    payload = {
        "runtime": config.runtime,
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
        "prompt": config.prompt,
        "generated_token_ids": result.generated_token_ids,
        "generated_text": target_adapter.decode(result.generated_token_ids),
        "metrics": {
            "draft_model_calls": result.metrics.draft_model_calls,
            "target_model_calls": result.metrics.target_model_calls,
            "acceptance_rate": result.metrics.acceptance_rate,
            "tokens_per_target_call": result.metrics.tokens_per_target_call,
        },
    }
    _print_json_payload(payload)


def _measure_adapter_session_runtime(
    adapter,
    prompt_ids: list[int],
    *,
    append_steps: int,
) -> tuple[float, float]:
    _sync_cuda_if_needed()
    started = time.perf_counter()
    session = adapter.start_session(prompt_ids)
    _sync_cuda_if_needed()
    start_session_ms = (time.perf_counter() - started) * 1000.0

    next_token_id = int(torch.argmax(session.current_logits).item())
    append_durations_ms: list[float] = []
    for _ in range(append_steps):
        _sync_cuda_if_needed()
        started = time.perf_counter()
        session.append_token(next_token_id)
        _sync_cuda_if_needed()
        append_durations_ms.append((time.perf_counter() - started) * 1000.0)
        next_token_id = int(torch.argmax(session.current_logits).item())

    return start_session_ms, sum(append_durations_ms) / len(append_durations_ms)


def _sync_cuda_if_needed() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_demo_models() -> tuple[BigramModelAdapter, BigramModelAdapter]:
    vocabulary = ["A", "B", "C", "<eos>"]
    target_model = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.70, 0.20, 0.10, 0.00],
        transition_probabilities={
            "A": [0.10, 0.80, 0.10, 0.00],
            "B": [0.10, 0.10, 0.70, 0.10],
            "C": [0.00, 0.00, 0.00, 1.00],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="target-demo",
    )
    draft_model = BigramModelAdapter.from_probabilities(
        vocabulary=vocabulary,
        start_probabilities=[0.60, 0.25, 0.15, 0.00],
        transition_probabilities={
            "A": [0.10, 0.20, 0.70, 0.00],
            "B": [0.20, 0.20, 0.50, 0.10],
            "C": [0.00, 0.00, 0.10, 0.90],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="draft-demo",
    )
    return draft_model, target_model


if __name__ == "__main__":
    main()
