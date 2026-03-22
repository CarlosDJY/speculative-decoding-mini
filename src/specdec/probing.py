from __future__ import annotations

import copy
import gc
import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import torch

from .adapters.hf import (
    HFModelAdapter,
    forward_causal_lm,
    prepare_input_ids,
    resolve_cudagraphs_decode_probe_handles,
)
from .config import HFModelConfig, TransformersRunConfig
from .forward_breakdown import (
    ForwardModuleProbeStat,
    ForwardModuleTimingRecorder,
    aggregate_forward_module_probe_stats,
    resolve_forward_breakdown_targets,
)
from .profiling import profiling_session

ModelRole = Literal["draft", "target", "both"]


@dataclass(frozen=True)
class CacheAlignmentProbeResult:
    role: str
    model_name: str
    resolved_probe_text: str
    total_probe_tokens: int
    prefix_token_count: int
    chunk_token_count: int
    prefix_prechunk_max_abs_diff: float
    prefix_prechunk_argmax_match: bool
    single_append_max_abs_diff: float
    single_append_argmax_match: bool
    multi_append_max_abs_diff: float
    multi_append_mean_abs_diff: float
    multi_append_argmax_match_count: int
    multi_append_argmax_match_ratio: float
    multi_append_position_max_abs_diff: list[float]


@dataclass(frozen=True)
class RuntimeKernelProbeResult:
    kernel_name: str
    description: str
    token_count_per_call: int
    warmup_iterations: int
    measure_iterations: int
    mean_wall_time_sec: float
    median_wall_time_sec: float
    std_wall_time_sec: float
    min_wall_time_sec: float
    max_wall_time_sec: float
    tokens_per_sec: float | None
    max_abs_diff_vs_reference: float | None
    mean_abs_diff_vs_reference: float | None
    comparison_sample_count_vs_reference: int | None
    comparison_position_count_vs_reference: int | None
    argmax_match_count_vs_reference: int | None
    argmax_match_ratio_vs_reference: float | None


@dataclass(frozen=True)
class RuntimeModelProbeResult:
    role: str
    model_name: str
    resolved_probe_text: str
    total_probe_tokens: int
    prefix_token_count: int
    chunk_token_count: int
    cache_implementation: str
    compile_enabled: bool
    compile_backend: str
    compile_mode: str | None
    kernels: list[RuntimeKernelProbeResult]


@dataclass(frozen=True)
class TargetVerifyForwardBreakdownProbeResult:
    role: str
    model_name: str
    resolved_probe_text: str
    total_probe_tokens: int
    prefix_token_count: int
    chunk_token_count: int
    cache_implementation: str
    wrapper_profile_total_wall_time_sec: float
    wrapper_profile_stats: list[dict[str, Any]]
    module_measure_iterations: int
    synchronize_cuda_per_module: bool
    module_group_stats: list[ForwardModuleProbeStat]
    module_stats: list[ForwardModuleProbeStat]


@dataclass(frozen=True)
class SessionForwardBreakdownProbeResult:
    role: str
    model_name: str
    operation_name: str
    token_count: int
    resolved_probe_text: str
    total_probe_tokens: int
    prefix_token_count: int
    cache_implementation: str
    wrapper_profile_total_wall_time_sec: float
    wrapper_profile_stats: list[dict[str, Any]]
    module_measure_iterations: int
    synchronize_cuda_per_module: bool
    module_group_stats: list[ForwardModuleProbeStat]
    module_stats: list[ForwardModuleProbeStat]


def probe_transformers_cache_alignment(
    config: TransformersRunConfig,
    *,
    model_role: ModelRole = "both",
    probe_text: str | None = None,
    prefix_token_count: int = 8,
    chunk_token_count: int = 4,
) -> dict:
    role_to_config = _select_role_configs(config, model_role)
    results: list[dict] = []

    for role, model_config in role_to_config:
        adapter = HFModelAdapter.from_pretrained(model_config)
        try:
            result = probe_hf_model_cache_alignment(
                adapter,
                base_text=probe_text or config.prompt,
                role=role,
                prefix_token_count=prefix_token_count,
                chunk_token_count=chunk_token_count,
            )
            results.append(asdict(result))
        finally:
            _release_model(adapter)

    return {
        "requested_probe_text": probe_text,
        "prefix_token_count": prefix_token_count,
        "chunk_token_count": chunk_token_count,
        "models": results,
    }


def probe_transformers_decode_runtime(
    config: TransformersRunConfig,
    *,
    model_role: ModelRole = "draft",
    probe_text: str | None = None,
    prefix_token_count: int = 16,
    chunk_token_count: int = 4,
    warmup_iterations: int = 8,
    measure_iterations: int = 32,
    output_dir: str | Path = "outputs/probes",
) -> tuple[dict, Path]:
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be >= 0")
    if measure_iterations <= 0:
        raise ValueError("measure_iterations must be > 0")

    role_to_config = _select_role_configs(config, model_role)
    results: list[dict] = []

    for role, model_config in role_to_config:
        adapter = HFModelAdapter.from_pretrained(model_config)
        try:
            result = probe_hf_model_decode_runtime(
                adapter,
                model_config=model_config,
                base_text=probe_text or config.prompt,
                role=role,
                prefix_token_count=prefix_token_count,
                chunk_token_count=chunk_token_count,
                warmup_iterations=warmup_iterations,
                measure_iterations=measure_iterations,
            )
            results.append(asdict(result))
        finally:
            _release_model(adapter)

    payload = {
        "requested_probe_text": probe_text,
        "prefix_token_count": prefix_token_count,
        "chunk_token_count": chunk_token_count,
        "warmup_iterations": warmup_iterations,
        "measure_iterations": measure_iterations,
        "models": results,
    }
    output_path = _write_probe_payload(
        payload,
        output_dir=output_dir,
        filename_prefix="decode_runtime_probe",
    )
    return payload, output_path


def probe_transformers_target_verify_forward_breakdown(
    config: TransformersRunConfig,
    *,
    probe_text: str | None = None,
    prefix_token_count: int = 16,
    chunk_token_count: int = 4,
    warmup_iterations: int = 1,
    measure_iterations: int = 4,
    output_dir: str | Path = "outputs/probes",
) -> tuple[dict, Path]:
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be >= 0")
    if measure_iterations <= 0:
        raise ValueError("measure_iterations must be > 0")

    adapter = HFModelAdapter.from_pretrained(config.target_model)
    try:
        result = probe_hf_target_verify_forward_breakdown(
            adapter,
            base_text=probe_text or config.prompt,
            prefix_token_count=prefix_token_count,
            chunk_token_count=chunk_token_count,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
        )
    finally:
        _release_model(adapter)

    payload = {
        "requested_probe_text": probe_text,
        "prefix_token_count": prefix_token_count,
        "chunk_token_count": chunk_token_count,
        "warmup_iterations": warmup_iterations,
        "measure_iterations": measure_iterations,
        "result": asdict(result),
    }
    output_path = _write_probe_payload(
        payload,
        output_dir=output_dir,
        filename_prefix="target_verify_forward_breakdown_probe",
    )
    return payload, output_path


def probe_transformers_session_forward_breakdown(
    config: TransformersRunConfig,
    *,
    model_role: ModelRole = "draft",
    probe_text: str | None = None,
    prefix_token_count: int = 64,
    token_count: int = 1,
    operation_name: str = "append_token",
    warmup_iterations: int = 1,
    measure_iterations: int = 4,
    output_dir: str | Path = "outputs/probes",
) -> tuple[dict, Path]:
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be >= 0")
    if measure_iterations <= 0:
        raise ValueError("measure_iterations must be > 0")

    role_to_config = _select_role_configs(config, model_role)
    results: list[dict] = []

    for role, model_config in role_to_config:
        adapter = HFModelAdapter.from_pretrained(model_config)
        try:
            result = probe_hf_session_forward_breakdown(
                adapter,
                base_text=probe_text or config.prompt,
                role=role,
                prefix_token_count=prefix_token_count,
                token_count=token_count,
                operation_name=operation_name,
                warmup_iterations=warmup_iterations,
                measure_iterations=measure_iterations,
            )
            results.append(asdict(result))
        finally:
            _release_model(adapter)

    payload = {
        "requested_probe_text": probe_text,
        "model_role": model_role,
        "prefix_token_count": prefix_token_count,
        "token_count": token_count,
        "operation_name": operation_name,
        "warmup_iterations": warmup_iterations,
        "measure_iterations": measure_iterations,
        "results": results,
    }
    output_path = _write_probe_payload(
        payload,
        output_dir=output_dir,
        filename_prefix="session_forward_breakdown_probe",
    )
    return payload, output_path


def probe_hf_model_cache_alignment(
    adapter: HFModelAdapter,
    *,
    base_text: str,
    role: str,
    prefix_token_count: int,
    chunk_token_count: int,
) -> CacheAlignmentProbeResult:
    minimum_token_count = prefix_token_count + chunk_token_count
    resolved_probe_text, token_ids = ensure_probe_token_budget(
        adapter,
        base_text=base_text,
        minimum_token_count=minimum_token_count,
    )
    prefix_token_ids, chunk_token_ids = split_probe_token_ids(
        token_ids,
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
    )
    single_token_id = [chunk_token_ids[0]]

    prefix_outputs = forward_causal_lm(
        adapter.model,
        input_ids=prepare_input_ids(adapter.device, prefix_token_ids),
        keep_last_only=True,
    )
    prefix_reference = _to_float_cpu(prefix_outputs.logits[0, -1])

    full_single_outputs = forward_causal_lm(
        adapter.model,
        input_ids=prepare_input_ids(adapter.device, prefix_token_ids + single_token_id),
    )
    prefix_prechunk_reference = _to_float_cpu(
        full_single_outputs.logits[0, len(prefix_token_ids) - 1]
    )
    cached_single_outputs = forward_causal_lm(
        adapter.model,
        input_ids=prepare_input_ids(adapter.device, single_token_id),
        past_key_values=copy.deepcopy(prefix_outputs.past_key_values),
    )
    single_append_reference = _to_float_cpu(full_single_outputs.logits[0, len(prefix_token_ids)])
    single_append_actual = _to_float_cpu(cached_single_outputs.logits[0, 0])

    full_multi_outputs = forward_causal_lm(
        adapter.model,
        input_ids=prepare_input_ids(adapter.device, prefix_token_ids + chunk_token_ids),
    )
    cached_multi_outputs = forward_causal_lm(
        adapter.model,
        input_ids=prepare_input_ids(adapter.device, chunk_token_ids),
        past_key_values=copy.deepcopy(prefix_outputs.past_key_values),
    )

    position_diffs: list[float] = []
    argmax_matches = 0
    for index in range(chunk_token_count):
        full_logits = _to_float_cpu(full_multi_outputs.logits[0, len(prefix_token_ids) + index])
        cached_logits = _to_float_cpu(cached_multi_outputs.logits[0, index])
        position_diffs.append(_max_abs_diff(full_logits, cached_logits))
        argmax_matches += int(_argmax_matches(full_logits, cached_logits))

    return CacheAlignmentProbeResult(
        role=role,
        model_name=adapter.model_name,
        resolved_probe_text=resolved_probe_text,
        total_probe_tokens=len(token_ids),
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
        prefix_prechunk_max_abs_diff=_max_abs_diff(prefix_reference, prefix_prechunk_reference),
        prefix_prechunk_argmax_match=_argmax_matches(prefix_reference, prefix_prechunk_reference),
        single_append_max_abs_diff=_max_abs_diff(single_append_reference, single_append_actual),
        single_append_argmax_match=_argmax_matches(single_append_reference, single_append_actual),
        multi_append_max_abs_diff=max(position_diffs),
        multi_append_mean_abs_diff=float(sum(position_diffs) / len(position_diffs)),
        multi_append_argmax_match_count=argmax_matches,
        multi_append_argmax_match_ratio=float(argmax_matches / chunk_token_count),
        multi_append_position_max_abs_diff=position_diffs,
    )


def probe_hf_model_decode_runtime(
    adapter: HFModelAdapter,
    *,
    model_config: HFModelConfig,
    base_text: str,
    role: str,
    prefix_token_count: int,
    chunk_token_count: int,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeModelProbeResult:
    minimum_token_count = prefix_token_count + chunk_token_count
    resolved_probe_text, token_ids = ensure_probe_token_budget(
        adapter,
        base_text=base_text,
        minimum_token_count=minimum_token_count,
    )
    prefix_token_ids, chunk_token_ids = split_probe_token_ids(
        token_ids,
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
    )
    single_token_id = int(chunk_token_ids[0])
    multi_token_ids = [int(token_id) for token_id in chunk_token_ids]
    base_session = adapter.start_session(prefix_token_ids)
    reference_logits = _to_float_cpu(base_session.fork().append_token(single_token_id))

    kernels = [
        _probe_session_fork_kernel(
            base_session,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
        ),
        _probe_session_append_token_from_fork_kernel(
            base_session,
            token_id=single_token_id,
            reference_logits=reference_logits,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
        ),
    ]
    if len(multi_token_ids) > 1:
        multi_reference_logits = _to_float_cpu(
            _stack_output_rows(base_session.fork().append_tokens(multi_token_ids))
        )
        kernels.extend(
            [
                _probe_session_append_token_sequence_from_fork_kernel(
                    base_session,
                    token_ids=multi_token_ids,
                    reference_logits=multi_reference_logits,
                    warmup_iterations=warmup_iterations,
                    measure_iterations=measure_iterations,
                ),
                _probe_session_append_tokens_from_fork_kernel(
                    base_session,
                    token_ids=multi_token_ids,
                    reference_logits=multi_reference_logits,
                    warmup_iterations=warmup_iterations,
                    measure_iterations=measure_iterations,
                ),
            ]
        )
        kernels.extend(
            _probe_static_multi_token_runtime_kernels(
                base_session,
                token_ids=multi_token_ids,
                reference_logits=multi_reference_logits,
                warmup_iterations=warmup_iterations,
                measure_iterations=measure_iterations,
            )
        )
    kernels.extend(
        _probe_static_single_token_runtime_kernels(
            base_session,
            token_id=single_token_id,
            reference_logits=reference_logits,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
        )
    )

    return RuntimeModelProbeResult(
        role=role,
        model_name=adapter.model_name,
        resolved_probe_text=resolved_probe_text,
        total_probe_tokens=len(token_ids),
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
        cache_implementation=adapter.cache_implementation,
        compile_enabled=model_config.compile_enabled,
        compile_backend=model_config.compile_backend,
        compile_mode=model_config.compile_mode,
        kernels=kernels,
    )


def probe_hf_target_verify_forward_breakdown(
    adapter: HFModelAdapter,
    *,
    base_text: str,
    prefix_token_count: int,
    chunk_token_count: int,
    warmup_iterations: int,
    measure_iterations: int,
) -> TargetVerifyForwardBreakdownProbeResult:
    minimum_token_count = prefix_token_count + chunk_token_count
    resolved_probe_text, token_ids = ensure_probe_token_budget(
        adapter,
        base_text=base_text,
        minimum_token_count=minimum_token_count,
    )
    prefix_token_ids, chunk_token_ids = split_probe_token_ids(
        token_ids,
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
    )
    verification_token_ids = [int(token_id) for token_id in chunk_token_ids]
    base_session = adapter.start_session(prefix_token_ids)
    wrapper_profile_total_wall_time_sec, wrapper_profile_stats = _profile_target_verify_call(
        base_session,
        token_ids=verification_token_ids,
    )
    module_targets = resolve_forward_breakdown_targets(adapter.model)
    if not module_targets:
        raise ValueError(
            f"Model {type(adapter.model).__name__} does not expose a supported causal LM "
            "module topology for forward-breakdown probing."
        )

    module_stats = _measure_forward_module_probe_stats(
        base_session,
        token_ids=verification_token_ids,
        module_targets=module_targets,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        synchronize_cuda_per_module=True,
    )
    module_group_stats = aggregate_forward_module_probe_stats(module_stats)
    return TargetVerifyForwardBreakdownProbeResult(
        role="target",
        model_name=adapter.model_name,
        resolved_probe_text=resolved_probe_text,
        total_probe_tokens=len(token_ids),
        prefix_token_count=prefix_token_count,
        chunk_token_count=chunk_token_count,
        cache_implementation=adapter.cache_implementation,
        wrapper_profile_total_wall_time_sec=wrapper_profile_total_wall_time_sec,
        wrapper_profile_stats=wrapper_profile_stats,
        module_measure_iterations=measure_iterations,
        synchronize_cuda_per_module=True,
        module_group_stats=module_group_stats,
        module_stats=module_stats,
    )


def probe_hf_session_forward_breakdown(
    adapter: HFModelAdapter,
    *,
    base_text: str,
    role: str,
    prefix_token_count: int,
    token_count: int,
    operation_name: str,
    warmup_iterations: int,
    measure_iterations: int,
) -> SessionForwardBreakdownProbeResult:
    if token_count <= 0:
        raise ValueError("token_count must be > 0 for session forward breakdown probing.")
    if operation_name not in {"append_token", "append_tokens"}:
        raise ValueError("operation_name must be one of: append_token, append_tokens")

    minimum_token_count = prefix_token_count + token_count
    resolved_probe_text, token_ids = ensure_probe_token_budget(
        adapter,
        base_text=base_text,
        minimum_token_count=minimum_token_count,
    )
    prefix_token_ids, chunk_token_ids = split_probe_token_ids(
        token_ids,
        prefix_token_count=prefix_token_count,
        chunk_token_count=token_count,
    )
    operation_token_ids = [int(token_id) for token_id in chunk_token_ids[:token_count]]
    base_session = adapter.start_session(prefix_token_ids)
    module_targets = resolve_forward_breakdown_targets(adapter.model)
    if not module_targets:
        raise ValueError(
            f"Model {type(adapter.model).__name__} does not expose a supported causal LM "
            "module topology for forward-breakdown probing."
        )

    wrapper_profile_total_wall_time_sec, wrapper_profile_stats = _profile_session_forward_call(
        base_session,
        operation_name=operation_name,
        token_ids=operation_token_ids,
    )
    module_stats = _measure_forward_module_probe_stats_for_operation(
        base_session,
        operation_name=operation_name,
        token_ids=operation_token_ids,
        module_targets=module_targets,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        synchronize_cuda_per_module=True,
    )
    module_group_stats = aggregate_forward_module_probe_stats(module_stats)
    return SessionForwardBreakdownProbeResult(
        role=role,
        model_name=adapter.model_name,
        operation_name=operation_name,
        token_count=token_count,
        resolved_probe_text=resolved_probe_text,
        total_probe_tokens=len(token_ids),
        prefix_token_count=prefix_token_count,
        cache_implementation=adapter.cache_implementation,
        wrapper_profile_total_wall_time_sec=wrapper_profile_total_wall_time_sec,
        wrapper_profile_stats=wrapper_profile_stats,
        module_measure_iterations=measure_iterations,
        synchronize_cuda_per_module=True,
        module_group_stats=module_group_stats,
        module_stats=module_stats,
    )


def ensure_probe_token_budget(
    adapter: HFModelAdapter,
    *,
    base_text: str,
    minimum_token_count: int,
) -> tuple[str, list[int]]:
    if minimum_token_count <= 0:
        raise ValueError("minimum_token_count must be > 0")

    text = base_text.strip() or "Speculative decoding cache alignment probe."
    token_ids = adapter.encode(text)
    filler = " Cache alignment probe for speculative decoding."
    while len(token_ids) < minimum_token_count:
        text = f"{text}{filler}"
        token_ids = adapter.encode(text)
    return text, token_ids


def split_probe_token_ids(
    token_ids: list[int],
    *,
    prefix_token_count: int,
    chunk_token_count: int,
) -> tuple[list[int], list[int]]:
    if prefix_token_count <= 0:
        raise ValueError("prefix_token_count must be > 0")
    if chunk_token_count <= 0:
        raise ValueError("chunk_token_count must be > 0")
    minimum_token_count = prefix_token_count + chunk_token_count
    if len(token_ids) < minimum_token_count:
        raise ValueError(
            f"Need at least {minimum_token_count} tokens for the cache probe, got {len(token_ids)}."
        )
    return (
        list(token_ids[:prefix_token_count]),
        list(token_ids[prefix_token_count : prefix_token_count + chunk_token_count]),
    )


def _select_role_configs(
    config: TransformersRunConfig,
    model_role: ModelRole,
) -> list[tuple[str, HFModelConfig]]:
    if model_role == "draft":
        return [("draft", config.draft_model)]
    if model_role == "target":
        return [("target", config.target_model)]
    if model_role == "both":
        return [("draft", config.draft_model), ("target", config.target_model)]
    raise ValueError(f"Unsupported model_role: {model_role}")


def _probe_session_fork_kernel(
    session,
    *,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    timings_sec = _measure_timings(
        lambda: session.fork(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    summary = summarize_timings(timings_sec)
    return RuntimeKernelProbeResult(
        kernel_name="session_fork",
        description="Deep-copy the prepared prefix session once per call.",
        token_count_per_call=0,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        mean_wall_time_sec=summary["mean_wall_time_sec"],
        median_wall_time_sec=summary["median_wall_time_sec"],
        std_wall_time_sec=summary["std_wall_time_sec"],
        min_wall_time_sec=summary["min_wall_time_sec"],
        max_wall_time_sec=summary["max_wall_time_sec"],
        tokens_per_sec=None,
        max_abs_diff_vs_reference=None,
        mean_abs_diff_vs_reference=None,
        comparison_sample_count_vs_reference=None,
        comparison_position_count_vs_reference=None,
        argmax_match_count_vs_reference=None,
        argmax_match_ratio_vs_reference=None,
    )


def _probe_session_append_token_sequence_from_fork_kernel(
    session,
    *,
    token_ids: Sequence[int],
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    normalized_token_ids = [int(token_id) for token_id in token_ids]

    def timed_run_once() -> torch.Tensor:
        forked = session.fork()
        rows = [forked.append_token(token_id) for token_id in normalized_token_ids]
        return _stack_output_rows(rows)

    def validation_run_once() -> torch.Tensor:
        forked = session.fork()
        rows = [_to_float_cpu(forked.append_token(token_id)) for token_id in normalized_token_ids]
        return torch.stack(rows, dim=0)

    timings_sec = _measure_timings(
        timed_run_once,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    outputs = _collect_logits(validation_run_once, iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="session_append_token_sequence_from_fork",
        description=(
            "Fork the fixed-prefix session, then run one append_token(...) call per token"
            " in sequence on the same fork."
        ),
        token_count_per_call=len(normalized_token_ids),
        timings_sec=timings_sec,
        outputs=outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_session_append_token_from_fork_kernel(
    session,
    *,
    token_id: int,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    def run_once() -> torch.Tensor:
        forked = session.fork()
        return forked.append_token(token_id)

    timings_sec = _measure_timings(
        run_once,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    outputs = _collect_logits(run_once, iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="session_append_token_from_fork",
        description=(
            "Fork the fixed-prefix session, then run one realistic append_token(...) call."
        ),
        token_count_per_call=1,
        timings_sec=timings_sec,
        outputs=outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_session_append_tokens_from_fork_kernel(
    session,
    *,
    token_ids: Sequence[int],
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    normalized_token_ids = [int(token_id) for token_id in token_ids]

    def run_once() -> torch.Tensor:
        forked = session.fork()
        return _stack_output_rows(forked.append_tokens(normalized_token_ids))

    timings_sec = _measure_timings(
        run_once,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    outputs = _collect_logits(run_once, iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="session_append_tokens_from_fork",
        description=(
            "Fork the fixed-prefix session, then run one realistic append_tokens(...)"
            " call for the whole chunk."
        ),
        token_count_per_call=len(normalized_token_ids),
        timings_sec=timings_sec,
        outputs=outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_static_single_token_runtime_kernels(
    session,
    *,
    token_id: int,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> list[RuntimeKernelProbeResult]:
    if session._cache_implementation != "static":
        return []

    input_ids = prepare_input_ids(session._device, [token_id])
    kernels = [
        _probe_direct_cached_single_token_kernel(
            session,
            kernel_name="forward_causal_lm_cached_single_token_eager",
            description=(
                "Direct single-token cached forward through forward_causal_lm(...),"
                " eager model path, fixed cache slot."
            ),
            input_ids=input_ids,
            reference_logits=reference_logits,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
            forward_call=None,
        ),
        _probe_direct_cached_single_token_kernel(
            session,
            kernel_name="forward_causal_lm_cached_single_token_compiled",
            description=(
                "Direct single-token cached forward through forward_causal_lm(...),"
                " using the configured compiled forward wrapper, fixed cache slot."
            ),
            input_ids=input_ids,
            reference_logits=reference_logits,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
            forward_call=session._compiled_forward,
        ),
    ]
    if session._compiled_forward is not None:
        kernels.append(
            _probe_compiled_forward_cached_single_token_kernel(
                session,
                input_ids=input_ids,
                reference_logits=reference_logits,
                warmup_iterations=warmup_iterations,
                measure_iterations=measure_iterations,
            )
        )
        probe_handles = resolve_cudagraphs_decode_probe_handles(session._compiled_forward)
        if probe_handles is not None:
            kernels.extend(
                [
                    _probe_cudagraphs_generic_forward_cached_single_token_kernel(
                        session,
                        input_ids=input_ids,
                        reference_logits=reference_logits,
                        warmup_iterations=warmup_iterations,
                        measure_iterations=measure_iterations,
                        generic_forward=probe_handles["generic_forward"],
                    ),
                    _probe_cudagraphs_thin_forward_cached_single_token_kernel(
                        session,
                        input_ids=input_ids,
                        reference_logits=reference_logits,
                        warmup_iterations=warmup_iterations,
                        measure_iterations=measure_iterations,
                        thin_forward=probe_handles["thin_forward"],
                    ),
                ]
            )
    return kernels


def _probe_static_multi_token_runtime_kernels(
    session,
    *,
    token_ids: Sequence[int],
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> list[RuntimeKernelProbeResult]:
    if session._cache_implementation != "static":
        return []

    normalized_token_ids = [int(token_id) for token_id in token_ids]
    input_ids = prepare_input_ids(session._device, normalized_token_ids)
    kernels = [
        _probe_direct_cached_multi_token_kernel(
            session,
            kernel_name="forward_causal_lm_cached_multi_token_eager",
            description=(
                "Direct multi-token cached forward through forward_causal_lm(...),"
                " eager model path, fixed cache slots."
            ),
            input_ids=input_ids,
            token_count=len(normalized_token_ids),
            reference_logits=reference_logits,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
            forward_call=None,
        ),
        _probe_direct_cached_multi_token_kernel(
            session,
            kernel_name="forward_causal_lm_cached_multi_token_compiled",
            description=(
                "Direct multi-token cached forward through forward_causal_lm(...),"
                " using the configured compiled forward wrapper, fixed cache slots."
            ),
            input_ids=input_ids,
            token_count=len(normalized_token_ids),
            reference_logits=reference_logits,
            warmup_iterations=warmup_iterations,
            measure_iterations=measure_iterations,
            forward_call=session._compiled_forward,
        ),
    ]
    if session._compiled_forward is not None:
        kernels.append(
            _probe_compiled_forward_cached_multi_token_kernel(
                session,
                input_ids=input_ids,
                token_count=len(normalized_token_ids),
                reference_logits=reference_logits,
                warmup_iterations=warmup_iterations,
                measure_iterations=measure_iterations,
            )
        )
    return kernels


def _probe_direct_cached_single_token_kernel(
    session,
    *,
    kernel_name: str,
    description: str,
    input_ids: torch.Tensor,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
    forward_call,
) -> RuntimeKernelProbeResult:
    def make_run_once():
        work_session = session.fork()
        cache_position = work_session._build_cache_position(1)

        def run_once() -> torch.Tensor:
            outputs_obj = forward_causal_lm(
                work_session.model,
                input_ids=input_ids,
                past_key_values=work_session._past_key_values,
                keep_last_only=True,
                cache_position=cache_position,
                forward_call=forward_call,
            )
            return _extract_single_logits(outputs_obj)

        return run_once

    timings_sec = _measure_timings(
        make_run_once(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    outputs = _collect_logits(make_run_once(), iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name=kernel_name,
        description=description,
        token_count_per_call=1,
        timings_sec=timings_sec,
        outputs=outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_direct_cached_multi_token_kernel(
    session,
    *,
    kernel_name: str,
    description: str,
    input_ids: torch.Tensor,
    token_count: int,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
    forward_call,
) -> RuntimeKernelProbeResult:
    def make_run_once():
        work_session = session.fork()
        cache_position = work_session._build_cache_position(token_count)

        def run_once() -> torch.Tensor:
            outputs_obj = forward_causal_lm(
                work_session.model,
                input_ids=input_ids,
                past_key_values=work_session._past_key_values,
                keep_last_only=False,
                cache_position=cache_position,
                forward_call=forward_call,
            )
            return _extract_multi_logits(outputs_obj)

        return run_once

    timings_sec = _measure_timings(
        make_run_once(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    outputs = _collect_logits(make_run_once(), iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name=kernel_name,
        description=description,
        token_count_per_call=token_count,
        timings_sec=timings_sec,
        outputs=outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_compiled_forward_cached_single_token_kernel(
    session,
    *,
    input_ids: torch.Tensor,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    def make_run_once():
        work_session = session.fork()
        cache_position = work_session._build_cache_position(1)

        def run_once() -> torch.Tensor:
            with torch.inference_mode():
                outputs_obj = work_session._compiled_forward(
                    input_ids=input_ids,
                    use_cache=True,
                    past_key_values=work_session._past_key_values,
                    cache_position=cache_position,
                    logits_to_keep=1,
                )
            return _extract_single_logits(outputs_obj)

        return run_once

    timings_sec = _measure_timings(
        make_run_once(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    validation_outputs = _collect_logits(make_run_once(), iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="compiled_forward_cached_single_token_direct",
        description=(
            "Call the compiled forward wrapper directly with fixed cached kwargs,"
            " bypassing forward_causal_lm(...)."
        ),
        token_count_per_call=1,
        timings_sec=timings_sec,
        outputs=validation_outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_cudagraphs_generic_forward_cached_single_token_kernel(
    session,
    *,
    input_ids: torch.Tensor,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
    generic_forward,
) -> RuntimeKernelProbeResult:
    def make_run_once():
        work_session = session.fork()
        cache_position = work_session._build_cache_position(1)

        def run_once() -> torch.Tensor:
            with torch.inference_mode():
                outputs_obj = generic_forward(
                    input_ids=input_ids,
                    use_cache=True,
                    past_key_values=work_session._past_key_values,
                    cache_position=cache_position,
                    logits_to_keep=1,
                )
            return _extract_single_logits(outputs_obj)

        return run_once

    timings_sec = _measure_timings(
        make_run_once(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    validation_outputs = _collect_logits(make_run_once(), iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="cudagraphs_generic_forward_cached_single_token_direct",
        description=(
            "Call the wrapped cudagraphs generic forward directly with fixed cached kwargs,"
            " bypassing the thin-path dispatch wrapper."
        ),
        token_count_per_call=1,
        timings_sec=timings_sec,
        outputs=validation_outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_cudagraphs_thin_forward_cached_single_token_kernel(
    session,
    *,
    input_ids: torch.Tensor,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
    thin_forward,
) -> RuntimeKernelProbeResult:
    def make_run_once():
        work_session = session.fork()
        cache_position = work_session._build_cache_position(1)

        def run_once() -> torch.Tensor:
            with torch.inference_mode():
                outputs_obj = thin_forward(
                    input_ids,
                    work_session._past_key_values,
                    cache_position,
                )
            return _extract_single_logits(outputs_obj)

        return run_once

    timings_sec = _measure_timings(
        make_run_once(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    validation_outputs = _collect_logits(make_run_once(), iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="cudagraphs_thin_forward_cached_single_token_direct",
        description=(
            "Call the narrow cudagraphs thin forward directly with fixed cached inputs,"
            " bypassing wrapper dispatch and output boxing."
        ),
        token_count_per_call=1,
        timings_sec=timings_sec,
        outputs=validation_outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _probe_compiled_forward_cached_multi_token_kernel(
    session,
    *,
    input_ids: torch.Tensor,
    token_count: int,
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    def make_run_once():
        work_session = session.fork()
        cache_position = work_session._build_cache_position(token_count)

        def run_once() -> torch.Tensor:
            with torch.inference_mode():
                outputs_obj = work_session._compiled_forward(
                    input_ids=input_ids,
                    use_cache=True,
                    past_key_values=work_session._past_key_values,
                    cache_position=cache_position,
                    logits_to_keep=token_count,
                )
            return _extract_multi_logits(outputs_obj)

        return run_once

    timings_sec = _measure_timings(
        make_run_once(),
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )
    validation_outputs = _collect_logits(make_run_once(), iterations=min(4, measure_iterations))
    return _build_runtime_kernel_result(
        kernel_name="compiled_forward_cached_multi_token_direct",
        description=(
            "Call the compiled forward wrapper directly with fixed cached kwargs"
            " for a whole multi-token chunk, bypassing forward_causal_lm(...)."
        ),
        token_count_per_call=token_count,
        timings_sec=timings_sec,
        outputs=validation_outputs,
        reference_logits=reference_logits,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
    )


def _build_runtime_kernel_result(
    *,
    kernel_name: str,
    description: str,
    token_count_per_call: int,
    timings_sec: list[float],
    outputs: list[torch.Tensor],
    reference_logits: torch.Tensor,
    warmup_iterations: int,
    measure_iterations: int,
) -> RuntimeKernelProbeResult:
    summary = summarize_timings(timings_sec)
    (
        max_abs_diff,
        mean_abs_diff,
        argmax_match_count,
        argmax_match_ratio,
        comparison_position_count,
    ) = (
        summarize_logits_against_reference(
            outputs,
            reference_logits=reference_logits,
        )
    )
    return RuntimeKernelProbeResult(
        kernel_name=kernel_name,
        description=description,
        token_count_per_call=token_count_per_call,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        mean_wall_time_sec=summary["mean_wall_time_sec"],
        median_wall_time_sec=summary["median_wall_time_sec"],
        std_wall_time_sec=summary["std_wall_time_sec"],
        min_wall_time_sec=summary["min_wall_time_sec"],
        max_wall_time_sec=summary["max_wall_time_sec"],
        tokens_per_sec=(
            token_count_per_call / summary["mean_wall_time_sec"]
            if token_count_per_call > 0 and summary["mean_wall_time_sec"] > 0
            else None
        ),
        max_abs_diff_vs_reference=max_abs_diff,
        mean_abs_diff_vs_reference=mean_abs_diff,
        comparison_sample_count_vs_reference=len(outputs),
        comparison_position_count_vs_reference=comparison_position_count,
        argmax_match_count_vs_reference=argmax_match_count,
        argmax_match_ratio_vs_reference=argmax_match_ratio,
    )

def _profile_target_verify_call(
    session,
    *,
    token_ids: Sequence[int],
) -> tuple[float, list[dict[str, Any]]]:
    return _profile_session_forward_call(
        session,
        operation_name="append_tokens",
        token_ids=token_ids,
    )


def _profile_session_forward_call(
    session,
    *,
    operation_name: str,
    token_ids: Sequence[int],
) -> tuple[float, list[dict[str, Any]]]:
    normalized_token_ids = [int(token_id) for token_id in token_ids]
    work_session = session.fork()
    with profiling_session(synchronize_cuda_by_default=False) as profiler:
        _synchronize_cuda()
        started = time.perf_counter()
        if operation_name == "append_token":
            output_rows = work_session.append_token(normalized_token_ids[0])
            selected_prefixes = (
                "hf.session.append_token",
                "hf.forward_causal_lm",
                "hf.prepare_input_ids",
            )
        elif operation_name == "append_tokens":
            output_rows = work_session.append_tokens(normalized_token_ids)
            selected_prefixes = (
                "hf.session.append_tokens",
                "hf.forward_causal_lm",
                "hf.prepare_input_ids",
            )
        else:
            raise ValueError("operation_name must be one of: append_token, append_tokens")
        _synchronize_cuda()
        elapsed_sec = time.perf_counter() - started
    del output_rows
    payload = profiler.build_payload(total_wall_time_sec=elapsed_sec)
    selected_stats = [
        stat
        for stat in payload["stats"]
        if stat["name"].startswith(selected_prefixes)
    ]
    return elapsed_sec, selected_stats


def _measure_forward_module_probe_stats(
    session,
    *,
    token_ids: Sequence[int],
    module_targets: Sequence[tuple[str, Any]],
    warmup_iterations: int,
    measure_iterations: int,
    synchronize_cuda_per_module: bool,
) -> list[ForwardModuleProbeStat]:
    return _measure_forward_module_probe_stats_for_operation(
        session,
        operation_name="append_tokens",
        token_ids=token_ids,
        module_targets=module_targets,
        warmup_iterations=warmup_iterations,
        measure_iterations=measure_iterations,
        synchronize_cuda_per_module=synchronize_cuda_per_module,
    )


def _measure_forward_module_probe_stats_for_operation(
    session,
    *,
    operation_name: str,
    token_ids: Sequence[int],
    module_targets: Sequence[tuple[str, Any]],
    warmup_iterations: int,
    measure_iterations: int,
    synchronize_cuda_per_module: bool,
) -> list[ForwardModuleProbeStat]:
    normalized_token_ids = [int(token_id) for token_id in token_ids]

    def run_once() -> None:
        work_session = session.fork()
        with ForwardModuleTimingRecorder(
            module_targets,
            synchronize_cuda_per_module=synchronize_cuda_per_module,
        ) as recorder:
            if operation_name == "append_token":
                output_rows = work_session.append_token(normalized_token_ids[0])
            elif operation_name == "append_tokens":
                output_rows = work_session.append_tokens(normalized_token_ids)
            else:
                raise ValueError("operation_name must be one of: append_token, append_tokens")
        del output_rows
        return recorder.build_stats()

    for _ in range(warmup_iterations):
        _synchronize_cuda()
        run_once()
        _synchronize_cuda()

    aggregated: dict[str, ForwardModuleProbeStat] = {}
    for _ in range(measure_iterations):
        _synchronize_cuda()
        iteration_stats = run_once()
        _synchronize_cuda()
        for stat in iteration_stats:
            existing = aggregated.get(stat.name)
            if existing is None:
                aggregated[stat.name] = stat
                continue
            aggregated[stat.name] = ForwardModuleProbeStat(
                name=stat.name,
                call_count=existing.call_count + stat.call_count,
                total_wall_time_sec=existing.total_wall_time_sec + stat.total_wall_time_sec,
                avg_wall_time_sec=0.0,
                min_wall_time_sec=min(existing.min_wall_time_sec, stat.min_wall_time_sec),
                max_wall_time_sec=max(existing.max_wall_time_sec, stat.max_wall_time_sec),
                share_of_total_measured_sec=0.0,
            )

    total_measured_sec = sum(stat.total_wall_time_sec for stat in aggregated.values())
    merged = [
        ForwardModuleProbeStat(
            name=stat.name,
            call_count=stat.call_count,
            total_wall_time_sec=stat.total_wall_time_sec,
            avg_wall_time_sec=stat.total_wall_time_sec / stat.call_count,
            min_wall_time_sec=stat.min_wall_time_sec,
            max_wall_time_sec=stat.max_wall_time_sec,
            share_of_total_measured_sec=(
                stat.total_wall_time_sec / total_measured_sec if total_measured_sec > 0 else 0.0
            ),
        )
        for stat in aggregated.values()
    ]
    return sorted(merged, key=lambda item: item.total_wall_time_sec, reverse=True)
def _measure_timings(
    run_once,
    *,
    warmup_iterations: int,
    measure_iterations: int,
) -> list[float]:
    for _ in range(warmup_iterations):
        _synchronize_cuda()
        run_once()
        _synchronize_cuda()

    timings_sec: list[float] = []
    for _ in range(measure_iterations):
        _synchronize_cuda()
        started = time.perf_counter()
        output = run_once()
        _synchronize_cuda()
        timings_sec.append(time.perf_counter() - started)
        del output
    return timings_sec


def _collect_logits(run_once, *, iterations: int) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for _ in range(iterations):
        _synchronize_cuda()
        output = run_once()
        _synchronize_cuda()
        outputs.append(_to_float_cpu(output))
        del output
    return outputs


def summarize_timings(timings_sec: list[float]) -> dict[str, float]:
    if not timings_sec:
        raise ValueError("Expected at least one timing sample.")
    return {
        "mean_wall_time_sec": float(statistics.mean(timings_sec)),
        "median_wall_time_sec": float(statistics.median(timings_sec)),
        "std_wall_time_sec": float(statistics.stdev(timings_sec))
        if len(timings_sec) > 1
        else 0.0,
        "min_wall_time_sec": float(min(timings_sec)),
        "max_wall_time_sec": float(max(timings_sec)),
    }


def summarize_logits_against_reference(
    outputs: list[torch.Tensor],
    *,
    reference_logits: torch.Tensor,
) -> tuple[float, float, int, float, int]:
    if not outputs:
        raise ValueError("Expected at least one output tensor to compare.")
    normalized_reference = _normalize_logits_rows(reference_logits)
    diffs = []
    argmax_match_count = 0
    for output in outputs:
        normalized_output = _normalize_logits_rows(output)
        if normalized_output.shape != normalized_reference.shape:
            raise ValueError(
                "Output logits shape does not match the reference logits shape: "
                f"{tuple(normalized_output.shape)} != {tuple(normalized_reference.shape)}"
            )
        diffs.append(_max_abs_diff(normalized_output, normalized_reference))
        argmax_match_count += _count_rowwise_argmax_matches(
            normalized_output,
            normalized_reference,
        )
    comparison_position_count = len(outputs) * int(normalized_reference.shape[0])
    return (
        float(max(diffs)),
        float(statistics.mean(diffs)),
        int(argmax_match_count),
        float(argmax_match_count / comparison_position_count),
        comparison_position_count,
    )


def _extract_single_logits(outputs: object) -> torch.Tensor:
    if isinstance(outputs, tuple):
        return outputs[0][0, -1].detach()
    return outputs.logits[0, -1].detach()


def _extract_multi_logits(outputs: object) -> torch.Tensor:
    if isinstance(outputs, tuple):
        return outputs[0][0].detach()
    return outputs.logits[0].detach()


def _release_model(adapter: HFModelAdapter) -> None:
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_float_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(dtype=torch.float32, device="cpu")


def _max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left - right).abs().max().item())


def _argmax_matches(left: torch.Tensor, right: torch.Tensor) -> bool:
    return int(left.argmax().item()) == int(right.argmax().item())


def _count_rowwise_argmax_matches(left: torch.Tensor, right: torch.Tensor) -> int:
    return int((left.argmax(dim=-1) == right.argmax(dim=-1)).sum().item())


def _normalize_logits_rows(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 1:
        return logits.unsqueeze(0)
    if logits.ndim == 2:
        return logits
    raise ValueError(f"Expected 1D or 2D logits tensor, got ndim={logits.ndim}.")


def _stack_output_rows(rows: Sequence[torch.Tensor]) -> torch.Tensor:
    if not rows:
        raise ValueError("Expected at least one logits row to stack.")
    return torch.stack([row.detach() for row in rows], dim=0)


def _synchronize_cuda() -> None:
    if not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_index)


def _write_probe_payload(
    payload: dict,
    *,
    output_dir: str | Path,
    filename_prefix: str,
) -> Path:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_root / f"{filename_prefix}_{timestamp}.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
