from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from .adapters.base import ModelAdapter
from .config import DecodeConfig, SamplingConfig
from .metrics import MetricsTracker
from .profiling import profiled
from .sampling import Sampler
from .schemas import GenerationResult

TargetOnlyReferenceKernel = Literal["incremental_cached", "exact_full_forward"]


def generate_autoregressive(
    model: ModelAdapter,
    prompt_token_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config: SamplingConfig,
    seed: int | None = None,
) -> list[int]:
    return generate_autoregressive_result(
        model,
        prompt_token_ids,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    ).generated_token_ids


def generate_autoregressive_result(
    model: ModelAdapter,
    prompt_token_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config: SamplingConfig,
    seed: int | None = None,
) -> GenerationResult:
    if resolve_target_only_reference_kernel(decode_config) == "exact_full_forward":
        return generate_autoregressive_exact_result(
            model,
            prompt_token_ids,
            decode_config=decode_config,
            sampling_config=sampling_config,
            seed=seed,
        )

    return generate_autoregressive_incremental_result(
        model,
        prompt_token_ids,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    )


def resolve_target_only_reference_kernel(
    decode_config: DecodeConfig,
) -> TargetOnlyReferenceKernel:
    explicit = getattr(decode_config, "target_only_reference_kernel", "auto")
    if explicit != "auto":
        return explicit
    if decode_config.target_verify_mode == "cached_batched":
        return "exact_full_forward"
    return "incremental_cached"


@profiled("autoregressive.incremental_generate")
def generate_autoregressive_incremental_result(
    model: ModelAdapter,
    prompt_token_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config: SamplingConfig,
    seed: int | None = None,
) -> GenerationResult:
    sampler = Sampler(sampling_config, seed=seed)
    prompt = list(prompt_token_ids)
    full_ids = list(prompt)
    generated_ids: list[int] = []
    metrics = MetricsTracker()
    stopped_by_eos = False
    session = model.start_session(full_ids)
    metrics.record_target_call()

    while len(generated_ids) < decode_config.max_new_tokens:
        distribution = sampler.distribution_from_logits(session.current_logits)
        next_token_id = sampler.sample_token(distribution)
        full_ids.append(next_token_id)
        generated_ids.append(next_token_id)
        metrics.record_extra_target_token()

        if decode_config.stop_on_eos and model.eos_token_id is not None:
            if next_token_id == model.eos_token_id:
                stopped_by_eos = True
                break
        if len(generated_ids) >= decode_config.max_new_tokens:
            break

        session.append_token(next_token_id)
        metrics.record_target_call()

    return GenerationResult(
        prompt_token_ids=prompt,
        generated_token_ids=generated_ids,
        full_token_ids=full_ids,
        text=model.decode(full_ids),
        round_traces=[],
        metrics=metrics.snapshot(stopped_by_eos=stopped_by_eos),
    )


def generate_autoregressive_exact(
    model: ModelAdapter,
    prompt_token_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config: SamplingConfig,
    seed: int | None = None,
) -> list[int]:
    return generate_autoregressive_exact_result(
        model,
        prompt_token_ids,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=seed,
    ).generated_token_ids


@profiled("autoregressive.exact_generate")
def generate_autoregressive_exact_result(
    model: ModelAdapter,
    prompt_token_ids: Sequence[int],
    *,
    decode_config: DecodeConfig,
    sampling_config: SamplingConfig,
    seed: int | None = None,
) -> GenerationResult:
    sampler = Sampler(sampling_config, seed=seed)
    prompt = list(prompt_token_ids)
    full_ids = list(prompt)
    generated_ids: list[int] = []
    metrics = MetricsTracker()
    stopped_by_eos = False

    while len(generated_ids) < decode_config.max_new_tokens:
        logits = model.full_forward_next_token_logits(full_ids)
        metrics.record_target_call()
        distribution = sampler.distribution_from_logits(logits)
        next_token_id = sampler.sample_token(distribution)
        full_ids.append(next_token_id)
        generated_ids.append(next_token_id)
        metrics.record_extra_target_token()

        if decode_config.stop_on_eos and model.eos_token_id is not None:
            if next_token_id == model.eos_token_id:
                stopped_by_eos = True
                break

    return GenerationResult(
        prompt_token_ids=prompt,
        generated_token_ids=generated_ids,
        full_token_ids=full_ids,
        text=model.decode(full_ids),
        round_traces=[],
        metrics=metrics.snapshot(stopped_by_eos=stopped_by_eos),
    )
