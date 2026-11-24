from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

SamplingStrategy = Literal["greedy", "multinomial"]
RuntimeKind = Literal["transformers", "vllm"]
TargetVerifyMode = Literal["incremental", "cached_batched"]
HFCacheImplementation = Literal["dynamic", "static"]
HFQuantizationMode = Literal["bitsandbytes_8bit", "bitsandbytes_4bit"]
ProposalCostModelMode = Literal["step", "round"]
ProposalRoundSelectionMode = Literal[
    "best_total_score",
    "greedy_marginal",
    "learned_binary",
    "learned_total_length",
]


@dataclass(frozen=True)
class SamplingConfig:
    strategy: SamplingStrategy = "greedy"
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.strategy not in {"greedy", "multinomial"}:
            raise ValueError(f"Unsupported sampling strategy: {self.strategy}")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")


@dataclass(frozen=True)
class DecodeConfig:
    gamma: int = 4
    adaptive_gamma_min: int | None = None
    adaptive_gamma_max: int | None = None
    proposal_logit_gap_threshold: float | None = None
    proposal_logit_gap_start_step: int = 1
    proposal_cost_model_controller: bool = False
    proposal_cost_model_mode: ProposalCostModelMode = "step"
    proposal_cost_model_draft_append_ms: float | None = None
    proposal_cost_model_future_token_value_ms: float | None = None
    proposal_cost_model_target_verify_ms: float | None = None
    proposal_cost_model_target_verify_ms_by_proposal_length: list[float] | None = None
    proposal_cost_model_acceptance_calibration_path: str | None = None
    proposal_cost_model_round_selection_mode: ProposalRoundSelectionMode = (
        "best_total_score"
    )
    proposal_cost_model_learned_controller_path: str | None = None
    proposal_cost_model_after_full_accept_logit_gap_threshold: float | None = None
    proposal_cost_model_gap_logit_midpoint: float = 1.0
    proposal_cost_model_gap_logit_scale: float = 2.0
    proposal_cost_model_observed_quality_weight: float = 0.0
    proposal_cost_model_margin_ms: float = 0.0
    proposal_cost_model_round_start_target_only_gate: bool = False
    proposal_cost_model_target_only_step_ms: float | None = None
    round_single_step_after_correction: bool = False
    round_single_step_logit_gap_threshold: float | None = None
    round_single_step_after_zero_accept_rounds: int | None = None
    round_single_step_after_low_accept_rounds: int | None = None
    round_single_step_low_accept_max_accepted_tokens: int = 1
    round_single_step_cooldown_rounds: int = 1
    max_new_tokens: int = 32
    stop_on_eos: bool = True
    target_verify_mode: TargetVerifyMode = "incremental"
    # Which target-only kernel is timed as the baseline. "auto" keeps the historical
    # rule (exact_full_forward under cached_batched, else incremental_cached). Set
    # incremental_cached to time target-only on the same session runtime (e.g. CUDA
    # graphs) as the speculative verifier; correctness is still reported against both.
    target_only_reference_kernel: str = "auto"

    def __post_init__(self) -> None:
        if self.gamma <= 0:
            raise ValueError("gamma must be > 0")
        if self.adaptive_gamma_min is not None and self.adaptive_gamma_min <= 0:
            raise ValueError("adaptive_gamma_min must be > 0 when provided")
        if self.adaptive_gamma_max is not None and self.adaptive_gamma_max <= 0:
            raise ValueError("adaptive_gamma_max must be > 0 when provided")
        if (self.adaptive_gamma_min is None) != (self.adaptive_gamma_max is None):
            raise ValueError(
                "adaptive_gamma_min and adaptive_gamma_max must either both be set or both be null"
            )
        if (
            self.adaptive_gamma_min is not None
            and self.adaptive_gamma_max is not None
            and self.adaptive_gamma_min > self.adaptive_gamma_max
        ):
            raise ValueError("adaptive_gamma_min must be <= adaptive_gamma_max")
        if (
            self.adaptive_gamma_min is not None
            and self.adaptive_gamma_max is not None
            and not (self.adaptive_gamma_min <= self.gamma <= self.adaptive_gamma_max)
        ):
            raise ValueError(
                "gamma must lie within [adaptive_gamma_min, adaptive_gamma_max] "
                "when adaptive gamma is enabled"
            )
        if self.proposal_logit_gap_threshold is not None and (
            self.proposal_logit_gap_threshold <= 0.0
        ):
            raise ValueError("proposal_logit_gap_threshold must be > 0 when provided.")
        if self.proposal_logit_gap_start_step <= 0:
            raise ValueError("proposal_logit_gap_start_step must be > 0.")
        if self.proposal_cost_model_mode not in {"step", "round"}:
            raise ValueError("proposal_cost_model_mode must be one of: step, round")
        if self.proposal_cost_model_round_selection_mode not in {
            "best_total_score",
            "greedy_marginal",
            "learned_binary",
            "learned_total_length",
        }:
            raise ValueError(
                "proposal_cost_model_round_selection_mode must be one of: "
                "best_total_score, greedy_marginal, learned_binary, learned_total_length"
            )
        if (
            self.proposal_cost_model_round_start_target_only_gate
            and not self.proposal_cost_model_controller
        ):
            raise ValueError(
                "proposal_cost_model_round_start_target_only_gate requires "
                "proposal_cost_model_controller to be enabled."
            )
        if (
            self.proposal_cost_model_round_start_target_only_gate
            and self.proposal_cost_model_mode != "round"
        ):
            raise ValueError(
                "proposal_cost_model_round_start_target_only_gate requires "
                "proposal_cost_model_mode='round'."
            )
        if (
            self.proposal_cost_model_round_start_target_only_gate
            and self.proposal_cost_model_round_selection_mode != "learned_total_length"
        ):
            raise ValueError(
                "proposal_cost_model_round_start_target_only_gate currently requires "
                "proposal_cost_model_round_selection_mode='learned_total_length'."
            )
        if (
            self.proposal_cost_model_controller
            and self.proposal_logit_gap_threshold is not None
        ):
            raise ValueError(
                "proposal_cost_model_controller cannot be combined with "
                "proposal_logit_gap_threshold."
            )
        if (
            self.proposal_cost_model_controller
            and self.proposal_cost_model_draft_append_ms is None
        ):
            raise ValueError(
                "proposal_cost_model_draft_append_ms must be provided when "
                "proposal_cost_model_controller is enabled."
            )
        if (
            self.proposal_cost_model_controller
            and self.proposal_cost_model_future_token_value_ms is None
        ):
            raise ValueError(
                "proposal_cost_model_future_token_value_ms must be provided when "
                "proposal_cost_model_controller is enabled."
            )
        if (
            self.proposal_cost_model_controller
            and self.proposal_cost_model_mode == "round"
            and self.proposal_cost_model_target_verify_ms is None
            and self.proposal_cost_model_target_verify_ms_by_proposal_length is None
        ):
            raise ValueError(
                "proposal_cost_model_target_verify_ms or "
                "proposal_cost_model_target_verify_ms_by_proposal_length must be "
                "provided when proposal_cost_model_mode='round'."
            )
        if (
            self.proposal_cost_model_controller
            and self.proposal_cost_model_mode == "round"
            and self.proposal_cost_model_acceptance_calibration_path is None
        ):
            raise ValueError(
                "proposal_cost_model_acceptance_calibration_path must be provided "
                "when proposal_cost_model_mode='round'."
            )
        if (
            self.proposal_cost_model_draft_append_ms is not None
            and self.proposal_cost_model_draft_append_ms <= 0.0
        ):
            raise ValueError("proposal_cost_model_draft_append_ms must be > 0 when provided.")
        if (
            self.proposal_cost_model_future_token_value_ms is not None
            and self.proposal_cost_model_future_token_value_ms <= 0.0
        ):
            raise ValueError(
                "proposal_cost_model_future_token_value_ms must be > 0 when provided."
            )
        if (
            self.proposal_cost_model_target_verify_ms is not None
            and self.proposal_cost_model_target_verify_ms <= 0.0
        ):
            raise ValueError("proposal_cost_model_target_verify_ms must be > 0 when provided.")
        if (
            self.proposal_cost_model_target_only_step_ms is not None
            and self.proposal_cost_model_target_only_step_ms <= 0.0
        ):
            raise ValueError(
                "proposal_cost_model_target_only_step_ms must be > 0 when provided."
            )
        if self.proposal_cost_model_target_verify_ms_by_proposal_length is not None:
            if not self.proposal_cost_model_target_verify_ms_by_proposal_length:
                raise ValueError(
                    "proposal_cost_model_target_verify_ms_by_proposal_length must not "
                    "be empty when provided."
                )
            for value in self.proposal_cost_model_target_verify_ms_by_proposal_length:
                if value < 0.0:
                    raise ValueError(
                        "proposal_cost_model_target_verify_ms_by_proposal_length values "
                        "must be >= 0."
                    )
        if (
            self.proposal_cost_model_acceptance_calibration_path is not None
            and not self.proposal_cost_model_acceptance_calibration_path.strip()
        ):
            raise ValueError(
                "proposal_cost_model_acceptance_calibration_path must not be empty when provided."
            )
        if (
            self.proposal_cost_model_learned_controller_path is not None
            and not self.proposal_cost_model_learned_controller_path.strip()
        ):
            raise ValueError(
                "proposal_cost_model_learned_controller_path must not be empty when provided."
            )
        if (
            self.proposal_cost_model_controller
            and self.proposal_cost_model_mode == "round"
            and self.proposal_cost_model_round_selection_mode
            in {"learned_binary", "learned_total_length"}
            and self.proposal_cost_model_learned_controller_path is None
        ):
            raise ValueError(
                "proposal_cost_model_learned_controller_path must be provided when "
                "proposal_cost_model_round_selection_mode is a learned mode."
            )
        if self.proposal_cost_model_after_full_accept_logit_gap_threshold is not None and (
            self.proposal_cost_model_after_full_accept_logit_gap_threshold <= 0.0
        ):
            raise ValueError(
                "proposal_cost_model_after_full_accept_logit_gap_threshold must be > 0 "
                "when provided."
            )
        if self.proposal_cost_model_gap_logit_scale <= 0.0:
            raise ValueError("proposal_cost_model_gap_logit_scale must be > 0.")
        if self.proposal_cost_model_observed_quality_weight < 0.0:
            raise ValueError("proposal_cost_model_observed_quality_weight must be >= 0.")
        if self.proposal_cost_model_margin_ms < 0.0:
            raise ValueError("proposal_cost_model_margin_ms must be >= 0.")
        if self.round_single_step_logit_gap_threshold is not None and (
            self.round_single_step_logit_gap_threshold <= 0.0
        ):
            raise ValueError(
                "round_single_step_logit_gap_threshold must be > 0 when provided."
            )
        if self.round_single_step_after_zero_accept_rounds is not None and (
            self.round_single_step_after_zero_accept_rounds <= 0
        ):
            raise ValueError(
                "round_single_step_after_zero_accept_rounds must be > 0 when provided."
            )
        if self.round_single_step_after_low_accept_rounds is not None and (
            self.round_single_step_after_low_accept_rounds <= 0
        ):
            raise ValueError(
                "round_single_step_after_low_accept_rounds must be > 0 when provided."
            )
        if self.round_single_step_low_accept_max_accepted_tokens < 0:
            raise ValueError(
                "round_single_step_low_accept_max_accepted_tokens must be >= 0."
            )
        if self.round_single_step_cooldown_rounds <= 0:
            raise ValueError("round_single_step_cooldown_rounds must be > 0.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be > 0")
        if self.target_verify_mode not in {"incremental", "cached_batched"}:
            raise ValueError(
                "target_verify_mode must be one of: incremental, cached_batched"
            )
        if self.target_only_reference_kernel not in {
            "auto",
            "exact_full_forward",
            "incremental_cached",
        }:
            raise ValueError(
                "target_only_reference_kernel must be one of: auto, exact_full_forward, "
                "incremental_cached"
            )


@dataclass(frozen=True)
class HFModelConfig:
    model_name: str
    device_map: str = "auto"
    torch_dtype: str = "auto"
    trust_remote_code: bool = False
    local_files_only: bool = False
    quantization: HFQuantizationMode | None = None
    max_decoder_layers: int | None = None
    cache_implementation: HFCacheImplementation = "dynamic"
    max_cache_len: int | None = None
    compile_enabled: bool = False
    compile_fullgraph: bool = False
    compile_dynamic: bool | None = None
    compile_backend: str = "inductor"
    compile_mode: str | None = "reduce-overhead"
    # Manual torch.cuda.CUDAGraph decode path (no torch.compile). Requires a static
    # cache; graphs are captured lazily per token count up to cuda_graph_max_tokens.
    cuda_graph_decode: bool = False
    cuda_graph_max_tokens: int = 8
    # Longer chunks (prefill) are right-padded to the smallest fitting bucket and
    # replayed through that bucket's graph. Use an empty list to prefill eagerly.
    cuda_graph_prefill_buckets: tuple[int, ...] = (16, 32, 64, 128, 256)

    def __post_init__(self) -> None:
        if self.quantization not in {None, "bitsandbytes_8bit", "bitsandbytes_4bit"}:
            raise ValueError(
                "quantization must be one of: bitsandbytes_8bit, bitsandbytes_4bit, null"
            )
        if self.max_decoder_layers is not None and self.max_decoder_layers <= 0:
            raise ValueError("max_decoder_layers must be > 0 when provided")
        if self.cache_implementation not in {"dynamic", "static"}:
            raise ValueError(
                "cache_implementation must be one of: dynamic, static"
            )
        if self.max_cache_len is not None and self.max_cache_len <= 0:
            raise ValueError("max_cache_len must be > 0 when provided")
        if not self.compile_backend.strip():
            raise ValueError("compile_backend must not be empty")
        if self.compile_enabled and self.cache_implementation != "static":
            raise ValueError(
                "compile_enabled requires cache_implementation='static'."
            )
        if self.compile_enabled and self.quantization is not None:
            raise ValueError(
                "compile_enabled with quantization is currently unsupported on the "
                "maintained HF-native path. Disable compile or quantization."
            )
        if self.compile_mode is not None and not isinstance(self.compile_mode, str):
            raise ValueError("compile_mode must be a string or null.")
        if isinstance(self.compile_mode, str) and not self.compile_mode.strip():
            raise ValueError("compile_mode must not be empty when provided")
        if self.cuda_graph_max_tokens <= 0:
            raise ValueError("cuda_graph_max_tokens must be > 0")
        if any(int(bucket) <= 0 for bucket in self.cuda_graph_prefill_buckets):
            raise ValueError("cuda_graph_prefill_buckets must contain only positive sizes")
        if self.cuda_graph_decode:
            if self.cache_implementation != "static":
                raise ValueError("cuda_graph_decode requires cache_implementation='static'.")
            if self.compile_enabled:
                raise ValueError(
                    "cuda_graph_decode and compile_enabled are mutually exclusive. "
                    "Disable compile_enabled when using the manual CUDA graph path."
                )
            if self.quantization is not None:
                raise ValueError("cuda_graph_decode with quantization is unsupported.")


@dataclass(frozen=True)
class TransformersRunConfig:
    runtime: RuntimeKind
    draft_model: HFModelConfig
    target_model: HFModelConfig
    decode: DecodeConfig
    sampling: SamplingConfig
    prompt: str
    seed: int = 7


def load_transformers_run_config(path: str | Path) -> TransformersRunConfig:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")

    runtime = data.get("runtime", "transformers")
    if runtime != "transformers":
        raise ValueError(
            "This command currently supports only `runtime: transformers`. "
            "Use vLLM later for serving and benchmarking, not as the first backend "
            "for the custom speculative decoder core."
        )

    return TransformersRunConfig(
        runtime=runtime,
        draft_model=_load_hf_model_config(data, key="draft_model"),
        target_model=_load_hf_model_config(data, key="target_model"),
        decode=_load_decode_config(data),
        sampling=_load_sampling_config(data),
        prompt=_load_prompt(data),
        seed=int(data.get("seed", 7)),
    )


def _load_hf_model_config(data: dict, *, key: str) -> HFModelConfig:
    raw = data.get(key)
    if not isinstance(raw, dict):
        raise ValueError(f"Missing or invalid `{key}` section in config.")
    return HFModelConfig(
        model_name=str(raw["model_name"]),
        device_map=str(raw.get("device_map", "auto")),
        torch_dtype=str(raw.get("torch_dtype", "auto")),
        trust_remote_code=bool(raw.get("trust_remote_code", False)),
        local_files_only=bool(raw.get("local_files_only", False)),
        quantization=_load_optional_choice_str(
            raw,
            key="quantization",
            allowed_values={"bitsandbytes_8bit", "bitsandbytes_4bit"},
        ),
        max_decoder_layers=_load_optional_int(raw, key="max_decoder_layers"),
        cache_implementation=str(raw.get("cache_implementation", "dynamic")),
        max_cache_len=(
            None
            if raw.get("max_cache_len") is None
            else int(raw.get("max_cache_len"))
        ),
        compile_enabled=bool(raw.get("compile_enabled", False)),
        compile_fullgraph=bool(raw.get("compile_fullgraph", False)),
        compile_dynamic=_load_optional_bool(raw, key="compile_dynamic"),
        compile_backend=str(raw.get("compile_backend", "inductor")),
        compile_mode=_load_optional_str(
            raw,
            key="compile_mode",
            default="reduce-overhead",
        ),
        cuda_graph_decode=bool(raw.get("cuda_graph_decode", False)),
        cuda_graph_max_tokens=int(raw.get("cuda_graph_max_tokens", 8)),
        cuda_graph_prefill_buckets=tuple(
            int(bucket)
            for bucket in (
                raw.get("cuda_graph_prefill_buckets")
                if raw.get("cuda_graph_prefill_buckets") is not None
                else (16, 32, 64, 128, 256)
            )
        ),
    )


def _load_decode_config(data: dict) -> DecodeConfig:
    raw = data.get("decode", {})
    if not isinstance(raw, dict):
        raise ValueError("`decode` section must be a mapping.")
    return DecodeConfig(
        gamma=int(raw.get("gamma", 4)),
        adaptive_gamma_min=_load_optional_int(raw, key="adaptive_gamma_min"),
        adaptive_gamma_max=_load_optional_int(raw, key="adaptive_gamma_max"),
        proposal_logit_gap_threshold=_load_optional_float(
            raw,
            key="proposal_logit_gap_threshold",
        ),
        proposal_logit_gap_start_step=int(raw.get("proposal_logit_gap_start_step", 1)),
        proposal_cost_model_controller=bool(
            raw.get("proposal_cost_model_controller", False)
        ),
        proposal_cost_model_mode=str(raw.get("proposal_cost_model_mode", "step")),
        proposal_cost_model_draft_append_ms=_load_optional_float(
            raw,
            key="proposal_cost_model_draft_append_ms",
        ),
        proposal_cost_model_future_token_value_ms=_load_optional_float(
            raw,
            key="proposal_cost_model_future_token_value_ms",
        ),
        proposal_cost_model_target_verify_ms=_load_optional_float(
            raw,
            key="proposal_cost_model_target_verify_ms",
        ),
        proposal_cost_model_target_verify_ms_by_proposal_length=_load_optional_float_list(
            raw,
            key="proposal_cost_model_target_verify_ms_by_proposal_length",
        ),
        proposal_cost_model_acceptance_calibration_path=_load_optional_str(
            raw,
            key="proposal_cost_model_acceptance_calibration_path",
            default=None,
        ),
        proposal_cost_model_round_selection_mode=str(
            raw.get("proposal_cost_model_round_selection_mode", "best_total_score")
        ),
        proposal_cost_model_learned_controller_path=_load_optional_str(
            raw,
            key="proposal_cost_model_learned_controller_path",
            default=None,
        ),
        proposal_cost_model_after_full_accept_logit_gap_threshold=_load_optional_float(
            raw,
            key="proposal_cost_model_after_full_accept_logit_gap_threshold",
        ),
        proposal_cost_model_gap_logit_midpoint=float(
            raw.get("proposal_cost_model_gap_logit_midpoint", 1.0)
        ),
        proposal_cost_model_gap_logit_scale=float(
            raw.get("proposal_cost_model_gap_logit_scale", 2.0)
        ),
        proposal_cost_model_observed_quality_weight=float(
            raw.get("proposal_cost_model_observed_quality_weight", 0.0)
        ),
        proposal_cost_model_margin_ms=float(raw.get("proposal_cost_model_margin_ms", 0.0)),
        proposal_cost_model_round_start_target_only_gate=bool(
            raw.get("proposal_cost_model_round_start_target_only_gate", False)
        ),
        proposal_cost_model_target_only_step_ms=_load_optional_float(
            raw,
            key="proposal_cost_model_target_only_step_ms",
        ),
        round_single_step_after_correction=bool(
            raw.get("round_single_step_after_correction", False)
        ),
        round_single_step_logit_gap_threshold=_load_optional_float(
            raw,
            key="round_single_step_logit_gap_threshold",
        ),
        round_single_step_after_zero_accept_rounds=_load_optional_int(
            raw,
            key="round_single_step_after_zero_accept_rounds",
        ),
        round_single_step_after_low_accept_rounds=_load_optional_int(
            raw,
            key="round_single_step_after_low_accept_rounds",
        ),
        round_single_step_low_accept_max_accepted_tokens=int(
            raw.get("round_single_step_low_accept_max_accepted_tokens", 1)
        ),
        round_single_step_cooldown_rounds=int(
            raw.get("round_single_step_cooldown_rounds", 1)
        ),
        max_new_tokens=int(raw.get("max_new_tokens", 32)),
        stop_on_eos=bool(raw.get("stop_on_eos", True)),
        target_verify_mode=str(raw.get("target_verify_mode", "incremental")),
        target_only_reference_kernel=str(raw.get("target_only_reference_kernel", "auto")),
    )


def _load_sampling_config(data: dict) -> SamplingConfig:
    raw = data.get("sampling", {})
    if not isinstance(raw, dict):
        raise ValueError("`sampling` section must be a mapping.")
    return SamplingConfig(
        strategy=str(raw.get("strategy", "greedy")),
        temperature=float(raw.get("temperature", 1.0)),
    )


def _load_prompt(data: dict) -> str:
    prompt = data.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValueError("`prompt` must be a string.")
    if not prompt.strip():
        raise ValueError("`prompt` must not be empty for Hugging Face runs.")
    return prompt


def _load_optional_bool(data: dict, *, key: str) -> bool | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"`{key}` must be a boolean or null.")
    return value


def _load_optional_str(data: dict, *, key: str, default: str | None) -> str | None:
    if key not in data:
        return default
    value = data[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"`{key}` must be a string or null.")
    return value


def _load_optional_choice_str(
    data: dict,
    *,
    key: str,
    allowed_values: set[str],
) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"`{key}` must be a string or null.")
    if value not in allowed_values:
        allowed = ", ".join(sorted(allowed_values))
        raise ValueError(f"`{key}` must be one of: {allowed}.")
    return value


def _load_optional_int(data: dict, *, key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, int):
        raise ValueError(f"`{key}` must be an integer or null.")
    return value


def _load_optional_float(data: dict, *, key: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise ValueError(f"`{key}` must be a float or null.")
    return float(value)


def _load_optional_float_list(data: dict, *, key: str) -> list[float] | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"`{key}` must be a list of floats or null.")
    resolved: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)):
            raise ValueError(f"`{key}` must contain only floats.")
        resolved.append(float(item))
    return resolved
