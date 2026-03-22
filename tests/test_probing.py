import pytest
import torch
from torch import nn

from specdec.config import DecodeConfig, HFModelConfig, SamplingConfig, TransformersRunConfig
from specdec.forward_breakdown import (
    ForwardModuleProbeStat,
    ForwardModuleTimingRecorder,
    aggregate_forward_module_probe_stats,
    resolve_forward_breakdown_targets,
)
from specdec.probing import (
    SessionForwardBreakdownProbeResult,
    _probe_static_single_token_runtime_kernels,
    probe_transformers_session_forward_breakdown,
    split_probe_token_ids,
    summarize_logits_against_reference,
    summarize_timings,
)


def test_split_probe_token_ids_returns_prefix_and_chunk() -> None:
    prefix, chunk = split_probe_token_ids(
        list(range(10)),
        prefix_token_count=4,
        chunk_token_count=3,
    )

    assert prefix == [0, 1, 2, 3]
    assert chunk == [4, 5, 6]


def test_split_probe_token_ids_rejects_short_sequences() -> None:
    with pytest.raises(ValueError):
        split_probe_token_ids(
            [1, 2, 3],
            prefix_token_count=2,
            chunk_token_count=2,
        )


def test_summarize_timings_computes_basic_statistics() -> None:
    summary = summarize_timings([0.010, 0.020, 0.030])

    assert summary["mean_wall_time_sec"] == pytest.approx(0.020)
    assert summary["median_wall_time_sec"] == pytest.approx(0.020)
    assert summary["min_wall_time_sec"] == pytest.approx(0.010)
    assert summary["max_wall_time_sec"] == pytest.approx(0.030)
    assert summary["std_wall_time_sec"] > 0


def test_summarize_logits_against_reference_tracks_diff_and_top1() -> None:
    reference = torch.tensor([0.1, 0.9, 0.0], dtype=torch.float32)
    outputs = [
        torch.tensor([0.1, 0.9, 0.0], dtype=torch.float32),
        torch.tensor([0.2, 0.8, 0.0], dtype=torch.float32),
        torch.tensor([0.7, 0.2, 0.1], dtype=torch.float32),
    ]

    max_diff, mean_diff, argmax_match_count, argmax_match_ratio, comparison_position_count = (
        summarize_logits_against_reference(
            outputs,
            reference_logits=reference,
        )
    )

    assert max_diff == pytest.approx(0.7)
    assert mean_diff == pytest.approx((0.0 + 0.1 + 0.7) / 3)
    assert argmax_match_count == 2
    assert argmax_match_ratio == pytest.approx(2 / 3)
    assert comparison_position_count == 3


def test_summarize_logits_against_reference_supports_multirow_outputs() -> None:
    reference = torch.tensor(
        [
            [0.1, 0.9, 0.0],
            [0.8, 0.1, 0.1],
        ],
        dtype=torch.float32,
    )
    outputs = [
        torch.tensor(
            [
                [0.1, 0.9, 0.0],
                [0.8, 0.1, 0.1],
            ],
            dtype=torch.float32,
        ),
        torch.tensor(
            [
                [0.2, 0.8, 0.0],
                [0.1, 0.6, 0.3],
            ],
            dtype=torch.float32,
        ),
    ]

    max_diff, mean_diff, argmax_match_count, argmax_match_ratio, comparison_position_count = (
        summarize_logits_against_reference(
            outputs,
            reference_logits=reference,
        )
    )

    assert max_diff == pytest.approx(0.7)
    assert mean_diff == pytest.approx((0.0 + 0.7) / 2)
    assert argmax_match_count == 3
    assert argmax_match_ratio == pytest.approx(3 / 4)
    assert comparison_position_count == 4


def test_resolve_forward_breakdown_targets_finds_llama_like_modules() -> None:
    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)
            self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
            self.norm = nn.LayerNorm(4)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = FakeBackbone()
            self.lm_head = nn.Linear(4, 8)

    model = FakeModel()

    targets = resolve_forward_breakdown_targets(model)

    assert [name for name, _ in targets] == [
        "embed_tokens",
        "layers.0",
        "layers.1",
        "norm",
        "lm_head",
    ]


def test_forward_module_timing_recorder_collects_stats() -> None:
    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)
            self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.norm = nn.LayerNorm(4)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            hidden = self.embed_tokens(input_ids)
            for layer in self.layers:
                hidden = layer(hidden)
            return self.norm(hidden)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = FakeBackbone()
            self.lm_head = nn.Linear(4, 8)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            hidden = self.model(input_ids)
            return self.lm_head(hidden)

    model = FakeModel()
    targets = resolve_forward_breakdown_targets(model)
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)

    with ForwardModuleTimingRecorder(targets, synchronize_cuda_per_module=False) as recorder:
        output = model(input_ids)

    assert tuple(output.shape) == (1, 2, 8)
    stats = recorder.build_stats()
    names = {stat.name for stat in stats}
    assert {"embed_tokens", "layers.0", "layers.1", "norm", "lm_head"} <= names
    assert all(stat.call_count == 1 for stat in stats)


def test_aggregate_forward_module_probe_stats_merges_layer_entries() -> None:
    aggregated = aggregate_forward_module_probe_stats(
        [
            ForwardModuleProbeStat(
                name="layers.0",
                call_count=2,
                total_wall_time_sec=0.020,
                avg_wall_time_sec=0.010,
                min_wall_time_sec=0.009,
                max_wall_time_sec=0.011,
                share_of_total_measured_sec=0.4,
            ),
            ForwardModuleProbeStat(
                name="layers.1",
                call_count=2,
                total_wall_time_sec=0.030,
                avg_wall_time_sec=0.015,
                min_wall_time_sec=0.014,
                max_wall_time_sec=0.016,
                share_of_total_measured_sec=0.6,
            ),
            ForwardModuleProbeStat(
                name="lm_head",
                call_count=2,
                total_wall_time_sec=0.010,
                avg_wall_time_sec=0.005,
                min_wall_time_sec=0.004,
                max_wall_time_sec=0.006,
                share_of_total_measured_sec=0.2,
            ),
        ]
    )

    by_name = {stat.name: stat for stat in aggregated}
    assert by_name["decoder_layers_total"].call_count == 4
    assert by_name["decoder_layers_total"].total_wall_time_sec == pytest.approx(0.050)
    assert by_name["lm_head"].total_wall_time_sec == pytest.approx(0.010)


def test_probe_transformers_session_forward_breakdown_builds_payload(
    monkeypatch,
    tmp_path,
) -> None:
    import specdec.probing as probing

    config = TransformersRunConfig(
        runtime="transformers",
        draft_model=HFModelConfig(model_name="draft"),
        target_model=HFModelConfig(model_name="target"),
        decode=DecodeConfig(gamma=2, max_new_tokens=16),
        sampling=SamplingConfig(strategy="greedy", temperature=1.0),
        prompt="Speculative decoding is",
        seed=7,
    )

    fake_result = SessionForwardBreakdownProbeResult(
        role="draft",
        model_name="draft",
        operation_name="append_token",
        token_count=1,
        resolved_probe_text="Speculative decoding is",
        total_probe_tokens=32,
        prefix_token_count=16,
        cache_implementation="static",
        wrapper_profile_total_wall_time_sec=0.01,
        wrapper_profile_stats=[
            {
                "name": "hf.session.append_token.forward",
                "call_count": 1,
                "total_wall_time_sec": 0.009,
                "self_wall_time_sec": 0.009,
                "share_of_wall_time": 0.9,
            }
        ],
        module_measure_iterations=2,
        synchronize_cuda_per_module=True,
        module_group_stats=[
            ForwardModuleProbeStat(
                name="decoder_layers_total",
                call_count=2,
                total_wall_time_sec=0.008,
                avg_wall_time_sec=0.004,
                min_wall_time_sec=0.0035,
                max_wall_time_sec=0.0045,
                share_of_total_measured_sec=0.8,
            )
        ],
        module_stats=[],
    )

    class FakeAdapter:
        pass

    monkeypatch.setattr(
        probing.HFModelAdapter,
        "from_pretrained",
        classmethod(lambda cls, model_config: FakeAdapter()),
    )
    monkeypatch.setattr(
        probing,
        "probe_hf_session_forward_breakdown",
        lambda adapter, **kwargs: fake_result,
    )
    monkeypatch.setattr(probing, "_release_model", lambda adapter: None)
    monkeypatch.setattr(
        probing,
        "_write_probe_payload",
        lambda payload, output_dir, filename_prefix: tmp_path / f"{filename_prefix}.json",
    )

    payload, output_path = probe_transformers_session_forward_breakdown(
        config,
        model_role="draft",
        token_count=1,
        operation_name="append_token",
        warmup_iterations=1,
        measure_iterations=2,
        output_dir=tmp_path,
    )

    assert payload["model_role"] == "draft"
    assert payload["operation_name"] == "append_token"
    assert payload["results"][0]["operation_name"] == "append_token"
    assert payload["results"][0]["module_group_stats"][0]["name"] == "decoder_layers_total"
    assert output_path == tmp_path / "session_forward_breakdown_probe.json"


def test_probe_static_single_token_runtime_kernels_adds_cudagraphs_generic_and_thin(
    monkeypatch,
) -> None:
    import specdec.probing as probing
    from specdec.adapters.hf import _build_compiled_forward

    class FakeCompileConfig:
        def __init__(self, **_kwargs: object) -> None:
            return None

    class FakeModel:
        def forward(self, **_kwargs: object):
            return type(
                "Output",
                (),
                {
                    "logits": torch.tensor([[[7.0, 7.0]]], dtype=torch.float32),
                    "past_key_values": "eager_cache",
                },
            )()

        __call__ = forward

        def get_compiled_call(self, _compile_config: object):
            def compiled_forward(**_kwargs: object):
                return type(
                    "Output",
                    (),
                    {
                        "logits": torch.tensor([[[7.0, 7.0]]], dtype=torch.float32),
                        "past_key_values": "generic_cache",
                    },
                )()

            return compiled_forward

    def fake_thin_forward(
        input_ids: torch.Tensor,
        past_key_values: object,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, str]:
        del past_key_values, cache_position
        return input_ids.to(dtype=torch.float32).unsqueeze(-1).repeat(1, 1, 2), "thin_cache"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: fake_thin_forward,
    )
    monkeypatch.setattr(
        probing,
        "_measure_timings",
        lambda run_once, warmup_iterations, measure_iterations: [0.01],
    )
    monkeypatch.setattr(
        probing,
        "_collect_logits",
        lambda run_once, iterations: [run_once()],
    )

    compiled_forward = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    class FakeSession:
        model = FakeModel()
        _cache_implementation = "static"
        _device = torch.device("cpu")
        _past_key_values = "pkv"
        _compiled_forward = compiled_forward

        def fork(self):
            return self

        def _build_cache_position(self, token_count: int) -> torch.Tensor:
            return torch.arange(0, token_count, device=self._device, dtype=torch.long)

    kernels = _probe_static_single_token_runtime_kernels(
        FakeSession(),
        token_id=7,
        reference_logits=torch.tensor([7.0, 7.0], dtype=torch.float32),
        warmup_iterations=0,
        measure_iterations=1,
    )

    kernel_names = {kernel.kernel_name for kernel in kernels}
    assert "cudagraphs_generic_forward_cached_single_token_direct" in kernel_names
    assert "cudagraphs_thin_forward_cached_single_token_direct" in kernel_names
