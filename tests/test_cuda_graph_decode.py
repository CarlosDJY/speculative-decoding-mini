from __future__ import annotations

import pytest
import torch

from specdec.config import HFModelConfig

transformers = pytest.importorskip("transformers")

from specdec.adapters.hf import HFModelAdapter, _CudaGraphDecodeRunner  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

ATOL = 2e-3


def _tiny_llama() -> torch.nn.Module:
    config = transformers.LlamaConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=3,
        max_position_embeddings=256,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    with torch.device("cuda"):
        return transformers.LlamaForCausalLM(config).to(torch.float32).eval()


def _adapter(
    model: torch.nn.Module,
    *,
    max_graph_tokens: int = 4,
    prefill_buckets: tuple[int, ...] = (16, 32, 64, 128, 256),
) -> HFModelAdapter:
    return HFModelAdapter(
        model=model,
        tokenizer=None,
        name="tiny-llama",
        device=torch.device("cuda"),
        cache_implementation="static",
        max_cache_len=64,
        compiled_forward=None,
        graph_runner=_CudaGraphDecodeRunner(
            model=model,
            max_cache_len=64,
            max_graph_tokens=max_graph_tokens,
            prefill_buckets=prefill_buckets,
        ),
    )


@torch.inference_mode()
def _reference_rows(model: torch.nn.Module, ids: list[int], count: int) -> torch.Tensor:
    logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0]
    return logits[-count:].float()


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.allclose(actual.float(), expected, atol=ATOL), (
        f"max diff {(actual.float() - expected).abs().max().item()}"
    )


@requires_cuda
def test_graph_session_matches_full_forward_across_append_paths() -> None:
    model = _tiny_llama()
    adapter = _adapter(model)
    prefix = [5, 9, 13, 2, 7]
    session = adapter.start_session(prefix)
    _assert_close(session.current_logits, _reference_rows(model, prefix, 1)[0])

    ids = list(prefix)
    for token in (3, 11, 17):
        logits = session.append_token(token)
        ids.append(token)
        _assert_close(logits, _reference_rows(model, ids, 1)[0])

    for chunk in ([4, 8], [1, 2, 3], [6, 6, 6, 6, 6, 6]):  # last one exceeds graph limit
        rows = session.append_tokens(chunk)
        ids.extend(chunk)
        _assert_close(torch.stack(rows), _reference_rows(model, ids, len(chunk)))
    assert list(session.prefix_token_ids) == ids
    # 1/2/3-token steps replay exact-size graphs; the 5-token prefill and the 6-token
    # chunk are padded into the 16-token bucket graph.
    assert set(adapter.graph_runner._graphs) == {1, 2, 3, 16}


@requires_cuda
def test_bucketed_prefill_is_exact_and_falls_back_near_capacity() -> None:
    model = _tiny_llama()
    bucketed = _adapter(model)
    eager = _adapter(model, prefill_buckets=())
    prefix = [(7 * i + 3) % 97 for i in range(20)]  # 20 tokens -> 32-token bucket

    a = bucketed.start_session(prefix)
    b = eager.start_session(prefix)
    reference = _reference_rows(model, prefix, 1)[0]
    _assert_close(a.current_logits, reference)
    _assert_close(b.current_logits, reference)
    assert 32 in bucketed.graph_runner._graphs
    assert not eager.graph_runner._graphs
    # Pad slots written past the valid length must not leak into later steps.
    _assert_close(a.append_token(11), _reference_rows(model, prefix + [11], 1)[0])

    # At start=50 a 10-token chunk would need the 16-token bucket (50 + 16 > 64), so it
    # runs eagerly instead and stays exact.
    long_prefix = [(5 * i + 1) % 97 for i in range(50)]
    session = bucketed.start_session(long_prefix)
    chunk = [9, 8, 7, 6, 5, 4, 3, 2, 1, 2]
    rows = torch.stack(session.append_tokens(chunk))
    _assert_close(rows, _reference_rows(model, long_prefix + chunk, len(chunk)))


@requires_cuda
def test_graph_sessions_fork_interleave_and_rewind() -> None:
    model = _tiny_llama()
    adapter = _adapter(model)
    base_ids = [1, 2, 3, 4]
    base = adapter.start_session(base_ids)
    assert base.supports_rewind

    fork = base.fork()
    fork_ids = base_ids + [10, 20]
    fork.append_tokens([10, 20])
    # Interleave: the base session must be unaffected by the fork's writes.
    base_logits = base.append_token(30)
    _assert_close(base_logits, _reference_rows(model, base_ids + [30], 1)[0])
    fork_logits = fork.append_token(40)
    _assert_close(fork_logits, _reference_rows(model, fork_ids + [40], 1)[0])

    # A third session forces eviction of both, then each resumes correctly.
    other = adapter.start_session([7, 7, 7])
    _assert_close(other.append_token(8), _reference_rows(model, [7, 7, 7, 8], 1)[0])
    _assert_close(base.append_token(31), _reference_rows(model, base_ids + [30, 31], 1)[0])

    # Rewind drops the last two fork tokens; stale slots must be ignored.
    fork.rewind(prefix_length=len(fork_ids) - 1, current_logits=fork.current_logits)
    rewound_ids = fork_ids[:-1] + [50]
    _assert_close(fork.append_token(50), _reference_rows(model, rewound_ids, 1)[0])


@requires_cuda
def test_graph_session_reports_capacity_overflow() -> None:
    model = _tiny_llama()
    adapter = _adapter(model)
    session = adapter.start_session(list(range(1, 63)))
    session.append_tokens([1, 2])
    with pytest.raises(ValueError, match="capacity"):
        session.append_token(3)


def test_cuda_graph_decode_config_validation() -> None:
    with pytest.raises(ValueError, match="static"):
        HFModelConfig(model_name="m", cuda_graph_decode=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        HFModelConfig(
            model_name="m",
            cache_implementation="static",
            compile_enabled=True,
            cuda_graph_decode=True,
        )
    with pytest.raises(ValueError, match="cuda_graph_max_tokens"):
        HFModelConfig(model_name="m", cuda_graph_max_tokens=0)
    config = HFModelConfig(model_name="m", cache_implementation="static", cuda_graph_decode=True)
    assert config.cuda_graph_decode


def test_target_only_reference_kernel_override() -> None:
    from specdec.autoregressive import resolve_target_only_reference_kernel
    from specdec.config import DecodeConfig

    assert (
        resolve_target_only_reference_kernel(DecodeConfig(target_verify_mode="cached_batched"))
        == "exact_full_forward"
    )
    assert (
        resolve_target_only_reference_kernel(
            DecodeConfig(
                target_verify_mode="cached_batched",
                target_only_reference_kernel="incremental_cached",
            )
        )
        == "incremental_cached"
    )
    with pytest.raises(ValueError, match="target_only_reference_kernel"):
        DecodeConfig(target_only_reference_kernel="bogus")
