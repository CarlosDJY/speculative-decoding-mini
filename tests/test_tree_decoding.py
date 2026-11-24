from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from specdec.config import DecodeConfig

transformers = pytest.importorskip("transformers")

from specdec.adapters.hf import HFModelAdapter, _CudaGraphDecodeRunner  # noqa: E402
from specdec.tree import TreeConfig, TreeSpeculativeDecoder  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
VOCAB = 97
MAX_CACHE = 192


def _tiny_llama(seed: int) -> torch.nn.Module:
    config = transformers.LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=3,
        max_position_embeddings=256,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    with torch.device("cuda"):
        return transformers.LlamaForCausalLM(config).to(torch.float32).eval()


def _adapter(model: torch.nn.Module) -> HFModelAdapter:
    tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda ids, **_: "")
    return HFModelAdapter(
        model=model,
        tokenizer=tokenizer,
        name="tiny",
        device=torch.device("cuda"),
        cache_implementation="static",
        max_cache_len=MAX_CACHE,
        compiled_forward=None,
        graph_runner=_CudaGraphDecodeRunner(
            model=model, max_cache_len=MAX_CACHE, max_graph_tokens=8
        ),
    )


@torch.inference_mode()
def _greedy_reference(model: torch.nn.Module, prompt: list[int], steps: int) -> list[int]:
    ids = list(prompt)
    out = []
    for _ in range(steps):
        logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0, -1]
        token = int(logits.argmax())
        out.append(token)
        ids.append(token)
    return out


@requires_cuda
@pytest.mark.parametrize("draft_seed", [0, 1], ids=["draft_equals_target", "unrelated_draft"])
@pytest.mark.parametrize(
    "tree_config",
    [TreeConfig.chain(3), TreeConfig(depth=4, level_width=3, branch=3, max_nodes=12)],
    ids=["chain", "tree"],
)
@pytest.mark.parametrize("prompt", [[5], [5, 9, 13, 2, 7, 21, 33, 4, 8, 1]], ids=["p1", "p10"])
def test_tree_decoding_matches_greedy_target(draft_seed, tree_config, prompt) -> None:
    target_model = _tiny_llama(0)
    draft_model = target_model if draft_seed == 0 else _tiny_llama(draft_seed)
    decoder = TreeSpeculativeDecoder(
        _adapter(draft_model),
        _adapter(target_model),
        decode_config=DecodeConfig(max_new_tokens=40, stop_on_eos=False),
        tree_config=tree_config,
    )
    result = decoder.generate(prompt)
    assert result.generated_token_ids == _greedy_reference(target_model, prompt, 40)
    stats = decoder.last_stats
    tokens_per_round = 40 / stats.rounds
    if draft_seed == 0:
        # Identical draft: every round should accept the full depth (+ bonus).
        assert tokens_per_round > tree_config.depth
    # Fewer target calls than target-only (40) whenever anything was accepted.
    assert result.metrics.target_model_calls == stats.rounds + 1


@requires_cuda
def test_masked_forward_matches_causal_append() -> None:
    model = _tiny_llama(0)
    runner = _CudaGraphDecodeRunner(model=model, max_cache_len=64, max_graph_tokens=8)
    prefix = [3, 1, 4, 1, 5, 9]
    a, _ = runner.prefill(prefix)
    causal = runner.run(a, [2, 6, 5], start=len(prefix))
    b, _ = runner.prefill(prefix)
    rows = torch.zeros((3, 64), dtype=torch.bool)
    for i in range(3):
        rows[i, : len(prefix) + i + 1] = True
    masked = runner.run_masked(b, [2, 6, 5], [6, 7, 8], rows, start=len(prefix))
    assert torch.allclose(causal, masked, atol=1e-4)


def test_tree_config_validation() -> None:
    with pytest.raises(ValueError):
        TreeConfig(depth=0)
    assert TreeConfig.chain(4) == TreeConfig(depth=4, level_width=1, branch=1, max_nodes=4)


@requires_cuda
def test_draft_chain_matches_stepwise_across_graphs_and_allocator_churn() -> None:
    # Regression: buffers the chain graph reads (offsets, per-step inputs) were not kept
    # alive, so once a second graph was captured and memory was reused, replays read
    # garbage cache positions and wrote KV to the wrong slots.
    model = _tiny_llama(0)
    fused = _CudaGraphDecodeRunner(model=model, max_cache_len=MAX_CACHE, max_graph_tokens=8)
    stepwise = _CudaGraphDecodeRunner(model=model, max_cache_len=MAX_CACHE, max_graph_tokens=8)
    prefix = [5, 9, 13]
    fused_state, _ = fused.prefill(prefix)
    for pending in ([2], [7, 8], [3, 4], [6], [1, 2]):
        start = len(prefix)
        drafted = fused.draft_chain(fused_state, pending, start=start, depth=3)
        _churn = [torch.empty(1 << 16, device="cuda") for _ in range(8)]  # reuse freed memory
        del _churn
        reference_state, _ = stepwise.prefill(prefix)
        logits = stepwise.run(reference_state, pending, start=start)
        expected = [int(logits[-1].argmax())]
        for step in range(2):
            logits = stepwise.run(
                reference_state, [expected[-1]], start=start + len(pending) + step
            )
            expected.append(int(logits[-1].argmax()))
        assert drafted == expected
        prefix = prefix + pending + drafted[:2]
        fused_state.length = len(prefix)
