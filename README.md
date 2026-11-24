# Speculative Decoding Mini

一个面向持续开发的 Speculative Decoding Mini 实现。

当前目标不是一次性拼一个 demo，而是先搭出一个工程上顺手、接口清晰、便于后续接入真实 Hugging Face 模型的实现基线。项目会同时保留两条路径：

- `toy / mock` 路径：用于验证 acceptance / correction 等核心算法逻辑。
- `hf / real model` 路径：用于后续接入真实 draft / target 模型，例如你后面计划尝试的 Qwen 组合。

## Architecture

核心模块分成四层：

- `specdec.adapters`
  - 统一模型接口
  - 当前提供 `BigramModelAdapter` 与 `HFModelAdapter`
- `specdec.sampling`
  - 统一管理 greedy / multinomial 的“最终采样分布”
  - 接受率与纠偏采样都基于这里的分布定义
- `specdec.decoder`
  - Speculative Decoding 主循环
  - 负责 propose / verify / accept / reject / all-accept extra token
- `specdec.metrics`
  - 累积轮次、接受率、target 调用次数等指标

## Why Torch Is Managed By Conda

项目代码依赖 `torch`，但 `pyproject.toml` 故意不把它声明成普通 pip 依赖。原因是这里必须优先保证 CUDA 版 PyTorch，而不是让 `pip install -e .` 默认拉取 CPU 轮子。

因此建议的环境流程是：

1. 创建并激活 `conda` 环境
2. 禁用 user-site 污染
3. 安装官方 CUDA 版 PyTorch
4. 再执行 `pip install -e .[dev]`

当前本机已经完成以下验证：

- conda env: `specdec`
- PyTorch: `2.10.0+cu128`
- CUDA available: `True`
- GPU: `NVIDIA GeForce RTX 5070 Ti`

## Quickstart

```powershell
conda activate specdec
python -m pip install -e .[dev]
python -m specdec.cli check-env
python -m specdec.cli toy-demo --strategy greedy
```

如果你是通过 `environment.yml` 或 `scripts/create_env.ps1` 建环境，`PYTHONNOUSERSITE=1` 会一并写入环境变量，避免用户级 `site-packages` 污染新环境。

## Running The Toy Demo

```powershell
python -m specdec.cli toy-demo --strategy greedy --gamma 2 --max-new-tokens 4
python -m specdec.cli toy-demo --strategy multinomial --gamma 2 --max-new-tokens 6 --seed 7
```

## Future Hugging Face Usage

For the first real-model path on this machine, the recommended pair is:

- draft: `Qwen/Qwen3.5-0.8B-Base`
- target: `Qwen/Qwen3.5-2B-Base`

Why this is the default:

- `Base` checkpoints are a cleaner fit for raw next-token decoding than chat/instruct checkpoints.
- On a 16 GB GPU, loading both draft and target in the same process is much safer with `0.8B + 2B`.
- `0.8B + 4B` is not ruled out, but it is better treated as a second-step experiment after the real-model path is stable.

The easiest way to launch the first real-model run is now the config-driven entrypoint:

```powershell
python -m specdec.cli run-config --config configs/qwen_pair.example.yaml
```

To benchmark `target-only` vs `speculative` on the same real-model setup:

```powershell
python -m specdec.cli benchmark-config --config configs/qwen_pair.example.yaml --warmup-runs 1 --repeat-runs 3
```

To profile which internal steps dominate wall-clock on the current path:

```powershell
python -m specdec.cli profile-config --config configs/smollm2_pair.example.yaml --mode both --warmup-runs 1 --top-n 12
```

To run the HF-native `StaticCache` draft spike:

```powershell
python -m specdec.cli benchmark-config --config configs/smollm2_pair_static_draft.example.yaml --warmup-runs 1 --repeat-runs 2
python -m specdec.cli profile-config --config configs/smollm2_pair_static_draft.example.yaml --mode speculative --warmup-runs 1 --top-n 12
python -m specdec.cli benchmark-logit-gap-compare-config --config configs/smollm2_pair_static_draft_cudagraphs.example.yaml --warmup-runs 1 --repeat-runs 3
```

The benchmark JSON now also records:

- `config.target_verify_mode`
- `config.target_only_reference_kernel`
- `correctness.token_ids_match`
- `correctness.generated_text_match`
- `correctness.full_text_match`

For cache-alignment experiments on a smaller public pair, use:

```powershell
python -m specdec.cli probe-cache-config --config configs/smollm2_pair.example.yaml
```

This probes three things for the configured model(s):

- prefix-only next-token logits vs the same position inside a full forward
- single-token cached append vs full forward
- multi-token cached append vs full forward

The SmolLM2 example config also enables:

```yaml
decode:
  target_verify_mode: cached_batched
```

This switches the speculative target verifier from token-by-token verification to a
single cached batched verification pass per round. It requires a target-session cache
that supports rewind/crop after partial rejection.

For the current SmolLM2 benchmark track, the target-only reference is also switched to
an exact/full-forward baseline when `target_verify_mode: cached_batched` is enabled.
This removes the old "incremental cached baseline vs batched verify kernel" mismatch.

`sampling.strategy: greedy` now uses a dedicated deterministic verify/correct path:

- accept iff the draft token equals the target argmax
- reject by emitting the target argmax directly
- avoid uniform randomness on greedy rejection rounds

On the current SmolLM2 cached-batched benchmark track, this restored exact correctness
against the exact/full-forward target-only baseline while reducing target calls to `32`
vs `64` for target-only. The latest benchmark artifact is:

- `outputs/benchmarks/benchmark_20260321_174354.json`
- profiling artifact for step-level timing:
  - `outputs/profiles/profile_20260321_180136.json`

When `target_verify_mode: cached_batched` is enabled, the target-only reference path
automatically switches to an `exact_full_forward` baseline so the comparison no longer
uses the older incremental cached target-only kernel.

## HF StaticCache Spike

The Hugging Face model config now supports a small runtime experiment surface:

- `cache_implementation: dynamic | static`
- `max_cache_len`
- `compile_enabled`
- `compile_fullgraph`
- `compile_dynamic`
- `compile_backend`
- `compile_mode: <string> | null`

The first spike keeps the target model on the validated dynamic-cache path and switches
only the smaller draft model to `StaticCache` via:

- `configs/smollm2_pair_static_draft.example.yaml`
- `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`

Current result on this machine:

- eager `StaticCache` on the draft path is correct, but slower end-to-end than the
  current dynamic-cache draft path
- compiled draft decode is now usable on the local Windows + CUDA stack through:
  - `aot_eager` with `compile_mode: null`
  - `cudagraphs` with `compile_mode: null`
- the `cudagraphs` path now also calls `torch.compiler.cudagraph_mark_step_begin()`
  before each compiled forward so it can stay on the fast path on this machine
- among the HF-native compiled options tested so far, `cudagraphs` is the best
  speculative runtime on this stack, but it is still slower than target-only
- `inductor` is still blocked on the native Windows setup because:
  - local `torch.compile(..., backend='inductor')` fails with `TritonMissing`
  - the current platform has no matching official `triton` / `pytorch-triton` wheel
  - the official Triton support surface is Linux, not native Windows CUDA

## Manual CUDA Graph Decode

Per-step decode on this stack is CPU-launch-bound (~0.8–1.0 ms per decoder layer,
independent of model width), so the 30-layer SmolLM2-135M draft step (~27–30 ms) was
slower than the 24-layer 1.7B target step (~20 ms). Speculative decoding cannot win
with a draft/target cost ratio above 1.

The `torch.compile(backend="cudagraphs")` path above did not fix this: Dynamo treats
the StaticCache tensors as non-static inputs (`cudagraph_recorded_non_static_inputs`),
the `@profiled` wrapper adds a graph break, and the step stays at ~29 ms. Separately,
leaving `max_cache_len` unset makes every step attend over all 8192 cache slots.

`cuda_graph_decode: true` replaces that with manually captured `torch.cuda.CUDAGraph`s
bound to a fixed-address KV workspace; sessions swap their valid KV prefix in/out only
when the active session changes. Static sessions on this path also support `rewind`.

```powershell
python -m specdec.cli benchmark-config --config configs/smollm2_pair_cuda_graph_draft.example.yaml --warmup-runs 1 --repeat-runs 3
```

Random-weight SmolLM2-shape measurements (RTX 5070 Ti, `max_cache_len: 512`):

| path | draft 1-token step | target 1-token step |
|---|---|---|
| eager static | 27.7 ms | 26.3 ms |
| `torch.compile` cudagraphs | 11.2 ms (29.4 ms at 8192) | – |
| manual CUDA graph | **3.7 ms** | **9.4 ms** |

When the target also uses `cuda_graph_decode`, set
`decode.target_only_reference_kernel: incremental_cached` so the target-only baseline
is timed on the same graph session runtime. The default `auto` keeps timing the
eager `exact_full_forward` baseline under `cached_batched`; correctness is always
reported against both kernels in `correctness.by_reference_kernel`.

Chunks longer than `cuda_graph_max_tokens` (prompt prefill, and the fresh prefills of
the greedy live-extra-token drift repair) are right-padded into
`cuda_graph_prefill_buckets` graphs (default 16/32/64/128/256; `[]` = eager).

Real SmolLM2-135M → 1.7B, both models on `cuda_graph_decode`, target-only timed on the
same graph runtime (`incremental_cached`), 64 new tokens, single prompt, transformers
4.57: target-only 0.618 s; speculative γ=2 0.593 s (1.04×), γ=4 0.510 s (**1.21×**),
γ=6 0.624 s (0.99×). Every γ matched `exact_full_forward` token-for-token.

## Tree Speculative Decoding And Fused Chain Drafting

On the CUDA graph runtime a forward costs almost the same for 1 or 32 tokens
(SmolLM2-1.7B: 8.8 ms → 10.2 ms; 135M: 3.6 ms → 5.0 ms), so verification width is
nearly free. `src/specdec/tree.py` (`TreeSpeculativeDecoder`, greedy only, both models on
`cuda_graph_decode`) uses that:

- the draft expands a token tree level by level, one forward per level whatever its
  width (`level_width` best nodes by cumulative log-prob, `branch` children each);
- the draft's own greedy chain is always kept, so a tree never verifies less than the
  same-depth chain;
- the target verifies root + up to `max_nodes` nodes in one forward with a tree
  attention mask and RoPE position = depth (`run_masked`), and the accepted path's KV is
  compacted to contiguous slots (`compact`);
- a width-1 tree is a chain and takes a fused path: `draft_chain` replays all draft
  steps (argmax fed back on the GPU) in one CUDA graph, verified by the plain causal path.

```powershell
python -m specdec.cli benchmark-tree-config --config <both-models-cuda-graph.yaml> --prompt-file .codex/prompts/compiled_static_eval_prompts_20260323_large.txt --variant chain3=chain:3 --variant t4w4b4=tree:d4w4b4n24 --include-maintained
```

24-prompt eval set, 64 new tokens, both models and target-only on CUDA graphs
(transformers 4.57): target-only 14.89 s; fused chain γ=3 13.19 s (1.13×); tree
depth 4 / width 4 / branch 4 / 24 nodes 13.09 s (1.14×, 3.02 accepted per round vs
2.02 for the depth-4 chain); maintained `SpeculativeDecoder` 15.25 s (0.98×). Fusing the
chain draft alone saves 8–11% versus stepwise drafting.

Token-exact agreement with `exact_full_forward` varies by kernel (chains 19/24, trees
12–14/24, incremental target-only itself 12/24). Every first divergence checked was at a
bf16 top1/top2 logit gap of 0.0 or 0.125 (an exact tie or one ulp), i.e. tie-breaking,
not a logic error; the fp32 tests require exact greedy agreement.

后续接入真实模型时，可以直接使用 CLI：

```powershell
python -m specdec.cli hf-generate `
  --draft-model "<draft-model-name>" `
  --target-model "<target-model-name>" `
  --prompt "Speculative decoding is" `
  --strategy greedy `
  --gamma 4 `
  --max-new-tokens 32
```

当前实现已经做了 tokenizer signature 校验，避免 draft / target 意外使用不兼容词表。

## Runtime Choice Notes

对于这个项目，需要分清两件事：

1. 我们自己实现的 speculative decoding 算法
2. 一个“跑模型很快”的推理/服务引擎

这两者并不完全等价。

当前项目里的 `SpeculativeDecoder` 需要拿到：

- draft 每一步的最终采样分布
- target 对候选 continuation 的逐步验证分布
- 拒绝时用于 `max(0, p - q)` 的纠偏分布

因此，当前主线实现仍然更适合直接使用 `transformers` / `torch` 风格的模型前向接口，而不是只依赖 OpenAI-compatible serving API。

### vLLM

`vLLM` 很适合做真实模型部署、GGUF 推理和后续 benchmark，但要注意两点：

- 按 vLLM 官方 GPU 安装文档，截止 `2026-03-21`，vLLM 仍然要求 `OS: Linux`，并明确写明“不原生支持 Windows”；官方建议 Windows 用户使用 `WSL` 或社区维护分支。
- vLLM 官方 GGUF 文档支持 `GGUF`，但标记为 experimental，并说明当前只支持 single-file GGUF。

所以，如果你坚持使用 `unsloth/Qwen3.5-0.8B-GGUF` 和 `unsloth/Qwen3.5-4B-GGUF`，最稳妥的工程路线是：

- 当前仓库继续在 Windows 下开发与验证算法
- 真实 GGUF 推理放到 WSL/Linux 里的 vLLM
- 后续再做 target-only / serving benchmark

### SGLang

`SGLang` 官方文档对 ModelScope 支持更直接，也支持 OpenAI-compatible serving，但当前官方文档里：

- `Transformers fallback` 明确写了 `except GGUF`
- `Quantization` 页面写的是 GGUF “soon support”

所以，如果模型资产就是 GGUF，SGLang 现在不是更稳的落点。

### Recommended Split

当前建议把路线拆成两层：

- 算法实现层：继续用当前仓库里的 `HFModelAdapter`
- 服务/性能层：后续单独接入 `vLLM`，优先作为 GGUF 真实模型运行环境

这能同时保住“算法可控”和“后续真实模型能跑”。

## Development

```powershell
pytest
ruff check .
```
