# Findings & Decisions

## Requirements
- 在当前项目里构建一个 Speculative Decoding 的 Mini 实现。
- 优先目标是先建立正确、可维护、可扩展的开发基线，而不是只做一次性实验脚本。
- 需要把工程文件、规划文件和研究记录持续沉淀到 `.codex/`。
- 用户后续可能使用 `qwen3.5-0.8b` 作为 draft model，`qwen3.5-4b` 作为 target model。
- Python 环境必须通过 conda 创建，并使用 CUDA 版 PyTorch。

## Research Findings
- 标准 speculative decoding 的关键闭环仍然是：draft propose、target verify、modified rejection sampling、all-accept 时额外采样一个 token。
- 接受概率必须基于“最终采样分布上的概率”，而不是原始 logits。
- 如果支持 greedy，可以把 greedy 视为 one-hot 的最终分布，这样 acceptance / correction 逻辑仍然统一。
- Mini 初版避免 `top-k` / `top-p` / batching / 动态 `gamma`，可以显著降低 support 与回滚复杂度。
- 工程上最适合的主线结构是：
  - `adapters`
  - `sampling`
  - `decoder`
  - `metrics`
- 当前已经实现两类 adapter：
  - `BigramModelAdapter`
  - `HFModelAdapter`
- 当前实现已经具备 tokenizer signature 校验，能在接入真实 draft / target 模型时提前发现词表不兼容问题。
- 当前环境下，fresh conda env 会被用户级 `site-packages` 污染；设置 `PYTHONNOUSERSITE=1` 后，环境隔离恢复正常。
- 本机已验证：
  - `conda` 可用
  - GPU 为 `NVIDIA GeForce RTX 5070 Ti`
  - CUDA 驱动报告版本为 `13.1`
  - `torch 2.10.0+cu128` 可正常识别 CUDA
- 截止 `2026-03-21`，vLLM 官方 GPU 安装文档仍写明运行要求为 `Linux`，并说明 Windows 不原生支持；官方建议 Windows 用户使用 `WSL` 或社区维护分支。
- 截止 `2026-03-21`，vLLM 官方 GGUF 文档确认支持 GGUF，但标注为 experimental，且当前只支持 single-file GGUF。
- 截止 `2026-03-21`，SGLang 官方文档中：
  - ModelScope 可以直接支持
  - 但 `Transformers fallback` 明确写了不支持 GGUF
  - Quantization 页面表述为 GGUF “soon support”
- 因此对于用户当前指定的 `unsloth/Qwen3.5-0.8B-GGUF` 和 `unsloth/Qwen3.5-4B-GGUF`，更合理的 serving 方向是 vLLM，而不是 SGLang。
- 但对于“我们自己实现 speculative decoding 算法”这件事，当前主线后端仍然更适合使用 `transformers` / `torch` 风格接口，因为 acceptance / correction 需要访问逐步分布，而不仅是普通 serving API。
- 用户新给出的非 GGUF 候选包括：
  - `Qwen/Qwen3.5-0.8B-Base` 或 `Qwen/Qwen3.5-0.8B`
  - `Qwen/Qwen3.5-2B-Base` 或 `Qwen/Qwen3.5-2B`
  - 以及可选的 `4B`
- 当前更稳的默认真实模型组合应为：
  - draft: `Qwen/Qwen3.5-0.8B-Base`
  - target: `Qwen/Qwen3.5-2B-Base`
- 这样选的主要原因不是“2B 一定最好”，而是：
  - Base checkpoint 更适合原始 next-token decoding
  - 在 16 GB GPU 上，同时加载 draft + target 时，`0.8B + 2B` 比 `0.8B + 4B` 更稳
  - `0.8B + 4B` 可以作为第二阶段实验，而不是首个默认真实模型路径
- 当前仓库已经支持通过 YAML 配置驱动真实模型入口：
  - `python -m specdec.cli run-config --config configs/qwen_pair.example.yaml`
- 目前 `run-config` 命令只支持 `runtime: transformers`，这是有意为之：
  - 当前自实现 speculative decoding 主线先要一个可直接访问分布的模型后端
  - `vLLM` 继续保留为后续 serving / benchmark 方向
- 真实模型下载已完成：
  - `Qwen/Qwen3.5-0.8B-Base`
  - `Qwen/Qwen3.5-2B-Base`
- 当前本地缓存快照路径为：
  - `C:\Users\1\.cache\huggingface\hub\models--Qwen--Qwen3.5-0.8B-Base\snapshots\a9a407bcae463285164cc9133995c515379cebe5`
  - `C:\Users\1\.cache\huggingface\hub\models--Qwen--Qwen3.5-2B-Base\snapshots\982d64a16433b4ece3b33ee53b24a0b416bd979a`
- 当前下载后的本地体积约为：
  - `0.8B-Base`: `1.648 GB`
  - `2B-Base`: `4.257 GB`
- 当前机器上已成功完成一次真实双模型 speculative decoding 首跑：
  - prompt: `Speculative decoding is`
  - decode: `gamma=2`, `max_new_tokens=8`, `greedy`
  - generated text: `a technique that predicts the next token in`
  - acceptance rate: `0.4444`
  - tokens per target call: `1.6`
- 当前真实模型路径仍有两类非阻塞提示：
  - 未设置 HF token，因此会有 unauthenticated request 提示
  - Qwen 相关加速库未安装，因此会 fallback 到 torch 实现
- 真实模型 benchmark 已完成，输出文件为：
  - `outputs/benchmarks/benchmark_20260321_045435.json`
- 当前 benchmark 条件：
  - prompt: `Speculative decoding is`
  - decode: `gamma=4`, `max_new_tokens=64`, `greedy`
  - warmup: `1`
  - repeats: `3`
- 当前 benchmark 结果：
  - target-only:
    - wall time: `17.863 s`
    - throughput: `3.583 tok/s`
    - target calls: `64`
    - peak GPU memory: `3.564 GB`
  - speculative:
    - wall time: `31.284 s`
    - throughput: `2.046 tok/s`
    - target calls: `24`
    - draft calls: `91`
    - acceptance rate: `0.4505`
    - tokens per target call: `2.667`
    - peak GPU memory: `4.967 GB`
  - comparison:
    - speedup vs target-only: `0.571x`
    - target call reduction: `62.5%`
    - extra peak GPU memory: `1.403 GB`
- 关键解释：
  - 当前 speculative decoding 已经显著减少了 target 调用次数
  - 但由于当前实现没有使用 KV cache，draft 侧还要做大量完整前向，导致总 wall-clock 反而更慢
  - 同时当前 Qwen 路径缺少更快的可选加速库，继续放大了 wall-clock 劣势
- 正确性方面已补充确认：
  - 在上述 greedy benchmark 条件下，target-only 与 speculative 的生成 token 序列完全一致
  - 完整文本输出也完全一致

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| 使用 `src/` layout 和可编辑安装 | 更适合持续开发、测试和后续模块扩展 |
| `torch` 不在 `pyproject.toml` 里作为普通 pip 依赖主导安装 | 需要优先保证 CUDA 轮子，而不是让 pip 默认拉取 CPU 版 |
| 将环境复现责任拆成 `environment.yml` + `scripts/create_env.ps1` | 既有声明式定义，也有 Windows 下的快捷脚本 |
| 保留 `configs/qwen_pair.example.yaml` | 为后续接入真实 Qwen draft/target 组合预留工程入口 |
| 新增 `configs/vllm_qwen_gguf.example.yaml` | 将 GGUF + ModelScope + vLLM 的 serving 路线单独文档化，避免与当前核心算法后端混淆 |
| 默认真实模型对使用 `Qwen/Qwen3.5-0.8B-Base` + `Qwen/Qwen3.5-2B-Base` | 这是当前机器上更稳的首个真实模型路径 |
| 额外保留 `4B` 候选配置 | 为后续在同一机器上尝试更大 target 预留路径，但不作为第一默认值 |
| 为真实模型运行增加 `run-config` 命令与 YAML loader | 让真实模型首跑更可复现，也方便后续调整模型对、采样和 decode 参数 |
| 当前不把 `vLLM` 作为 `0.8B-Base + 2B-Base` 首轮真实模型主后端 | 真实 speculative decoding 内核当前需要直接访问分布；先把 `transformers` 路径跑通更稳 |
| 当前 benchmark 结论优先用于定位“为什么没加速”，而不是为了证明首版已经具备性能优势 | 首版的目标仍是 correctness-first，benchmark 结果主要用于指导下一步优化 |
| 首版验证以 toy tests + CLI smoke run 为主 | 能快速闭环 correctness，同时保留后续接真实模型的余地 |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| 仓库最初几乎为空，缺少现成结构 | 按 from-scratch 项目方式设计工程骨架 |
| `conda run` 在并行执行下偶发临时文件锁问题 | 后续测试与验证改用环境内的 `python.exe` / `ruff.exe` |
| editable install 生成了 `egg-info` 产物 | 清理文件并通过 `.gitignore` 忽略后续安装产物 |

## Resources
- 规划文件：`.codex/plans/task_plan.md`
- 技术笔记：`.codex/research/speculative_decoding_tech_notes.md`
- 决策记录：`.codex/research/implementation_decisions.md`
- 环境定义：`environment.yml`
- 环境脚本：`scripts/create_env.ps1`
- Qwen 样例配置：`configs/qwen_pair.example.yaml`
- 主入口 CLI：`src/specdec/cli.py`
- 原始论文：https://arxiv.org/abs/2302.01318
- Hugging Face assisted decoding 文档：https://huggingface.co/docs/transformers/en/assisted_decoding

## Visual/Browser Findings
- 原始论文摘要强调：通过更快的 draft model 提案，再通过 modified rejection sampling 保持 target 分布不变。
- Hugging Face 文档强调：assistant / target 最好共享 tokenizer，且常规 assisted decoding 不支持 batched inputs。

---
*Update this file after every 2 view/browser/search operations*
*This prevents visual information from being lost*

## 2026-03-21 Addendum
- After switching the SmolLM2 target-only reference to an exact/full-forward baseline,
  the remaining mismatch versus speculative decoding is no longer explained by the
  old session-kernel drift hypothesis alone.
- The current decoder is still implementing the exact-sampling correction rule
  `max(0, p - q)` on rejection.
- Under `sampling.strategy = greedy`, that correction rule is not equivalent to greedy
  target-only decoding, which chooses `argmax(p)`.
- Therefore, "pathwise token match against greedy target-only" should be treated as a
  stronger requirement than the current exact-sampling decoder semantics.

## 2026-03-21 Greedy Follow-up
- A dedicated deterministic greedy path is a better engineering fit than reusing the
  exact-sampling rejection branch under `sampling.strategy = greedy`.
- On the SmolLM2 cached-batched track, combining:
  - deterministic greedy verify/correct
  - exact/full-forward target-only baseline
  - post-commit target-session refresh on the committed greedy target path
  restored exact correctness against target-only while further reducing target calls.

## 2026-03-21 Target Refresh Optimization Hypothesis
- The current greedy cached-batched implementation refreshes the target session after
  every committed correction/extra token to avoid cross-round drift from repeated
  single-token cached appends.
- A more promising optimization than replacing `start_session(full_ids)` with
  `append_token(...)` is to avoid materializing that final committed target token at
  round end altogether.
- Candidate invariant:
  - keep the target session anchored at the committed prefix *before* the last emitted
    target token
  - carry that one emitted token as deferred state into the next round
  - fold it into the next round's `append_tokens(...)` batched verify call
- Why this looks promising:
  - it stays on the SmolLM2 path that already probed well: multi-token cached verify
  - it may remove the extra per-round target forward currently spent in
    `start_session(full_ids)`
  - it avoids relying on repeated cross-round single-token `append_token(...)`
    semantics, which are the known drift source

## 2026-03-21 Deferred Target Token Outcome
- The deferred target-token design works on the real SmolLM2 greedy cached-batched path
  without breaking exact correctness against the exact/full-forward target-only baseline.
- Real-model result after implementation:
  - `target_model_calls`: `32 -> 17`
  - `draft_model_calls`: stayed at `80`
  - correctness booleans remained all `true`
- The profile signal is especially strong:
  - `hf.adapter.start_session`: `17 calls / 612.8 ms -> 2 calls / 68.5 ms`
  - `decoder.advance_target_after_commit`: effectively disappeared as a cost bucket
  - speculative profile wall-clock improved from about `5.166 s` to about `4.231 s`
- The main remaining bottleneck is now more clearly draft-side proposal latency rather
  than target-session refresh overhead.

## 2026-03-21 Deferred Target Token Result
- Implemented the deferred-target-token path on the SmolLM2 cached-batched greedy
  track:
  - do not materialize the committed target correction/extra token at round end
  - carry it into the next round's `append_tokens(...)` verify continuation instead
- Correctness status:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `19 passed`
  - real-model correctness remained exact:
    - `token_ids_match = true`
    - `generated_text_match = true`
    - `full_text_match = true`
- New artifacts:
  - benchmark single run:
    - `outputs/benchmarks/benchmark_20260321_183847.json`
  - benchmark repeated runs:
    - `outputs/benchmarks/benchmark_20260321_184026.json`
  - sequential profile:
    - `outputs/profiles/profile_20260321_184159.json`
- What improved materially:
  - `target_model_calls` dropped from `32` to `17`
  - `tokens_per_target_call` increased from `2.0` to about `3.765`

## 2026-03-23 Action Selector Follow-up
- The current learned total-length controller is still a per-candidate regressor:
  - it predicts `candidate_utility_ms`
  - then runtime picks the candidate with the max predicted value
- The active large-train round-start artifact uses:
  - `prediction_mode = candidate_utility_ms`
  - `objective_type = total_length_runtime_aligned`
  - `target_mode = runtime_aligned`
- That means the model is not directly trained as a discrete action selector yet.
- The next refactor direction is to make it a true decision-level classifier over
  actions like:
  - `target_only`
  - `single_step`
  - `speculative_len_k`
- The existing grouped-by-decision training structure in `learned_controller.py`
  should make that transition feasible without rebuilding the dataset pipeline from scratch.
  - `hf.adapter.start_session` dropped from `17` calls / about `612.8 ms` to
    `2` calls / about `109.8 ms`
  - `decoder.advance_target_after_commit` is now effectively free in the profile
- What did not improve:
  - wall-clock still did not beat the previous speculative path or target-only
    baseline on this stack
  - the sequential profile is still dominated by draft-side proposal work:
    - `decoder.propose`: about `4082.2 ms`
    - `hf.session.append_token`: about `4828.4 ms` across `79` calls
- Current interpretation:
  - the target refresh workaround was real overhead, but it was not the main
    wall-clock limiter
  - after removing most of that tax, the dominant remaining bottleneck is still
    draft-side eager single-token decode latency on the current `transformers`
    runtime path

## 2026-03-21 Benchmark Measurement Cleanup
- The old `benchmark-config` flow was mixing benchmark work with repeated model reloads
  and separate correctness/prompt-length passes, which made `gamma=2` vs `gamma=4`
  comparisons noisier than they should have been.
- `benchmark_transformers_config(...)` has now been refactored to:
  - load the draft and target models once
  - reuse the same prompt ids
  - measure scenarios in an interleaved order inside one process
- A new CLI command is available for shared-process gamma comparisons:
  - `python -m specdec benchmark-gamma-sweep-config --config ... --gammas 2 --gammas 4`
- Verified with:
  - `ruff check src/specdec tests`
  - `pytest tests` (`23 passed`)
- New benchmark artifacts:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_191222.json`
  - `outputs/benchmarks/benchmark_20260321_191303.json`
- Controlled shared-process sweep result:
  - `target_only`: `1.601 s`
  - `gamma=2`: `3.308 s`
  - `gamma=4`: `3.281 s`
- Updated interpretation:
  - the earlier impression that `gamma=2` was clearly best was at least partly
    caused by measurement noise
  - on the current SmolLM2 + HF eager path, `gamma=2` and `gamma=4` are effectively
    tied in wall-clock, while `gamma=4` reduces more target calls
  - the main performance problem is still draft-side cached single-token decode latency,
    not target verify

## 2026-03-21 Draft Cached-Append Sanity Check
- Ran a direct microbenchmark on `HuggingFaceTB/SmolLM2-135M` to compare:
  - cached single-token append
  - exact full forward next-token logits
- Across prefix lengths `4, 8, 16, 32, 64`:
  - cached append was about `36-40 ms`
  - full forward was about `39-48 ms`
- This means the cached draft path is only modestly better than full forward on the
  current runtime, so the speculative slowdown is not explained by a tiny Python bug

## 2026-03-22 Delayed Logit-Gap Activation Follow-up
- Finished the end-to-end migration for the new decode field:
  - `proposal_logit_gap_start_step`
- Engineering hardening completed together with the behavior change:
  - `src/specdec/decoder.py`
    - the greedy logit-gap signal is now computed only when the current proposal depth
      reaches `proposal_logit_gap_start_step`
  - `src/specdec/benchmarking.py`
    - benchmark/profile payload metadata now includes
      `proposal_logit_gap_start_step`
    - shared decode/sampling config payload generation was centralized to reduce future
      metadata drift
  - tests now cover:
    - YAML loading of `proposal_logit_gap_start_step`
    - validation failure on invalid values
    - greedy decoder behavior difference between immediate and delayed activation
    - benchmark metadata regression via `_shared_generation_config_payload(...)`
- Verification:
  - `ruff check src/specdec tests`

## 2026-03-22 Round Gating & Quantization Follow-up
- Added a second conservative round-level fallback on top of the existing
  `single_step` machinery:
  - `round_single_step_after_low_accept_rounds`
  - `round_single_step_low_accept_max_accepted_tokens`
- This new path is correctness-safe by construction on the maintained decoder path
  because it only changes round sizing and never changes verify/correction semantics.
- Real-model trace summary on the maintained SmolLM2 path:
  - artifact:
    - `outputs/analysis/round_trace_summary_latest.json`
  - observed speculative round histogram:
    - `accepted_count = 2`: `17` rounds
    - `accepted_count = 1`: `6` rounds
    - `accepted_count = 0`: `2` rounds
  - implication:
    - pure zero-accept cooldown is too sparse on the maintained prompt
    - a low-accept (`<= 1`) signal is materially more common
- Real-model low-accept gating result:
  - artifact:
    - `outputs/analysis/low_accept_compare_20260322_084815.json`
  - `low_accept_1x1` is clearly worse than base:
    - speculative wall-clock about `1.912 s -> 2.283 s`
    - target calls `26 -> 32`
    - draft calls `49 -> 53`
  - `low_accept_2x1` is also worse than base on this path:
    - speculative wall-clock about `1.912 s -> 2.157 s`
    - target/draft calls stayed effectively at base
  - current interpretation:
    - a more frequent conservative signal does not help if it re-inflates target
      verify cost faster than it saves draft work
- Installed `bitsandbytes 0.49.2` into the active `specdec` conda environment for
  direct draft quantization experiments.
- Quantized draft probe result:
  - artifact:
    - `outputs/analysis/quantization_probe_latest.json`
  - `bitsandbytes_8bit` draft loading works on this Windows machine in:
    - static cache + compile config
    - static cache + eager config
    - dynamic cache + eager config
- Important runtime finding:
  - the `quantization + compile` combination is not trustworthy on the maintained
    path because it emits repeated `skipping cudagraphs due to multiple devices`
    and empty CUDA graph warnings
  - repo hardening change:
    - `HFModelConfig` now rejects `compile_enabled=true` together with
      non-null `quantization`
- Real-model quantized benchmark result:
  - artifact:
    - `outputs/analysis/quantization_compare_20260322_085258.json`
  - baseline full-precision draft:
    - speculative wall-clock about `1.903 s`
  - `bitsandbytes_8bit + static eager`:
    - speculative wall-clock about `7.971 s`
  - `bitsandbytes_8bit + dynamic eager`:
    - speculative wall-clock about `8.012 s`
  - current interpretation:
    - on the current native-Windows HF-native stack, draft-side `bitsandbytes`
      quantization is strongly net-negative for wall-clock
    - a quantized checkpoint or quantized loading mode is not enough by itself;
      the serving/runtime kernel path matters more than parameter bit-width here

## 2026-03-22 ONNX Draft Spike
- Added an experimental `ONNXModelAdapter` and a reproducible CLI entrypoint:
  - `python -m specdec.cli onnx-draft-spike ...`
- Engineering scope of this spike:
  - draft-only ONNX adapter
  - keep the target path on the maintained HF SmolLM2-1.7B route
  - keep the speculative decoder core unchanged
- Environment finding:
  - `onnxruntime-gpu==1.22.0` can be installed into the `specdec` conda env
  - but on this Windows machine the user-site contamination issue still matters
  - when validating ONNX Runtime providers, use:
    - `python -s ...`
    - or `PYTHONNOUSERSITE=1`
  - otherwise the process may silently import the wrong user-site `onnxruntime`
- Confirmed ONNX model structure from `onnx-community/SmolLM2-135M-ONNX`:
  - model card states it is an ONNX conversion of `HuggingFaceTB/SmolLM2-135M`
  - the repo exposes multiple quantized ONNX graphs including:
    - `model_int8.onnx`
    - `model_uint8.onnx`
    - `model_bnb4.onnx`
- Session-shape finding:
  - `model_int8.onnx` accepts:
    - merged prompt input (`input_ids`, `attention_mask`, `position_ids`)
    - explicit `past_key_values.*`
  - therefore it can be wrapped by the existing `ModelSession` contract without
    changing the decoder core
- ORT provider spike result:
  - with clean env isolation, ONNX Runtime reports:
    - `CUDAExecutionProvider`
    - `CPUExecutionProvider`
  - however the naive CUDA-provider path is not yet attractive:
    - the first `Run()` call showed a very large warmup/initialization cost
    - this spike therefore prioritized `CPUExecutionProvider` first
- Draft microbenchmark result on the maintained prompt:
  - ONNX `model_int8.onnx` + CPU provider:
    - `start_session`: about `38.0 ms`
    - `append_token`: about `24.8 ms`
  - HF draft `HuggingFaceTB/SmolLM2-135M` + BF16 GPU:
    - `start_session`: about `340.3 ms`
    - `append_token`: about `29.2 ms`
  - interpretation:
    - a CPU ONNX quantized draft can be competitive on per-step draft latency
    - especially for prompt/session startup
- End-to-end real speculative result with ONNX `model_int8.onnx` draft on CPU:
  - target-only:
    - wall-clock about `1.731 s`
  - speculative:
    - wall-clock about `2.404 s`
    - `target_model_calls = 29`
    - `draft_model_calls = 78`
    - `acceptance_rate ≈ 0.6727`
  - correctness remained exact against target-only in greedy mode
- Follow-up ONNX graph comparison on CPU:
  - `model_int8.onnx`
    - `start_session ≈ 41.7 ms`
    - `append_token ≈ 24.7 ms`
  - `model_uint8.onnx`
    - `start_session ≈ 37.2 ms`
    - `append_token ≈ 23.4 ms`
  - `model_bnb4.onnx`
    - `start_session ≈ 23.5 ms`
    - `append_token ≈ 22.6 ms`
- End-to-end real speculative result with ONNX `model_bnb4.onnx` draft on CPU:
  - target-only:
    - wall-clock about `1.620 s`
  - speculative:
    - wall-clock about `2.762 s`
    - `target_model_calls = 31`
    - `draft_model_calls = 81`
    - `acceptance_rate ≈ 0.5833`
  - correctness remained exact against target-only in greedy mode
- Key interpretation:
  - a faster draft kernel is not sufficient by itself
  - the ONNX quantized draft graphs improved per-step draft runtime but degraded
    draft quality enough to lower acceptance and increase total draft/target work
  - on this maintained path:
    - `model_int8.onnx` is a better ONNX draft candidate than `model_bnb4.onnx`
      because it preserves acceptance better
    - but neither ONNX draft variant currently beats the maintained HF BF16 draft
      path end-to-end
- Most promising next ONNX-specific optimization:
  - add ORT I/O binding / device-resident KV handling before judging the CUDA path
  - the current naive ORT calls still pay host/device transfer overheads
    - pass
  - `pytest tests`
    - `68 passed`
- New artifacts:
  - profile, immediate activation:
    - `outputs/profiles/profile_20260322_064515.json`
  - profile, delayed activation:
    - `outputs/profiles/profile_20260322_064640.json`
  - benchmark, immediate activation:
    - `outputs/benchmarks/benchmark_20260322_064805.json`
  - benchmark, delayed activation:
    - `outputs/benchmarks/benchmark_20260322_064825.json`
- Profile comparison, `gamma=2`, `proposal_logit_gap_threshold=1.0`:
  - `start_step = 1`
    - wall time:
      - `1.761 s`
    - `draft_model_calls = 41`
    - `target_model_calls = 29`
    - `decoder.greedy_proposal_logit_gap`
      - `41 calls`
      - `20.1 ms`
    - `hf.session.append_token`
      - `13 calls`
      - `324.3 ms`
    - `hf.cudagraphs_decode.thin_forward`
      - `16 calls`
      - `392.1 ms`
  - `start_step = 2`
    - wall time:
      - `4.015 s`
    - `draft_model_calls = 49`
    - `target_model_calls = 26`
    - `decoder.greedy_proposal_logit_gap`
      - `24 calls`
      - `56.9 ms`
    - `hf.session.append_token`
      - `24 calls`
      - `1131.4 ms`
    - `hf.cudagraphs_decode.thin_forward`
      - `26 calls`
      - `1162.1 ms`
- Benchmark comparison, same maintained SmolLM2 path:
  - `start_step = 1`
    - target-only:
      - `1.689 s`
    - speculative:
      - `2.284 s`
    - `target_call_reduction_ratio = 54.69%`
    - correctness remained exact
  - `start_step = 2`
    - target-only:
      - `1.430 s`
    - speculative:
      - `1.791 s`
    - `target_call_reduction_ratio = 59.38%`
    - correctness remained exact
- Current interpretation:
  - Delaying the heuristic reduces how often the logit-gap signal is computed, but it
    also allows many more real draft decode steps to happen.
  - On this runtime, that draft-side cost is much larger than the signal cost we saved.
  - The profiled slowdown for `start_step = 2` is especially large because the
    profiling path adds synchronization and bookkeeping around many more small draft
    calls.
  - The benchmark signal is more trustworthy for real wall-clock:
    - `start_step = 2` looks directionally better than `start_step = 1`
    - but it is still slower than target-only
  - Therefore, "make the heuristic cheaper" is not the main remaining lever.
  - The main remaining lever is still reducing the runtime cost of draft decode itself,
    especially single-token append/forward work.
  alone.
- Practical consequence:
  - further meaningful speedups likely require either
    - a more decode-optimized runtime/backend
    - or additional structural reductions in draft-side forward work

## 2026-03-21 Greedy Logits Lifecycle Optimization
- The HF adapter was paying a real implementation tax by converting every next-token logits
  tensor to CPU `float64` immediately, even on the greedy path where speculative decoding
  only needed `argmax`.
- Implemented changes:
  - keep HF cached logits on the model device
  - delay CPU `float64` conversion until `Sampler.distribution_from_logits(...)`
  - cache the model input device instead of resolving it on every append
  - let benchmark/profile/correctness runs call speculative generation with
    `collect_traces=False`
- Verification:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `24 passed`
- New artifacts:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_194147.json`
  - `outputs/profiles/profile_20260321_194228.json`
- Draft microbenchmark improvement on `SmolLM2-135M`:
  - cached append improved from roughly `36-40 ms` to roughly `33-35 ms`
- Controlled shared-process sweep improvement:
  - `gamma=2`: `3.308 s -> 3.062 s`
  - `gamma=4`: `3.281 s -> 3.013 s`
- Updated interpretation:
  - this optimization helped materially, so the eager CPU logits conversion really was part
    of the wall-clock problem
  - however, the overall system is still dominated by draft-side forward latency on the
    current HF eager runtime
  - `gamma=4` currently looks slightly better than `gamma=2` in the cleaned-up benchmark

## 2026-03-21 Trace / Clone Lightening Pass
- Implemented a second low-risk runtime cleanup:
  - `collect_traces=False` now truly disables round-trace creation/mutation
  - removed the unused `distribution_shape` field from `ProposalStep`
  - reduced remaining HF cached-path `clone()` usage on append / append_tokens / rewind
- Verification:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `24 passed`
- Reliable new artifacts:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_195134.json`
  - `outputs/profiles/profile_20260321_195215.json`
- Discarded noisy parallel-run artifacts:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_194958.json`
  - `outputs/profiles/profile_20260321_194946.json`
- Full shared-process gamma sweep on the current code shows:
  - `gamma=2` is now the best wall-clock point again
  - `gamma=4` remains close but not better
  - `gamma>=5` is clearly worse because draft-side cost dominates
- Sequential profile comparison shows further improvement:
  - speculative wall time: `2.712 s -> 2.399 s`
  - `hf.session.append_token`: `2121.9 ms -> 1880.4 ms`
  - `hf.session.append_tokens`: `518.2 ms -> 453.8 ms`
- Updated interpretation:
  - these clone/trace reductions were worthwhile
  - the main remaining bottleneck is still draft-side eager cached decode latency
  - current best practical config remains `gamma=2`, so no config change is needed now

## 2026-03-21 HF StaticCache + torch.compile Spike
- Added an opt-in HF runtime experiment surface on each model config:
  - `cache_implementation: dynamic | static`
  - `max_cache_len`
  - `compile_enabled`
  - `compile_fullgraph`
  - `compile_dynamic`
  - `compile_backend`
  - `compile_mode`
- Added a draft-only spike config:
  - `configs/smollm2_pair_static_draft.example.yaml`
- Added guardrails:
  - `compile_enabled` now requires `cache_implementation: static`
  - benchmark/profile payloads now record draft/target cache and compile settings
  - the compile path now fails with a clear actionable error instead of exposing the raw
    backend exception
- Important cache-semantics finding:
  - HF `StaticCache` exposes a top-level `crop()` entrypoint
  - but its underlying `StaticLayer` does not support true rewind/crop semantics
  - therefore a `StaticCache` session must not be treated as rewindable inside the
    speculative decoder
  - the session capability check was tightened and a regression test now locks this in
- Environment finding:
  - on the current Windows `specdec` env, enabling `compile_enabled: true` fails at runtime
    with the wrapped message:
    - `Compiled Hugging Face forward failed. Disable compile_enabled or fix the local torch.compile/Triton setup`
  - this is consistent with the earlier direct spike failure caused by missing Triton support
- Isolated draft microbenchmark result on `HuggingFaceTB/SmolLM2-135M`:
  - dynamic cached single-token decode:
    - about `49.6 ms/token`
  - static cached single-token decode:
    - about `46.4 ms/token`
  - isolated speedup:
    - about `1.07x`
- But the end-to-end speculative benchmark went the opposite direction:
  - dynamic draft config artifact:
    - `outputs/benchmarks/benchmark_20260321_220606.json`
    - speculative wall time: `2.226 s`
    - speculative throughput: `28.76 tok/s`
    - speculative peak GPU memory: `3.461 GB`
  - static-draft spike artifact:
    - `outputs/benchmarks/benchmark_20260321_220736.json`
    - speculative wall time: `2.901 s`
    - speculative throughput: `22.07 tok/s`
    - speculative peak GPU memory: `4.006 GB`
  - correctness remained exact in both runs
- Static-draft profile artifact:
  - `outputs/profiles/profile_20260321_220839.json`
- Key profile reading for the static-draft spike:
  - `hf.forward_causal_lm`:
    - `105` calls
    - about `2705.7 ms`
  - `hf.session.append_token`:
    - `78` calls
    - about `2273.7 ms`
  - `hf.session.fork`:
    - `25` calls
    - about `71.5 ms`
- Updated interpretation:
  - the slowdown is not mainly explained by `fork()` / deepcopy overhead
  - on this stack, eager `StaticCache` append latency is itself worse than the current
    dynamic-cache path in the real speculative loop
  - therefore `StaticCache` alone is not a viable wall-clock win here
  - the only clearly promising next lever inside the HF-native path is making
    `torch.compile` actually available, or otherwise changing the decode runtime/kernel path

## 2026-03-21 HF Compile Usability Follow-Up
- Re-read the local `transformers 5.3.0` implementation and confirmed the key path:
  - `transformers.generation.configuration_utils.CompileConfig`
  - `transformers.modeling_utils.PreTrainedModel.get_compiled_call`
- Important source-level conclusion:
  - `get_compiled_call(...)` simply forwards `CompileConfig.to_dict()` into
    `torch.compile(self.__call__, ...)`
  - so any backend-specific incompatibility with `mode` is not absorbed by
    `transformers`; it leaks straight through
- Direct local runtime confirmation:
  - `backend='cudagraphs'` with `mode='reduce-overhead'` fails
  - `backend='cudagraphs'` with `mode=None` works
  - `backend='aot_eager'` works, but passing `mode='reduce-overhead'` only creates an
    "ignored extra kwargs" warning
- Project changes made:
  - `HFModelConfig.compile_mode` is now nullable
  - YAML loader now correctly reads `compile_mode: null`
  - HF adapter now only passes `compile_mode` through for `inductor`
  - `aot_eager` and `cudagraphs` are normalized to `mode=None`
  - the draft-only static example config now defaults to:
    - `compile_enabled: true`
    - `compile_backend: aot_eager`
    - `compile_mode: null`
- Verification:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `32 passed`
  - real adapter smoke succeeded for both:
    - `aot_eager`
    - `cudagraphs`
  - in both smoke runs:
    - `session._compiled_forward is True`
    - static-cache `append_token(...)` completed successfully
- New artifacts:
  - compiled draft small benchmark:
    - `outputs/benchmarks/benchmark_20260321_223608.json`
- Updated draft single-token microbenchmark on `HuggingFaceTB/SmolLM2-135M`
  using the same warmed session:
  - eager static:
    - about `30.02 ms/token`
  - `aot_eager` static:
    - about `33.64 ms/token`
  - `cudagraphs` static:
    - about `44.12 ms/token`
- End-to-end compiled draft benchmark summary:
  - target-only:
    - `1.2127 s`
  - speculative:
    - `2.7697 s`
  - speedup vs target-only:
    - `0.4378x`
  - target-call reduction:
    - `59.38%`
- Updated interpretation:
  - the HF-native compiled static draft path is now **usable**
  - but on the current Windows + PyTorch 2.10 + HF stack, it is not yet a speed win
  - this points away from "compile was simply unavailable" and toward a harder runtime
    question:
    - the available non-inductor backends are functionally usable here, but not the
      decode kernel win we need

## 2026-03-21 Cudagraphs Step-Begin Follow-up
- The first `cudagraphs` benchmark was misleadingly bad because the runtime was not
  marking per-step boundaries for the compiled decode loop.
- Added a small HF-native runtime glue layer:
  - when the compiled backend is `cudagraphs`, call
    `torch.compiler.cudagraph_mark_step_begin()` before each compiled forward
- Also extended run/benchmark/profile payloads so they now record:
  - `draft_compile_backend`
  - `draft_compile_mode`
  - `target_compile_backend`
  - `target_compile_mode`
- Added a dedicated reusable config:
  - `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
- Verification:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `33 passed`
- New benchmark artifacts:
  - dynamic draft reference:
    - `outputs/benchmarks/benchmark_20260321_223617.json`
  - compiled `aot_eager` draft:
    - `outputs/benchmarks/benchmark_20260321_223654.json`
  - compiled `cudagraphs` draft after step-begin fix:
    - `outputs/benchmarks/benchmark_20260321_224322.json`
- New profile artifacts:
  - dynamic draft:
    - `outputs/profiles/profile_20260321_224009.json`
  - compiled `aot_eager` draft:
    - `outputs/profiles/profile_20260321_224041.json`
  - compiled `cudagraphs` draft after step-begin fix:
    - `outputs/profiles/profile_20260321_224412.json`
- Directional benchmark comparison on the same prompt / decode settings:
  - dynamic speculative:
    - `3.3514 s`
  - compiled `aot_eager` speculative:
    - `3.5807 s`
  - compiled `cudagraphs` speculative:
    - `2.4827 s`
  - correctness stayed exact:
    - `token_ids_match = true`
- Key profile comparison:
  - dynamic speculative:
    - `wall_time_sec`: `3.4217`
    - `hf.forward_causal_lm`: `3381.8 ms`
    - `hf.session.append_token`: `2722.8 ms`
    - `decoder.propose`: `1866.6 ms`
  - compiled `aot_eager` speculative:
    - `wall_time_sec`: `3.1284`
    - `hf.forward_causal_lm`: `2992.8 ms`
    - `hf.session.append_token`: `2512.7 ms`
    - `decoder.propose`: `1658.1 ms`
  - compiled `cudagraphs` speculative:
    - `wall_time_sec`: `2.5477`
    - `hf.forward_causal_lm`: `2416.5 ms`
    - `hf.session.append_token`: `1917.6 ms`
    - `decoder.propose`: `1290.2 ms`
- Updated interpretation:
  - compile usability is no longer the blocker
  - `cudagraphs` plus explicit step-boundary marking is now the best HF-native compiled
    draft backend tested on this machine
  - however, even this improved path is still slower than target-only within the same
    benchmark artifact:
    - target-only: `1.5771 s`
    - speculative with compiled `cudagraphs` draft: `2.4827 s`
  - so the remaining work is now about deeper decode efficiency, not basic compile
    bring-up

## 2026-03-21 Inductor + Triton Spike
- Goal of this spike:
  - test whether the project can move from the currently working HF-native compiled
    `cudagraphs` path onto a real `inductor` path for draft static decode
- Local environment facts in the conda `specdec` env:
  - Python: `3.11.15`
  - `torch`: `2.10.0+cu128`
  - CUDA wheel: `12.8`
  - `torch.compiler.list_backends()`:
    - `['cudagraphs', 'inductor', 'openxla', 'tvm']`
  - importing `triton` fails:
    - `ModuleNotFoundError: No module named 'triton'`
  - `pip show` confirms:
    - `torch` is installed
    - `triton` is not installed
    - `pytorch-triton` is not installed
- Minimal local runtime result:
  - `torch.compile(..., backend='inductor')` fails immediately with
    `TritonMissing`
  - this is independent of `mode`:
    - default mode: fail
    - `mode='reduce-overhead'`: fail
    - `mode=None`: fail
- Local source confirmation from PyTorch:
  - `torch/_inductor/scheduler.py` checks `has_triton()` before constructing the GPU
    backend
  - on GPU devices, lack of Triton raises `TritonMissing`
  - `torch/_inductor/exc.py` defines the exact user-facing error:
    - `Cannot find a working triton installation. Either the package is not installed
      or it is too old.`
- Package availability checks on the current native Windows platform:
  - `pip index versions triton`:
    - no matching distribution
  - `pip install --dry-run triton`:
    - no matching distribution
  - `pip install --dry-run pytorch-triton --index-url https://download.pytorch.org/whl/cu128`:
    - no matching distribution
  - `pip install --dry-run pytorch-triton --index-url https://download.pytorch.org/whl/nightly/cu128`:
    - no matching distribution
- Project-level smoke result:
  - real `HFModelAdapter` with:
    - `cache_implementation='static'`
    - `compile_enabled=True`
    - `compile_backend='inductor'`
  - fails on the first compiled draft append with the project wrapper:
    - `Compiled Hugging Face forward failed. Disable compile_enabled or fix the local torch.compile/Triton setup for this environment.`
- Official-source conclusion:
  - PyTorch documents GPU Inductor as Triton-based
  - official Triton support is Linux
  - PyTorch release notes only advertise Windows `TorchInductor CPU` as a prototype,
    not Windows CUDA Inductor
  - therefore, native `Windows + CUDA + inductor` is not currently an officially
    supported path for this project
- Practical engineering conclusion for this repository:
  - on the current machine, `inductor + Triton` should be treated as blocked on native
    Windows
  - the best viable HF-native compiled route remains:
    - `cudagraphs`
  - if we want a true official `inductor` spike next, it should happen under:
    - Linux / WSL2
- Key official references used:
  - PyTorch 2.x overview:
    - https://docs.pytorch.org/get-started/pytorch-2.0/
  - PyTorch release notes:
    - https://github.com/pytorch/pytorch/releases
  - official PyTorch Windows / upstream Triton issue:
    - https://github.com/pytorch/pytorch/issues/122094
  - Triton official README / compatibility:
    - https://github.com/triton-lang/triton

## 2026-03-21 Post-Inductor Native Windows Direction
- Looked at PyTorch issue:
  - https://github.com/pytorch/pytorch/issues/163801
- Why it is not the main lever for the current machine:
  - the issue is about Triton wheel / bundled `ptxas` behavior on newer CUDA 13 style
    environments and Linux-side Triton packaging concerns
  - our current native Windows blocker is earlier and more basic:
    - no official native Windows Triton path is available
    - local `inductor` fails before that wheel-packaging class of problem matters
- Therefore the practical native-Windows optimization line remains:
  - continue with `cudagraphs`

## 2026-03-21 Cudagraphs Follow-up Sweep
- Ran a shared-process gamma sweep on the compiled `cudagraphs` draft config:
  - artifact:
    - `outputs/benchmarks/benchmark_gamma_sweep_20260321_230514.json`
- Results:
  - target-only:
    - `1.6301 s`
  - speculative `gamma=1`:
    - `2.4539 s`
  - speculative `gamma=2`:
    - `2.4881 s`
  - speculative `gamma=3`:
    - `2.5738 s`
  - speculative `gamma=4`:
    - `2.6167 s`
  - speculative `gamma=5`:
    - `3.1795 s`
  - speculative `gamma=6`:
    - `3.2418 s`
  - correctness stayed exact for every tested gamma:
    - `token_ids_match = true`
- Updated interpretation:
  - after the draft path became materially faster under `cudagraphs`, the best gamma did
    not move upward
  - on this stack, the new best point is actually the smallest tested useful gamma:
    - `gamma = 1`
  - larger gamma still cuts target calls, but the extra draft work dominates earlier

## 2026-03-21 Cudagraphs Config-Knob Sweep
- Tested low-risk draft-side config variants under the `gamma=1` compiled `cudagraphs`
  setup:
  - baseline BF16:
    - `outputs/benchmarks/benchmark_20260321_230609.json`
  - draft FP16:
    - `outputs/benchmarks/benchmark_20260321_230634.json`
  - `compile_dynamic = false`:
    - `outputs/benchmarks/benchmark_20260321_230659.json`
  - `compile_fullgraph = true`:
    - `outputs/benchmarks/benchmark_20260321_230718.json`
- Directional result:
  - all four variants stayed tightly clustered around:
    - `2.44 s - 2.47 s`
  - none produced a clear wall-clock win over the baseline
- Interpretation:
  - the next useful gains are unlikely to come from simple compile knob tuning alone

## 2026-03-21 Batched Draft Replay After Rejection
- Implemented a decoder optimization:
  - for non-rewindable draft sessions, rejection recovery now replays
    `accepted + correction` via one `append_tokens(...)` call
    instead of one `append_token(...)` per replayed token
- Added a toy regression test that locks in the lower draft-call accounting on that path.
- Verification:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `34 passed`
- New artifacts:
  - benchmark:
    - `outputs/benchmarks/benchmark_20260321_231032.json`
  - profile:
    - `outputs/profiles/profile_20260321_231118.json`
- What changed structurally on the real `cudagraphs` `gamma=1` path:
  - `hf.session.append_token`:
    - `63 calls`
    - `1524.7 ms`
  - `hf.session.append_tokens`:
    - `41 calls`
    - `776.5 ms`
  - `decoder.advance_draft_after_rejection`:
    - `143.1 ms`
- Interpretation:
  - this is a real structural cleanup and it reduces rejection-path single-token replay
- but it does not materially change end-to-end wall-clock on its own
- the remaining dominant cost is still draft-side forward execution itself, not a large
  hidden Python bookkeeping tax

## 2026-03-22 Manual CUDA Graph Runner Spike
- Added an experimental HF-native backend:
  - `compile_backend: manual_cuda_graph`
- Scope of this backend:
  - draft-side only
  - single-token append only
  - CUDA only
  - `StaticCache` only
  - currently intended for the SmolLM2 draft path, not as a general Hugging Face
    compiled-forward replacement
- The first implementation-level correctness result is positive:
  - direct CUDA probes on the SmolLM2 static-cache single-token append path matched eager
    outputs exactly
  - a real-model `run-config` smoke with
    `configs/smollm2_pair_static_draft_manual_cuda_graph.example.yaml`
    completed successfully
- Important engineering findings from the spike:
  - graph state must be bound to a specific `StaticCache` object
  - replay must return fresh logits storage
    because the captured graph reuses the same output buffer
  - the backend should stay narrowly scoped to fresh full-attention static-cache
    single-token append semantics
- Two lifecycle bugs were found and fixed in the manual runner:
  - the cached runner initially held a strong reference to `past_key_values`
  - it also held the full captured `outputs` object, which indirectly retained
    `past_key_values`
  - after replacing those references with only the captured logits tensor, the
    `WeakKeyDictionary` state table drops back to `0` entries after generation
- Reliable direct-Python measurement on the current machine:
  - calling `benchmark_transformers_config(...)` directly with the manual config gives:
    - `target_only_wall_time_sec ~= 2.221`
    - `speculative_wall_time_sec ~= 5.654`
    - `target_model_calls = 36`
  - the same direct benchmark entrypoint on the current mainline
    `configs/smollm2_pair_static_draft_cudagraphs.example.yaml` gives:
    - `target_only_wall_time_sec ~= 1.529`
    - `speculative_wall_time_sec ~= 2.436`
    - `target_model_calls = 26`
- a direct `decoder.generate(...)` measurement on the same config gives:
  - `wall_time_sec ~= 4.58 - 4.90`
- Important measurement caveat:
  - the `specdec.exe benchmark-config` CLI path produced obviously distorted
    speculative timings in the hundreds of seconds on this native Windows setup
  - this distortion was not reproduced when calling
    `benchmark_transformers_config(...)` directly inside Python
  - until that CLI-only discrepancy is explained, the reliable measurement path for
    this spike is the direct Python benchmark function, not the console entrypoint
- Final cleanup decision:
  - the `manual_cuda_graph` backend has now been removed from the codebase
  - the example config and test coverage for it were also deleted
  - the generic
    `torch.compile(..., backend='cudagraphs') + cudagraph_mark_step_begin()`
    path remains the main validated HF-native route
- Why this cleanup was made:
  - even after the lifecycle fixes, the manual runner stayed slower than the current
    best generic `cudagraphs` path on this machine
  - it had a much narrower safety envelope and a higher maintenance cost
  - keeping it in-tree no longer looked justified by the measured upside

## 2026-03-22 Current Cudagraphs Hotspot Read-Back
- Re-profiled the current maintained mainline:
  - `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
  - direct Python profile artifact:
    - `outputs/profiles/profile_20260322_002755.json`
- Current speculative profile summary on this path:
  - `wall_time_sec ~= 2.475`
  - `target_model_calls = 26`
  - `draft_model_calls = 74`
  - `hf.forward_causal_lm ~= 94.7%` of wall time
  - `hf.session.append_token ~= 1.637 s`
  - `hf.session.append_tokens ~= 0.683 s`
  - `hf.session.fork ~= 0.075 s`
- A fresh prefix-length microbenchmark on the same maintained path showed:
  - steady-state draft compiled single-token append is almost flat from prefix
    length `16 -> 128`
  - draft append sits around `24 - 25 ms`
  - target-only exact/full-forward next-token logits on the same prompt lengths sit
    around `16 - 17.5 ms`
- Updated interpretation:
  - the current bottleneck is not mainly prefix-length scaling or `fork()` growth
  - the dominant remaining issue is that the draft-side single-token decode kernel
    path still has a high fixed cost on this HF-native stack
  - the next useful optimization work should therefore focus on reducing draft
    single-step decode overhead itself before chasing more cache-copy micro-optimizations

## 2026-03-22 Thin Cudagraphs Decode-Step Wrapper Spike
- Implemented a narrower optimization inside the existing maintained `cudagraphs`
  backend instead of adding a new backend string:
  - for eligible draft single-token static-cache appends, use a thinner compiled
    `model.forward(...)` decode-step callable
  - otherwise fall back to the existing generic
    `model.get_compiled_call(...)(__call__)` path
- Safety posture:
  - no new user-facing backend option was added
  - the thin path is optimization-only
  - if the thin compiled callable fails at runtime, the wrapper disables that path
    and falls back to the already validated generic `cudagraphs` path
- Added regression coverage for:
  - thin-path dispatch
  - generic fallback when the thin path fails
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `36 passed`
- Real artifacts after the change:
  - benchmark:
    - `outputs/benchmarks/benchmark_20260322_004850.json`
  - profile:
    - `outputs/profiles/profile_20260322_004959.json`
- Measured effect on the maintained `cudagraphs` config:
  - before direct Python benchmark:
    - `speculative_wall_time_sec ~= 2.436`
  - after thin wrapper:
    - `speculative_wall_time_sec ~= 2.419`
  - before direct profile:
    - `wall_time_sec ~= 2.475`
    - `hf.session.append_token ~= 1.637 s`
    - `hf.session.append_tokens ~= 0.683 s`
  - after direct profile:
    - `wall_time_sec ~= 2.438`
    - `hf.session.append_token ~= 1.606 s`
    - `hf.session.append_tokens ~= 0.658 s`
- Updated interpretation:
  - this thinner decode-step path does appear directionally better
  - but the gain is still modest, roughly in the low single-digit percent range
  - the draft single-token fixed cost remains the dominant remaining bottleneck

## 2026-03-22 Phase-Level HF Append Profiling
- Added finer-grained profiling inside the maintained HF adapter path:
  - `append_token(...)` now exposes prepare / cache-position / forward / commit phases
  - `append_tokens(...)` now exposes normalize / prepare / cache-position /
    forward / materialize-logits / commit phases
  - `forward_causal_lm(...)` now exposes `build_kwargs` and `model_call`
  - the maintained `cudagraphs` draft path now exposes thin-vs-generic dispatch
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `36 passed`
- Reliable artifact:
  - `outputs/profiles/profile_20260322_010253.json`
- Direct findings from that profile:
  - speculative wall time: `~2.495 s`
  - `hf.cudagraphs_decode.thin_forward`:
    - `66` calls
    - `~1.619 s` total
    - `~24.53 ms` per call
  - `hf.cudagraphs_decode.generic_forward`:
    - `7` calls
    - `~0.207 s` total
    - `~29.50 ms` per call
  - `hf.session.append_token`:
    - total `~1.651 s`
    - of which `forward ~= 1.634 s`
    - while `prepare + cache_position + commit ~= 14.4 ms` combined
  - `hf.session.append_tokens`:
    - total `~0.677 s`
    - of which `forward ~= 0.670 s`
    - while `prepare + cache_position + materialize_logits + commit ~= 5.9 ms`
      combined
  - `hf.forward_causal_lm.build_kwargs` is negligible:
    - `~0.24 ms` total across all `100` calls
- Strong new conclusion:
  - the remaining wall-clock problem is not mainly Python-side glue
  - it is mainly the draft single-token compiled decode path itself
- Additional inference from nested self-time:
  - `hf.forward_causal_lm.model_call` self time is `~0.522 s`
  - because compiled draft calls contribute nested child blocks there, that self-time
    is primarily the remaining un-nested target-side / bootstrap model-call work
  - this is an inference from the nesting structure, not a separately isolated
    target-only measurement

## 2026-03-22 Loop-Free Draft Decode Runtime Probe
- Added a new runtime microbenchmark probe path:
  - `specdec probe-runtime-config`
  - artifact family:
    - `outputs/probes/decode_runtime_probe_*.json`
- Goal of this probe:
  - isolate fixed-prefix draft single-token decode cost from speculative loop control
    flow
  - compare eager vs compiled cached single-token runtime directly
  - check whether `forward_causal_lm(...)` still adds meaningful overhead
- Important engineering issue found on the first implementation:
  - retaining direct compiled-forward GPU outputs during the timed loop caused
    cudagraph pool-accounting / lifecycle errors
  - the probe was fixed by separating timing from validation, moving validation
    logits to CPU immediately, and wrapping the direct compiled-forward call in
    `torch.inference_mode()`
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `40 passed`
- Reliable artifact:
  - `outputs/probes/decode_runtime_probe_20260322_012808.json`
- Reliable draft-side measurements on
  `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`:
  - `session_fork ~= 5.10 ms`
  - `session_append_token_from_fork ~= 33.57 ms`
  - `forward_causal_lm_cached_single_token_eager ~= 46.85 ms`
  - `forward_causal_lm_cached_single_token_compiled ~= 26.46 ms`
  - `compiled_forward_cached_single_token_direct ~= 26.92 ms`
  - all validation samples matched the reference path exactly:
    - max abs diff `0.0`
    - top-1 match `4/4`
- Strong new conclusion:
  - compile is materially helping on this path:
    - eager vs compiled cached single-token forward gap is about `20.4 ms`
  - `forward_causal_lm(...)` is not the remaining problem:
    - compiled wrapper vs direct compiled-forward gap is only about `0.47 ms`
  - therefore most of the remaining `~26 - 27 ms` draft single-token cost is already
    inside the compiled runtime path itself

## 2026-03-22 Deferred Final Proposal Append
- Implemented a workflow-level draft optimization in
  `SpeculativeDecoder._propose(...)`:
  - the last proposed draft token is no longer appended immediately
  - that append is only materialized later if the whole proposal chunk is accepted
    and generation continues
  - the proposal loop now also stops immediately when the draft proposes EOS
- Why this is safe:
  - on rejected rounds, the final proposed token is never committed, so its append
    was wasted work
  - on fully accepted rounds that keep going, the append is still performed later
  - on budget-tail or EOS-ending rounds, that final append is unnecessary entirely
- Added regression coverage for:
  - skipping the unnecessary trailing draft append at the generation budget tail
  - stopping proposal immediately when the draft proposes EOS
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `42 passed`
- Reliable artifacts:
  - benchmark:
    - `outputs/benchmarks/benchmark_20260322_014239.json`
  - profile:
    - `outputs/profiles/profile_20260322_014257.json`
- Direct measured effect:
  - `draft_model_calls` dropped:
    - `74 -> 66`
  - `hf.session.append_token` call count dropped:
    - `66 -> 58`
  - `hf.session.append_token` total profile time dropped:
    - `~1.606 s -> ~1.530 s`
  - `hf.cudagraphs_decode.thin_forward` total profile time dropped:
    - `~1.619 s -> ~1.499 s`
- Important caveat:
  - the end-to-end benchmark batch for this round was taken under a slower machine
    state overall
  - the same batch also had a slower `target-only` baseline than earlier reference
    runs
  - so the cleanest trustworthy conclusion is the drop in draft work and draft hotspot
    time, not a strong wall-clock claim yet

## 2026-03-22 Batched Greedy Draft Catch-Up Mainline
- Continued the same optimization line on the greedy cached-batched mainline:
  - the last proposal-token append stays deferred
  - when an all-accepted round continues, draft catch-up now uses one batched
    `append_tokens([last_proposed, extra])`
  - when the emitted extra token already ends generation, draft catch-up is skipped
    entirely
- Added regression tests covering:
  - budget-tail skip of draft catch-up
  - proposal stop on draft EOS
  - one-call batched draft catch-up on continuing all-accepted rounds
  - zero catch-up when the extra token fills the remaining budget
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `45 passed`
- Reliable artifacts:
  - benchmark:
    - `outputs/benchmarks/benchmark_20260322_020033.json`
  - profile:
    - `outputs/profiles/profile_20260322_020048.json`
- Fresh direct benchmark result on the maintained SmolLM2 `cudagraphs` config:
  - `target_only ~= 1.963 s`
  - `speculative ~= 1.854 s`
  - correctness still holds:
    - token ids match
    - generated text match
    - full text match
  - `draft_model_calls ~= 49`
  - `target_model_calls = 26`
- Fresh direct profile result:
  - `hf.session.append_token`:
    - `24` calls
    - `~0.614 s`
  - `hf.cudagraphs_decode.thin_forward`:
    - `24` calls
    - `~0.606 s`
  - `hf.session.append_tokens`:
    - `49` calls
    - `~1.155 s`
- Strong new conclusion:
  - the optimization strategy is now visibly working end-to-end on at least one clean
    maintained-mainline benchmark batch
  - the draft hotspot has shifted:
    - much less work remains in draft single-token decode
    - more of the remaining draft cost now sits in batched draft append work

## 2026-03-22 Draft Single-Token Runtime Probe
- Used the existing runtime probe path to isolate the fixed-prefix draft single-token
  decode path below the speculative control loop.
- Also hardened that probe so it remains trustworthy on the maintained
  `cudagraphs` path:
  - direct compiled-forward validation now runs inside `torch.inference_mode()`
  - direct compiled validation outputs are collected separately from the timed loop
    to avoid holding graph-pool tensors alive across many timed iterations
  - runtime probe JSON/CLI output now records the actual validation sample count
    instead of implying it always equals `measure_iterations`
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `40 passed`
- Reliable artifacts:
  - main runtime probe:
    - `outputs/probes/decode_runtime_probe_20260322_012510.json`
  - short confirmation rerun after the sample-count display fix:
    - `outputs/probes/decode_runtime_probe_20260322_012706.json`
- Key direct measurements from the main runtime probe:
  - `session_fork ~= 5.675 ms`
  - `session_append_token_from_fork ~= 32.611 ms`
  - implied fixed-prefix append cost after subtracting fork:
    - `~26.936 ms`
  - `forward_causal_lm_cached_single_token_eager ~= 43.539 ms`
  - `forward_causal_lm_cached_single_token_compiled ~= 26.344 ms`
  - `compiled_forward_cached_single_token_direct ~= 26.384 ms`
  - direct compiled vs compiled-through-`forward_causal_lm(...)` delta:
    - only `~0.040 ms`
- All decode kernels matched the realistic reference append exactly on this run:
  - max abs diff vs reference:
    - `0.0`
  - argmax match ratio:
    - `1.0`
- Strong new conclusion:
  - the remaining draft single-token hotspot is not hiding inside
    `forward_causal_lm(...)`
  - it is not meaningfully reduced further by bypassing `forward_causal_lm(...)`
    and calling the compiled wrapper directly
  - after subtracting fork cost, realistic fixed-prefix `append_token(...)`
    and direct compiled cached forward are already nearly the same bucket

## 2026-03-22 Batched Runtime Probe
- Extended `specdec probe-runtime-config` so the maintained runtime probe now also
  measures multi-token chunk kernels, not just single-token decode.
- New multi-token probe coverage includes:
  - `session_append_token_sequence_from_fork`
  - `session_append_tokens_from_fork`
  - `forward_causal_lm_cached_multi_token_eager`
  - `forward_causal_lm_cached_multi_token_compiled`
  - `compiled_forward_cached_multi_token_direct`
- Probe output now records:
  - `comparison_position_count_vs_reference`
  - so multi-token top-1 match is interpreted over token positions, not only over
    validation samples
- Two real probe bugs were found and fixed while adding the batched path:
  - the first multi-token reference tensor was still on GPU while validation outputs
    had already been moved to CPU
  - sequential single-token validation was retaining graph-pooled output references
    across repeated compiled decode steps, so later steps overwrote earlier validation
    rows
- Resolution for the second issue:
  - keep timed measurement unchanged
  - but during validation, materialize each per-step single-token row immediately
    before moving on to the next compiled decode step
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `46 passed`
- Reliable artifact:
  - `outputs/probes/decode_runtime_probe_20260322_022224.json`
- Key draft-side measurements at:
  - `prefix_token_count = 16`
  - `chunk_token_count = 4`
  - `warmup_iterations = 6`
  - `measure_iterations = 24`
- Direct results:
  - `session_fork ~= 5.54 ms`
  - `session_append_token_from_fork ~= 33.93 ms`
  - `session_append_token_sequence_from_fork ~= 115.12 ms`
  - `session_append_tokens_from_fork ~= 34.36 ms`
  - `forward_causal_lm_cached_multi_token_eager ~= 49.31 ms`
  - `forward_causal_lm_cached_multi_token_compiled ~= 27.34 ms`
  - `compiled_forward_cached_multi_token_direct ~= 27.15 ms`
- Correctness read-back:
  - the sequential four-step single-token path does not match the batched path exactly
    numerically:
    - max abs diff `~= 0.5`
  - but on this maintained SmolLM2 greedy path, row-wise top-1 still matched:
    - `16/16`
  - the batched session path and direct multi-token cached forward paths matched the
    batched reference exactly:
    - max abs diff `= 0.0`
    - top-1 match `= 16/16`
- Strong new conclusion:
  - one four-token `append_tokens(...)` call is almost as cheap as one single-token
    `append_token(...)` call from a fresh fork on this runtime:
    - `34.36 ms` vs `33.93 ms`
  - and it is dramatically cheaper than four sequential single-token draft appends:
    - `34.36 ms` vs `115.12 ms`
  - therefore the remaining `hf.session.append_tokens` hotspot is not evidence that
    batched draft work is intrinsically bad
  - instead, batched work is already the efficient shape on this stack, and the next
    questions become:
    - how often we invoke it
    - which caller categories invoke it most
    - and whether some of those invocations can be reduced or reshaped

## 2026-03-22 Caller-Split Batched Append Profile
- Added caller-level profile blocks around the three main batched append call sites in
  `SpeculativeDecoder`:
  - `decoder.target_cached_batched_verify_call`
  - `decoder.draft_all_accepted_catchup_batched_call`
  - `decoder.draft_rejection_replay_batched_call`
- Why this was added:
  - `hf.session.append_tokens` had become the main aggregate hotspot
  - but we still needed to know how much of that time belonged to:
    - target verify
    - draft all-accepted catch-up
    - rejection replay
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `46 passed`
- Reliable artifact:
  - `outputs/profiles/profile_20260322_022451.json`
- Key speculative profile results on the maintained config:
  - total wall time:
    - `~2.692 s`
  - `hf.session.append_tokens`:
    - `49` calls
    - `~1.737 s`
  - split by caller:
    - `decoder.target_cached_batched_verify_call`
      - `25` calls
      - `~0.999 s`
    - `decoder.draft_all_accepted_catchup_batched_call`
      - `17` calls
      - `~0.472 s`
    - `decoder.draft_rejection_replay_batched_call`
      - `7` calls
      - `~0.266 s`
- Interpretation:
  - the largest batched bucket is now target cached-batched verify
  - the second-largest batched bucket is all-accepted draft catch-up
  - rejection replay still matters, but it is now clearly the smallest of the three
    batched categories
- Updated optimization reading:
  - we should not spend the next round shaving `append_tokens(...)` Python glue
  - the better next levers are:
    - reduce target verify invocations or the average chunk shape it verifies
    - reduce how often all-accepted rounds need an explicit draft catch-up
    - continue to keep work in the batched/compiled shape whenever possible

## 2026-03-22 General Optimization Directions Snapshot
- A parallel subagent review was used to step back from the immediate SmolLM2 hotspot
  and list the most general optimization levers that still look promising on the
  HF-native speculative path.
- The most relevant categories, in rough priority order, are:
  1. Reduce total draft work adaptively
     - not just `target_model_calls`
     - especially proposal length / early-stop policy under fixed correctness semantics
  2. Keep execution on stable batched / compiled kernel shapes
     - avoid switching back to less favorable cached-append or rebuild paths across rounds
  3. Continue specialized work on the hottest draft single-token decode path
     - because speculative success still depends heavily on fixed per-step draft latency
  4. Revisit session / cache ownership design at a structural level
     - e.g. lower-cost fork / rewind / branch-state management
     - especially if longer prompts or larger models become a bigger focus
  5. Keep more logits / verify work on-device when semantics allow
     - with greedy and sampling treated as separate safety envelopes
  6. Evaluate draft models not only by size but by acceptance quality versus target
     - because “smaller draft” and “better speculative speedup” are not equivalent
  7. Treat probes / benchmark methodology / capability discovery as part of the
     optimization surface itself
     - because this code path is highly sensitive to backend- and model-specific behavior
- Practical implication for the current maintained mainline:
  - the strongest near-term directions are still:
    - reduce total draft-side work
    - keep work in stable batched/compiled shapes
    - and only then consider heavier cache-architecture changes

## 2026-03-22 Adaptive Gamma Experiment And Multi-Token Runtime Hardening
- Added opt-in adaptive gamma controls to `DecodeConfig`:
  - `adaptive_gamma_min`
  - `adaptive_gamma_max`
- Current semantics:
  - `gamma` remains the initial proposal length
  - if adaptive bounds are set, the greedy speculative loop:
    - increases proposal length by `+1` after an all-accepted continuing round
    - resets the next round length to `accepted_count + 1` after a rejection
    - always keeps that length inside `[adaptive_gamma_min, adaptive_gamma_max]`
- Verification:
  - `ruff check src tests` passed
  - `pytest` passed with `52 passed`
- Toy-path result:
  - on a longer deterministic all-accepted toy path, adaptive gamma does reduce
    target rounds while preserving exact output
- Important runtime issue found while testing adaptive gamma on the real SmolLM2 path:
  - the maintained `cudagraphs` generic multi-token compiled wrapper was not robust to
    varying batched token counts
  - under adaptive gamma, switching chunk lengths such as `2 -> 3` could raise a
    cudagraph input-copy shape mismatch
- Engineering resolution:
  - kept the existing single-token thin `cudagraphs` path
  - added a new per-token-count multi-token thin `cudagraphs` path that is built lazily
    and cached by `token_count`
  - added an eager fallback if both:
    - the specialized multi-token path fails
    - and the generic compiled wrapper also fails
- New coverage was added for:
  - multi-token thin-path dispatch
  - multi-token fallback to eager on generic-wrapper failure
- Shared-model adaptive-gamma comparison on the maintained SmolLM2 path gave:
  - `target_only`
    - `~1.754 s`
  - fixed `gamma=2`
    - `~2.043 s`
    - `target_calls = 26`
    - `draft_calls = 49`
  - adaptive `gamma=2`, bounds `[1, 3]`
    - `~2.210 s`
    - `target_calls = 25`
    - `draft_calls = 56`
  - adaptive `gamma=2`, bounds `[1, 4]`
    - `~2.116 s`
    - `target_calls = 18`
    - `draft_calls = 58`
  - adaptive `gamma=1`, bounds `[1, 4]`
    - `~2.066 s`
    - `target_calls = 18`
    - `draft_calls = 57`
- Strong read-back:
  - adaptive gamma *does* reduce target verify frequency materially
  - but on the current HF-native SmolLM2 stack, the extra draft work more than offsets
    that savings
  - so adaptive gamma should stay:
    - opt-in
    - experimental
    - not the default maintained setting
- The runtime hardening itself is still worth keeping.
- Fresh fixed-mainline benchmark artifact after the multi-token runtime change:
  - `outputs/benchmarks/benchmark_20260322_024654.json`
- Fresh fixed-mainline profile artifact:
  - `outputs/profiles/profile_20260322_024824.json`
- Current fixed-mainline benchmark result:
  - `target_only ~= 1.813 s`
  - `speculative ~= 2.095 s`
  - correctness still exact
- Fresh profile signal:
  - `hf.cudagraphs_decode.multi_token_forward`
    - `24` calls
    - `~677 ms`
  - `hf.cudagraphs_decode.thin_forward`
    - `24` calls
    - `~621 ms`
  - `hf.forward_causal_lm.model_call`
    - `27` calls
    - `~649 ms`
  - total speculative profile wall time:
    - `~2.132 s`
- Interpretation of that profile:
  - the old draft batched `generic_forward` bucket has effectively been replaced by the
    new specialized multi-token thin path
  - this is a meaningful runtime improvement on the fixed mainline
  - but it still has not been enough to make speculative beat target-only reliably on
    the current machine/runtime state

## Session: 2026-03-22 Target Cached-Batched Verify Runtime Follow-Up

- Goal of this round:
  - prioritize reducing the single-call runtime of
    `decoder.target_cached_batched_verify_call`
- First, the target backend options were compared directly with the target-only
  runtime probe on the maintained SmolLM2 setup.
- Reliable probe artifacts:
  - `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032834.json`
  - `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032846.json`
  - `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032927.json`
- Probe result at fixed prefix length `16`, cached chunk length `4`:
  - target `dynamic`
    - `session_append_tokens_from_fork ~= 28.72 ms`
  - target `static` eager
    - `session_append_tokens_from_fork ~= 39.92 ms`
    - `forward_causal_lm_cached_multi_token_eager ~= 33.46 ms`
  - target `static + compile(cudagraphs)`
    - `session_append_tokens_from_fork ~= 60.07 ms`
    - `forward_causal_lm_cached_multi_token_compiled ~= 53.73 ms`
    - `compiled_forward_cached_multi_token_direct ~= 52.94 ms`
- Strong conclusion from that comparison:
  - on the current HF-native SmolLM2 stack, the maintained dynamic target path is
    still the best simple target-verify backend
  - promoting the target to `static + compile(cudagraphs)` is currently a regression,
    not an optimization
- Additional runtime inspection:
  - the loaded target model is already on `config._attn_implementation = "sdpa"`
  - so there is no hidden easy win from switching the current SmolLM2 path onto SDPA;
    it is already there
- A lower-intrusion optimization spike then tested multi-token `logits_to_keep` on the
  target eager path.
- Ad-hoc direct target-model cached forward measurement on a fixed `4`-token chunk:
  - `logits_to_keep = None`
    - `~29.56 ms`
  - `logits_to_keep = 4`
    - `~23.51 ms`
- Engineering change kept from that spike:
  - `forward_causal_lm(...)` now passes
    - `logits_to_keep = 1` for single-token `keep_last_only`
    - `logits_to_keep = input_ids.shape[1]` for multi-token forwards when the model
      supports that kwarg
  - the static `cudagraphs` multi-token thin path was updated so this extra kwarg does
    not disable the specialized fast path
- Verification after that code change:
  - `ruff check src tests`
    - pass
  - `pytest`
    - pass (`53 passed`)
- Fresh maintained-mainline artifacts after the `logits_to_keep` change:
  - benchmark:
    - `outputs/benchmarks/benchmark_20260322_033106.json`
  - speculative profile:
    - `outputs/profiles/profile_20260322_033055.json`
- Fresh benchmark result:
  - `target_only ~= 2.461 s`
  - `speculative ~= 2.337 s`
  - correctness remained exact
  - measured speedup vs target-only:
    - `~1.053x`
- Fresh profile read-back:
  - `decoder.target_cached_batched_verify_call`
    - `25` calls
    - `~1.026 s`
    - `~41.06 ms / call`
  - `hf.session.append_tokens.materialize_logits`
    - still only `~3.37 ms` total across `49` calls
  - `hf.forward_causal_lm.model_call`
    - still the main target-side cost bucket
- Current interpretation:
  - the `logits_to_keep=token_count` change is worth keeping because it is small,
    correctness-preserving, and pushes the raw target eager multi-token forward in the
    right direction
  - however, the full speculative caller bucket is still dominated by the target model
    forward itself; the gain is not yet large enough to clearly collapse
    `target_cached_batched_verify_call`
  - the practical next step for target-side work should not be another
    `static + compiled target` attempt on this stack
  - instead, the next deeper target-side questions are:
    - can we further shrink the actual target model forward cost on the maintained
      dynamic path
    - or can we reduce how often the target verify bucket is invoked without growing
      draft cost too much

## Session: 2026-03-22 Dynamic Target Forward Breakdown And Gamma Re-Sweep

- Goal of this round:
  - dig one layer deeper into the maintained dynamic target verify path itself
  - and re-check whether lowering target verify frequency still loses once draft-side
    cost is accounted for carefully
- Engineering changes added in this round:
  - finer wrapper-level timing inside `src/specdec/adapters/hf.py`
    - `hf.prepare_input_ids.normalize`
    - `hf.prepare_input_ids.tensor_alloc`
    - `hf.forward_causal_lm.build_kwargs.base`
    - `hf.forward_causal_lm.build_kwargs.logits_to_keep`
    - `hf.session.append_tokens.materialize_logits.slice_detach`
    - `hf.session.append_tokens.materialize_logits.unbind_rows`
  - a new target-side breakdown probe in `src/specdec/probing.py`
    - wrapper-level profile for one realistic dynamic target `append_tokens(...)` call
    - plus per-module timing inside the target forward body
  - a new CLI entrypoint:
    - `probe-target-verify-breakdown-config`
- Verification after the code change:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests`
    - pass (`56 passed`)
- Reliable target breakdown artifact:
  - `outputs/probes/target_verify_forward_breakdown_probe_20260322_044615.json`
- Real probe configuration used:
  - target: `HuggingFaceTB/SmolLM2-1.7B`
  - cache path:
    - `dynamic`
  - prefix length:
    - `64`
  - cached verify chunk:
    - `4`
  - warmup:
    - `1`
  - measured module iterations:
    - `3`
- Strong wrapper-level read-back from that probe:
  - one realistic dynamic target `append_tokens(...)` call:
    - `~77.15 ms`
  - nested `hf.forward_causal_lm.model_call`:
    - `~76.73 ms`
    - `~99.42%` of wrapper wall time
  - `hf.prepare_input_ids.tensor_alloc`:
    - `~0.061 ms`
  - `hf.session.append_tokens.materialize_logits.slice_detach`:
    - `~0.035 ms`
  - `hf.session.append_tokens.materialize_logits.unbind_rows`:
    - `~0.076 ms`
  - conclusion:
    - repo-owned wrapper work is now clearly sub-millisecond noise on this target path
    - the maintained dynamic target verify problem is overwhelmingly the model forward
      itself
- Strong forward-body read-back from the per-module timing:
  - aggregated module shares:
    - `decoder_layers_total`
      - `~92.81 ms`
      - `~97.17%` of measured module time
    - `lm_head`
      - `~1.62 ms`
      - `~1.70%`
    - `norm`
      - `~0.83 ms`
      - `~0.87%`
    - `embed_tokens`
      - `~0.25 ms`
      - `~0.27%`
  - interpretation:
    - the real target-side body cost is almost entirely in the decoder layers
    - `lm_head`, embedding, and post-layer norm are not meaningful optimization
      levers on this current stack
  - note:
    - the module-timing totals are larger than the end-to-end wrapper wall time
      because the diagnostic hooks synchronize around each module boundary; the
      per-module split is for attribution, not for replacing the benchmark/runtime
      number
- Reliable verify-frequency comparison artifact:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260322_044909.json`
- Gamma sweep setup:
  - maintained SmolLM2 mainline config
  - `gamma in {1, 2, 3, 4}`
  - shared-process interleaved measurement
  - warmup:
    - `1`
  - repeats:
    - `3`
- Gamma sweep result:
  - `target_only`
    - `~1.850 s`
    - `64` target calls
  - `gamma=1`
    - `~2.071 s`
    - `36` target calls
    - `35` draft calls
  - `gamma=2`
    - `~2.114 s`
    - `26` target calls
    - `49` draft calls
  - `gamma=3`
    - `~2.259 s`
    - `21` target calls
    - `60` draft calls
  - `gamma=4`
    - `~2.290 s`
    - `17` target calls
    - `64` draft calls
- Strong read-back from that sweep:
  - raising `gamma` still reduces target verify frequency exactly as expected
  - but on the current maintained stack the saved target calls are eaten back by
    draft-side growth almost immediately
  - among the speculative candidates, `gamma=1` is now the best wall-clock point in
    this sweep
  - however, even that best speculative point is still slower than the exact
    target-only baseline
- Current interpretation:
  - if we stay on the same draft/target/runtime pair, “just reduce verify frequency”
    is no longer a strong enough optimization story by itself
  - the next useful performance work should either:
    - reduce draft-side cost per saved target call
    - or change the runtime/backend assumptions behind the draft and target forwards
  - on the target side specifically, further wins are much more likely to come from
    changing the decoder-layer runtime than from shaving wrapper or output
    materialization overhead

## 2026-03-22 Draft Path Breakdown And Verify-Tradeoff Addendum

- The draft path now has a peer-level breakdown to match the target-side deep dive.
- New reusable engineering pieces:
  - `src/specdec/forward_breakdown.py`
    - forward-module timing recorder
    - label-aware recorder for splitting module time by decoder operation label
    - helper utilities for resolving decoder-layer / lm-head / embedding targets
  - `src/specdec/probing.py`
    - generic `probe_hf_session_forward_breakdown(...)`
    - `SessionForwardBreakdownProbeResult`
  - `src/specdec/decoder.py`
    - draft operation labels:
      - `draft.proposal_append_token`
      - `draft.rejection_replay_append_tokens`
      - `draft.rejection_recovery_append_token`
      - `draft.all_accepted_catchup_append_tokens`
      - `draft.all_accepted_catchup_append_token`
  - `src/specdec/benchmarking.py`
    - `analyze_transformers_draft_verify_tradeoff_config(...)`
  - `src/specdec/cli.py`
    - `analyze-draft-verify-tradeoff-config`
- Important implementation constraint discovered in this round:
  - the maintained draft runtime uses `torch.compile(..., backend="cudagraphs")`
  - on that compiled path, Python module hooks do not provide usable decoder-layer
    attribution
  - direct hook-based measurement on the real compiled draft path therefore cannot be
    trusted as a source of per-layer timing
- Engineering decision taken:
  - keep the real compiled mainline run for:
    - wall-clock
    - target verify counts
    - draft call counts
    - acceptance behavior
  - estimate draft decoder-layer structure using a shadow eager draft model with:
    - same weights
    - same cache path
    - `compile_enabled = false`
  - interpretation:
    - run-level counts remain real
    - only the decoder-layer attribution is estimated
- Reliable artifact:
  - `outputs/analyses/draft_verify_tradeoff_analysis_20260322_052718.json`
- Embedded benchmark artifact:
  - `outputs/analyses/benchmarks/benchmark_gamma_sweep_20260322_052651.json`
- Maintained stack used:
  - draft:
    - `HuggingFaceTB/SmolLM2-135M`
  - target:
    - `HuggingFaceTB/SmolLM2-1.7B`
  - draft cache:
    - `static`
  - target verify mode:
    - `cached_batched`
  - draft compile:
    - enabled
    - backend `cudagraphs`
- Reliable combined result:
  - `target_only`
    - `~1.548 s`
  - `gamma=1`
    - `~1.736 s`
    - `35` target verify calls
    - `35` draft calls
    - estimated draft decoder-layer time:
      - `~45.046 ms`
  - `gamma=2`
    - `~1.846 s`
    - `25` target verify calls
    - `49` draft calls
    - estimated draft decoder-layer time:
      - `~62.193 ms`
  - `gamma=3`
    - `~2.029 s`
    - `20` target verify calls
    - `60` draft calls
    - estimated draft decoder-layer time:
      - `~76.147 ms`
  - `gamma=4`
    - `~2.048 s`
    - `16` target verify calls
    - `64` draft calls
    - estimated draft decoder-layer time:
      - `~81.149 ms`
- Draft decoder-layer attribution by operation label:
  - `gamma=1`
    - proposal:
      - `0.000 ms`
    - catch-up:
      - `36.828 ms`
    - replay / recovery:
      - `8.218 ms`
  - `gamma=2`
    - proposal:
      - `30.517 ms`
    - catch-up:
      - `22.360 ms`
    - replay / recovery:
      - `9.316 ms`
  - `gamma=3`
    - proposal:
      - `50.862 ms`
    - catch-up:
      - `14.468 ms`
    - replay / recovery:
      - `10.817 ms`
  - `gamma=4`
    - proposal:
      - `61.034 ms`
    - catch-up:
      - `10.522 ms`
    - replay / recovery:
      - `9.592 ms`
- Per saved target verify versus `gamma=1` baseline:
  - `gamma=2`
    - saved target verify calls:
      - `10`
    - extra draft decoder-layer time:
      - `17.147 ms`
    - cost per saved verify:
      - `1.715 ms`
  - `gamma=3`
    - saved target verify calls:
      - `15`
    - extra draft decoder-layer time:
      - `31.101 ms`
    - cost per saved verify:
      - `2.073 ms`
  - `gamma=4`
    - saved target verify calls:
      - `19`
    - extra draft decoder-layer time:
      - `36.103 ms`
    - cost per saved verify:
      - `1.900 ms`
- Strong interpretation:
  - reducing target verify frequency is mechanically working
  - but the dominant growth term on the draft side is proposal single-token
    decoder-layer time
  - catch-up cost falls as `gamma` rises
  - replay cost stays non-trivial but is not the main reason the curve worsens
  - on the current maintained HF-native stack, the next optimization target should be
    reducing proposal-path draft cost rather than only pushing `gamma` higher

## 2026-03-22 Greedy Proposal Confidence Early-Stop

- Confirmed from the historical record:
  - proposal single-token *cost per call* has already been optimized deeply on the
    HF-native draft path
  - proposal single-token *call-count reduction* had been attempted before, but mainly
    via:
    - deferred final proposal append
    - EOS proposal early stop
    - batched greedy draft catch-up
- New low-risk heuristic implemented:
  - `decode.proposal_confidence_threshold`
  - greedy-only
  - if the draft top-1 probability for the current proposal step falls below the
    threshold, the decoder ends the current proposal round early instead of continuing
    the lookahead chunk
- Implementation scope:
  - `src/specdec/config.py`
  - `src/specdec/decoder.py`
  - `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
- Safety/correctness choice:
  - do not touch verify / correction semantics
  - keep the heuristic strictly inside the draft proposal policy
- Important engineering bug found during implementation:
  - the first version computed greedy top-1 probability on every proposal step even
    when the heuristic was disabled
  - that polluted normal benchmark wall-clock badly
  - fix:
    - only compute greedy top-1 probability when either:
      - `proposal_confidence_threshold` is enabled
      - or trace collection is explicitly requested
- Verification after the code change:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests`
    - pass (`65 passed`)
- Formal benchmark artifacts:
  - baseline maintained config:
    - `outputs/benchmarks/benchmark_20260322_060756.json`
  - heuristic config:
    - `gamma = 2`
    - `proposal_confidence_threshold = 0.2`
    - artifact:
      - `outputs/benchmarks/benchmark_20260322_060629.json`
- Formal benchmark read-back:
  - baseline maintained config:
    - target-only:
      - `~1.700 s`
    - speculative:
      - `~1.985 s`
      - `draft_calls = 49`
      - `target_calls = 26`
  - heuristic config (`gamma=2`, threshold `0.2`):
    - target-only:
      - `~1.696 s`
    - speculative:
      - `~1.859 s`
      - `draft_calls = 44`
      - `target_calls = 28`
- Additional same-process steady-state exploration on the maintained SmolLM2 path:
  - `gamma=4`, threshold sweep:
    - `None`
      - `~2.268 s`
      - `proposal_append_calls = 48`
      - `draft_calls = 64`
      - `target_calls = 17`
    - `0.08`
      - `~2.244 s`
      - `proposal_append_calls = 42`
    - `0.12`
      - `~2.237 s`
      - `proposal_append_calls = 38`
    - `0.20`
      - `~2.109 s`
      - `proposal_append_calls = 28`
      - `draft_calls = 50`
      - `target_calls = 23`
  - `gamma=2`, threshold sweep:
    - `None`
      - `~1.905 s`
      - `proposal_append_calls = 24`
    - `0.12`
      - `~1.905 s`
      - `proposal_append_calls = 22`
    - `0.20`
      - `~1.809 s`
      - `proposal_append_calls = 17`
      - `draft_calls = 44`
      - `target_calls = 28`
- Strong interpretation:
  - reducing proposal single-token call count *does* help on the current stack
  - the heuristic is directionally correct:
    - higher threshold
      - fewer proposal append calls
      - fewer draft calls
      - lower speculative wall-clock
  - but the current tested setting still does not clearly beat target-only
  - the most promising tested point so far is:
    - `gamma=2`
    - `proposal_confidence_threshold=0.2`
  - this suggests the next useful optimization question is no longer:
    - "can proposal call-count reduction help at all?"
  - it is now:
    - how to reduce proposal call count further without pushing target verify frequency
      up too much

## 2026-03-22 Logit-Gap Heuristic Replacement

- The earlier greedy proposal early-stop experiment used:
  - `proposal_confidence_threshold`
  - based on top-1 probability
- That version was useful as a proof of direction, but it still required a
  `logsumexp`-style normalization path when the heuristic was enabled.
- The maintained heuristic has now been switched to:
  - `proposal_logit_gap_threshold`
  - based on `top1_logit - top2_logit`
- Why this replacement is attractive:
  - it avoids using log-normalization in the heuristic decision itself
  - it keeps the proposal-stop decision inside a cheaper logit-space signal
  - it preserves the same correctness boundary:
    - only proposal policy changes
    - verify / correction semantics do not change
- Implementation scope:
  - `src/specdec/config.py`
  - `src/specdec/decoder.py`
  - `src/specdec/benchmarking.py`
  - `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
- The greedy trace path still computes true top-1 probabilities when traces are
  explicitly collected, because that is diagnostic-only work.
- Verification after the switch:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests`
    - pass (`65 passed`)
- Formal benchmark artifact for the current logit-gap heuristic:
  - `outputs/benchmarks/benchmark_20260322_062420.json`
- Formal benchmark read-back:
  - config:
    - `gamma = 2`
    - `proposal_logit_gap_threshold = 1.0`
  - target-only:
    - `~2.955 s`
  - speculative:
    - `~3.054 s`
    - `draft_calls = 41`
    - `target_calls = 29`
  - correctness:
    - exact
- Important exploratory same-process read-back:
  - `gamma = 2`
    - threshold `None`
      - `wall ~= 1.851 s`
      - `draft_calls = 49`
      - `target_calls = 26`
      - `proposal_append_calls = 24`
    - threshold `1.0`
      - `wall ~= 1.661 s`
      - `draft_calls = 41`
      - `target_calls = 29`
      - `proposal_append_calls = 13`
- Gap-distribution probe signal from one real SmolLM2 draft run:
  - min gap:
    - `0.0`
  - mean gap:
    - `~1.399`
  - max gap:
    - `5.75`
  - many observed gaps cluster on small discrete values such as:
    - `0.125`
    - `0.25`
- Important interpretation:
  - the logit-gap heuristic can still reduce proposal append count materially
  - but the heuristic itself is not free:
    - it needs a top-2 extraction on every greedy proposal step when enabled
  - small thresholds are especially weak on the current stack because:
    - they do not shorten proposal rounds enough
    - but they still pay the top-2 extraction cost
  - among the tested values so far, `proposal_logit_gap_threshold = 1.0` is the most
    promising point
  - however, the current formal benchmark still does not show a clean win over
    target-only
- Updated next-question framing:
  - it is no longer enough to ask:
    - "can we shorten proposal rounds?"
  - the sharper question is:
    - "can we shorten proposal rounds with a signal whose own runtime tax is low enough
      to keep the win?"

## 2026-03-22 Logit-Gap Heuristic Replacement

- The previous greedy proposal early-stop experiment used:
  - `proposal_confidence_threshold`
  - a top-1 probability signal
- That design was replaced on the current mainline by:
  - `proposal_logit_gap_threshold`
  - a `top1 - top2` logit-gap signal
- Reason for the replacement:
  - the probability-based signal requires `logsumexp`
  - the logit-gap signal only needs `topk(2)`
  - this keeps the heuristic path lighter on the current HF-native stack
- Current engineering status:
  - the heuristic no longer needs `logsumexp` to make the early-stop decision
  - greedy trace probability materialization remains optional diagnostic work only
  - default benchmark runs keep `collect_traces = false`, so the mainline benchmark
    path does not pay the old probability-tax
- Verification after the replacement:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests`
    - pass (`65 passed`)
- Saved shared-process comparison artifact:
  - `outputs/analyses/proposal_logit_gap_compare_20260322_062515.json`
- Reliable shared-process read-back on the maintained SmolLM2 path:
  - target-only:
    - `~1.566 s`
  - baseline speculative (`gamma=2`, no heuristic):
    - `~2.159 s`
    - `draft_calls = 49`
    - `target_calls = 26`
  - logit-gap heuristic (`gamma=2`, `proposal_logit_gap_threshold = 2.0`):
    - `~1.945 s`
    - `draft_calls = 41`
    - `target_calls = 32`
- Strong interpretation:
  - the logit-gap heuristic preserves the same useful direction as the previous
    probability heuristic:
    - fewer proposal appends
    - fewer draft calls
    - lower speculative wall-clock
  - but the target-verify tradeoff remains real:
    - `target_calls` rose from `26` to `32`
  - on the current stack, logit-gap early-stop is best treated as:
    - a cleaner, cheaper proposal-policy control knob
    - not yet a complete wall-clock win over target-only

## 2026-03-22 Depth-Gated Logit-Gap Follow-up (After Final-Step Fix)

- `proposal_logit_gap_start_step` is now fully wired through:
  - decode config
  - greedy proposal behavior
  - benchmark/profile metadata
  - config examples
  - regression tests
- Additional engineering fix landed in the same round:
  - skip logit-gap computation on the final proposal step
  - that step cannot shorten the round, so the old work was pure overhead
- Validation:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests`
    - pass (`69 passed`)

### Artifacts

- profile:
  - `outputs/profiles/profile_20260322_065118.json`
  - `outputs/profiles/profile_20260322_065202.json`
- benchmark:
  - `outputs/benchmarks/benchmark_20260322_065138.json`
  - `outputs/benchmarks/benchmark_20260322_065222.json`

### Profile read-back

- config:
  - `gamma = 2`
  - `proposal_logit_gap_threshold = 1.0`

- `start_step = 1`
  - speculative wall:
    - `~1.799 s`
  - `draft_calls = 41`
  - `target_calls = 29`
  - `decoder.greedy_proposal_logit_gap`
    - `27 calls`
    - `~15.0 ms total`
  - `decoder.propose`
    - `~450.7 ms total`
  - `hf.session.append_token`
    - `~326.7 ms total`
  - `hf.cudagraphs_decode.thin_forward`
    - `~398.7 ms total`

- `start_step = 2`
  - speculative wall:
    - `~1.941 s`
  - `draft_calls = 49`
  - `target_calls = 26`
  - `decoder.greedy_proposal_logit_gap`
    - absent
    - effectively `0 calls`
  - `decoder.propose`
    - `~718.0 ms total`
  - `hf.session.append_token`
    - `~616.5 ms total`
  - `hf.cudagraphs_decode.thin_forward`
    - `~654.7 ms total`

### Benchmark read-back

- `start_step = 1`
  - target-only:
    - `~1.471 s`
  - speculative:
    - `~1.734 s`
  - `draft_calls = 41`
  - `target_calls = 29`
  - `target_call_reduction_ratio = 54.69%`
  - correctness:
    - exact token/text match

- `start_step = 2`
  - target-only:
    - `~1.510 s`
  - speculative:
    - `~1.770 s`
  - `draft_calls = 49`
  - `target_calls = 26`
  - `target_call_reduction_ratio = 59.38%`
  - correctness:
    - exact token/text match

### Updated interpretation

- After the final-step fix, the result becomes much cleaner:
  - with `gamma = 2`, `proposal_logit_gap_start_step = 2` leaves no non-final
    proposal step where the heuristic can fire
  - so `start_step = 2` is effectively a no-heuristic control
- That is exactly what the profile now shows:
  - `0` logit-gap calls
  - the larger draft-call regime (`49`)
  - the smaller target-call regime (`26`)
- So on the maintained `gamma = 2` path:
  - `proposal_logit_gap_start_step = 1`
    - is the only meaningful heuristic setting
  - `proposal_logit_gap_start_step >= 2`
    - is effectively disabled once final-step gap work is removed
- The main runtime problem remains:
  - draft single-token decode cost
  - not the small heuristic scalar itself

## 2026-03-22 Three-Way Interleaved Logit-Gap Compare

- Added a dedicated three-way interleaved benchmark runner that compares:
  - `target_only`
  - `speculative_logit_gap_on`
  - `speculative_logit_gap_off`
- Important design choice:
  - the `off` variant disables the heuristic by setting:
    - `proposal_logit_gap_threshold = null`
  - this is more semantically stable than using `start_step = 2`, which only acts
    like "off" on the current `gamma = 2` path after the final-step fix
- Validation:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests`
    - pass (`71 passed` after adding the new benchmark tests)

### New artifacts

- three-way interleaved benchmark, `repeat_runs = 3`:
  - `outputs/benchmarks/benchmark_logit_gap_compare_20260322_070709.json`
- three-way interleaved benchmark, `repeat_runs = 5`:
  - `outputs/benchmarks/benchmark_logit_gap_compare_20260322_070908.json`
- benchmark + draft append-token breakdown summary:
  - `outputs/analyses/logit_gap_compare_and_draft_append_token_breakdown_20260322_070714.json`

### Noise-reduced benchmark read-back (`repeat_runs = 5`)

- config:
  - `gamma = 2`
  - logit-gap "on":
    - `proposal_logit_gap_threshold = 1.0`
    - `proposal_logit_gap_start_step = 1`
  - logit-gap "off":
    - `proposal_logit_gap_threshold = null`

- target-only:
  - `wall ~= 1.600 s`
  - `wall std ~= 0.089 s`
  - `tokens/s ~= 40.09`

- logit-gap on:
  - `wall ~= 1.673 s`
  - `wall std ~= 0.022 s`
  - `tokens/s ~= 38.27`
  - `target_calls = 29`
  - `draft_calls = 41`
  - `speedup_vs_target_only ~= 0.957`

- logit-gap off:
  - `wall ~= 1.791 s`
  - `wall std ~= 0.025 s`
  - `tokens/s ~= 35.74`
  - `target_calls = 26`
  - `draft_calls = 49`
  - `speedup_vs_target_only ~= 0.894`

### What the three-way compare clarified

- Enabling the heuristic (`on`) relative to disabling it (`off`) yields:
  - `~0.118 s` wall-clock saved
  - `~1.071x` tokens/s ratio
  - `8` fewer draft calls
  - `3` more target calls
  - `+0.086` acceptance-rate delta
- This is a cleaner answer than the earlier separate benchmark runs:
  - under shared-process interleaving, the `on` variant is materially better than `off`
  - the remaining gap to `target-only` is now much smaller than the old noisy runs suggested
- Current best reading:
  - logit-gap-on is not yet a clear win over `target-only`
  - but it is close enough that runtime noise previously hid part of the real improvement

## 2026-03-22 Draft Single-Token Runtime Deep Dive

- Used the maintained SmolLM2 draft path to probe:
  - `hf.session.append_token`
  - compiled draft:
    - static cache + `cudagraphs`
  - shadow draft:
    - same static-cache path, but `compile_enabled = false`

### Key artifact

- `outputs/analyses/logit_gap_compare_and_draft_append_token_breakdown_20260322_070714.json`

### Wrapper-level breakdown

- compiled draft append-token:
  - total wrapper wall:
    - `~25.76 ms`
  - `hf.session.append_token.forward`
    - `~25.41 ms`
  - `hf.forward_causal_lm.cudagraphs_dispatch`
    - `~25.10 ms`
  - prepare/cache-position/commit together:
    - well under `0.3 ms`

- shadow no-compile append-token:
  - total wrapper wall:
    - `~30.22 ms`
  - `hf.session.append_token.forward`
    - `~29.96 ms`
  - `hf.forward_causal_lm.model_call`
    - `~29.87 ms`
  - prepare/cache-position/commit together:
    - also negligible

### Internal attribution

- The compiled path did not produce module-group hook data:
  - `module_group_stats = []`
- Most likely reason:
  - the `cudagraphs` compiled path bypasses the Python-level per-module hook
    instrumentation that the forward-breakdown probe relies on
- The shadow no-compile probe therefore remains the usable attribution proxy for
  "what is inside one draft append-token forward?"

- Shadow module-group attribution:
  - `decoder_layers_total`
    - overwhelmingly dominant
  - `embed_tokens`
    - small
  - `lm_head`
    - small
  - `norm`
    - small

### Updated interpretation

- The append-token hot path is not slow because of wrapper code.
- It is slow because of the model forward itself.
- On the current path:
  - `cudagraphs` already trims a few milliseconds off the single-token draft append
  - but the remaining time is still overwhelmingly in decoder-layer compute
- So the next meaningful optimization target is still:
  - reduce how many single-token draft forwards we do
  - or make the forward kernel path itself cheaper

## 2026-03-22 Round-Level Gating And Draft Runtime Shaping

- Added a new round-level conservative mode:
  - `single_step`
  - selected before `_propose(...)`
  - emits at most one verified token for that round
  - suppresses the usual all-accepted extra target token
- The two current gate inputs are:
  - `round_single_step_after_correction`
  - `round_single_step_logit_gap_threshold`
- Important implementation choice:
  - the "not speculate" branch was intentionally implemented as a conservative verified
    single-step round, not a bespoke direct target-only emit path
  - this keeps the decoder on the already-maintained target verify semantics instead of
    introducing a second correctness-sensitive target path inside the main loop
- Added new observability:
  - `RoundTrace.round_mode`
  - `RoundTrace.gating_reason`
  - `DecodingMetrics.single_step_rounds`
  - `DecodingMetrics.single_step_rounds_after_correction`
  - `DecodingMetrics.single_step_rounds_from_logit_gap`
- On the draft runtime-shaping side:
  - `HFModelConfig.max_decoder_layers` is now a real HF adapter feature
  - decoder-layer cropping happens before cache resolution and compile setup
  - current supported container resolver order:
    - `model.model.layers`
    - `model.transformer.h`
    - `model.gpt_neox.layers`
    - `model.backbone.layers`
- Current environment reality:
  - `torchao` is not installed in the active `specdec` conda env
  - `bitsandbytes` is not installed either
- Therefore:
  - layer cropping is the immediately usable draft-shaping lever on this native-Windows
    stack
  - quantization support is intentionally experimental and explicitly guarded so the
    config fails clearly instead of silently drifting onto an unsupported path
- Added separate forward-looking notes:
  - `self_speculative_early_exit_notes.md`
  - `data_driven_cost_model_notes.md`
- Real-model sanity read-back on the maintained SmolLM2 compiled-draft path:
  - `round_single_step_after_correction = true`
    - remained exact against target-only
    - but increased wall-clock and target calls vs the current baseline speculative path
  - `round_single_step_logit_gap_threshold = 1.0`
    - remained not correctness-safe on the maintained HF `cached_batched` path even
      after fixing the accepted single-step target-state handoff
    - also lost wall-clock substantially
- So the current product decision is:
  - keep `round_single_step_after_correction` available
  - keep `round_single_step_logit_gap_threshold` out of the maintained HF real-model
    mainline for now via an explicit runtime guard

## 2026-03-22 Thin-vs-Generic CUDAGraphs Probe

- Added direct probe handles for the compiled cudagraphs decode wrapper so the runtime
  probe can compare:
  - wrapper direct
  - wrapped generic forward direct
  - thin forward direct
- This was meant to answer a narrower question than the earlier compiled-vs-shadow
  comparison:
  - not "does cudagraphs help at all?"
  - but:
    - "inside the cudagraphs route, does the thin single-token specialization still
      buy us meaningful time?"

### Validation

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`76 passed`)

### Artifact

- `outputs/analyses/draft_cudagraphs_thin_vs_generic_probe_20260322_072218.json`

### Real-model read-back

- compiled draft:
  - `session_append_token_from_fork`
    - `~28.49 ms`
  - `forward_causal_lm_cached_single_token_compiled`
    - `~25.10 ms`
  - `compiled_forward_cached_single_token_direct`
    - `~24.87 ms`
  - `cudagraphs_generic_forward_cached_single_token_direct`
    - `~25.40 ms`
  - `cudagraphs_thin_forward_cached_single_token_direct`
    - `~25.37 ms`

- shadow no-compile draft:
  - `session_append_token_from_fork`
    - `~33.81 ms`
  - `forward_causal_lm_cached_single_token_eager`
    - `~30.54 ms`

### Key interpretation

- The thin-vs-generic gap is effectively zero on this maintained stack:
  - `generic - thin ~= 0.03 ms`
  - ratio:
    - `~1.001x`
- That is far too small to explain the remaining gap to target-only.
- So the answer to the user’s "do 2 first" branch is now clear:
  - yes, we checked it
  - no, it does not appear to be the lever that will move end-to-end wall-clock
- This strongly supports pivoting back to route 1:
  - reduce draft single-token call count

## 2026-03-22 Cost-Model Proposal Controller And Joint Search

- Added a new greedy-only proposal controller on the maintained decoder path:
  - `proposal_cost_model_controller`
  - `proposal_cost_model_draft_append_ms`
  - `proposal_cost_model_future_token_value_ms`
  - `proposal_cost_model_gap_logit_midpoint`
  - `proposal_cost_model_gap_logit_scale`
  - `proposal_cost_model_margin_ms`
- Current controller design:
  - keeps `gamma` as an upper bound
  - decides inside `_propose(...)` whether one more speculative step is worth the
    extra draft append
  - reuses the existing `top1 - top2` logit-gap signal
  - leaves target verify / correction semantics untouched
- Added proposal-level trace fields so later analysis can inspect:
  - observed gap
  - estimated acceptance probability
  - expected continue value
  - continue / stop decision
- Validation:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests/test_config_loader.py tests/test_decoder_greedy.py tests/test_benchmarking.py`
    - pass
- Shared-process controller compare artifact:
  - `outputs/analysis/controller_compare/controller_compare_20260322_194951_499359.json`
- High-repeat base-path confirmation artifact:
  - `outputs/analysis/controller_compare/controller_compare_high_repeat_20260322_195621_119424.json`
- Joint search artifact:
  - `outputs/analysis/layer_gamma_controller_search/layer_gamma_controller_search_20260322_195438_580984.json`

### Base-path read-back

- On the maintained `base` draft path, the simple cost-model controller is now
  clearly better than the current heuristic baseline:
  - heuristic (`gamma=2`, `proposal_logit_gap_threshold=1.0`)
    - high-repeat wall: `~1.651 s`
    - target calls: `29`
    - draft calls: `41`
  - cost model (`gamma=2`, midpoint `0.5`, scale `1.0`)
    - high-repeat wall: `~1.608 s`
    - target calls: `27`
    - draft calls: `42`
- But it still does not yet reliably beat `target-only`:
  - target-only high-repeat wall:
    - `~1.583 s`

### Joint-search read-back

- On `base`, cost-model control improves both:
  - `gamma=2`
  - `gamma=3`
- On cropped drafts (`layers_12`, `layers_8`), the same controller becomes
  net-negative:
  - the lower draft append cost encourages more speculation
  - but acceptance has already collapsed too far
  - target calls stay almost unchanged
  - total wall-clock worsens

### Updated interpretation

- A data-driven proposal controller is the right direction:
  - it already beats the current fixed-threshold heuristic on the maintained base path
- But the present model is still incomplete:
  - it sees draft runtime changes
  - it does not yet model draft quality degradation strongly enough
- Therefore the next useful step is not more threshold sweeping, but better
  calibration of:
  - `gap -> acceptance`
  - potentially conditioned on:
    - layer variant
    - round state
    - or a richer quality proxy

## 2026-03-22 Interleaved Threshold Sweep After Thin/Generic Probe

- After concluding that thin-path headroom is negligible, we returned to route 1 and
  ran a same-process interleaved threshold sweep across:
  - `off`
  - `1.0`
  - `1.5`
  - `2.0`
  - `3.0`

### Artifact

- `outputs/analyses/logit_gap_threshold_sweep_interleaved_20260322_072506.json`

### Read-back

- target-only:
  - `~1.671 s`

- off:
  - `~1.899 s`
  - `draft_calls = 49`
  - `target_calls = 26`

- threshold `1.0`
  - `~1.734 s`
  - `draft_calls = 41`
  - `target_calls = 29`

- threshold `1.5`
  - `~1.795 s`
  - `draft_calls = 41`
  - `target_calls = 31`

- threshold `2.0`
  - `~1.865 s`
  - `draft_calls = 41`
  - `target_calls = 32`

- threshold `3.0`
  - `~1.800 s`
  - `draft_calls = 39`
  - `target_calls = 33`

### Interpretation

- On the maintained `gamma = 2` path, threshold `1.0` remains the best tested point.
- More aggressive thresholds do sometimes shave a few more draft calls:
  - threshold `3.0` gets to `39`
- but they pay back too much on target verifies:
  - threshold `3.0` rises to `33` target calls
- So the current policy conclusion is:
  - we have probably extracted most of the low-risk win available from simple
    logit-gap threshold tuning on `gamma = 2`
  - further improvement is unlikely to come from just pushing the threshold harder

## 2026-03-22 Round-Controller Future-Step Prior Fix

- We traced the previously invariant round-controller behavior down to the
  acceptance-model fallback, not to benchmark noise alone.
- Pre-fix real trace artifact:
  - `outputs/analysis/round_trace_analysis_20260322_205520_976105.json`
- Pre-fix real behavior on the maintained SmolLM2 round-controller config:
  - every speculative round stopped at proposal length `1`
  - `proposal_length_histogram = {"1": 35}`
  - `target_model_calls = 36`
  - `draft_model_calls = 35`
- Direct trace-level diagnosis:
  - the calibration artifact collected only `by_step["1"]` for the maintained
    `gamma = 2` setup
  - `GapAcceptanceCalibrationModel.prior_accept_probability(...)` was requiring
    explicit step-level samples for the requested future step
  - when step `2` was missing, it fell all the way back to the `default` prior
    instead of using the current layer/state context overall prior
- On the real calibration artifact:
  - `default` prior for the future step was about `0.2141`
  - this made the `1 -> 2` continue decision strongly negative on real rounds
  - observed delta estimates were around `-22 ms` to `-25 ms`
- Engineering fix landed:
  - `src/specdec/acceptance.py`
    - both `estimate_accept_probability(...)` and
      `prior_accept_probability(...)` now fall back to the most specific
      available context prior when the requested step is missing or too sparse
      for direct step/bin use
  - `tests/test_acceptance.py`
    - added regression coverage for the missing-step context-prior fallback
- Validation after the fix:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests/test_acceptance.py tests/test_decoder_greedy.py tests/test_benchmarking.py`
    - pass (`58 passed`)

### Post-fix real-model read-back

- New round-trace artifact:
  - `outputs/analysis/round_trace_analysis_20260322_210237_870481.json`
- New benchmark artifact:
  - `outputs/benchmarks/benchmark_20260322_210250_398907.json`
- Structural controller change after the fix:
  - `proposal_length_histogram = {"1": 8, "2": 18}`
  - accepted-count histogram became:
    - `{"0": 2, "1": 9, "2": 15}`
  - `target_model_calls` dropped to `27`
  - `draft_model_calls` rose to `44`
  - `acceptance_rate` improved to about `88.64%`
- Benchmark read-back from the post-fix round-controller run:
  - target-only:
    - `~2.214 s`
  - speculative round-controller:
    - `~2.039 s`
  - speedup vs target-only:
    - `~1.086x`
  - correctness:
    - exact token/text match remained `true`

### Comparison framing

- This fix resolved the earlier dead-zone behavior:
  - the controller no longer collapses to an effective `gamma = 1` path
  - the future-token value term now actually interacts with a state-aware future
    acceptance prior
- A same-day heuristic benchmark was also rerun:
  - `outputs/benchmarks/benchmark_20260322_210406_083963.json`
- In that separate invocation, the heuristic path remained below target-only while
  the post-fix calibrated controller beat target-only.
- Remaining caveat:
  - heuristic and controller were not compared inside one shared-process
    three-way run in this round, so controller-vs-heuristic should still be
    treated as directionally improved rather than fully settled.

## 2026-03-22 Shared-Process Heuristic vs Round-Controller Compare

- Added a new benchmark path that compares:
  - `target_only`
  - `heuristic`
  - `round_controller`
  inside one shared-process interleaved schedule.
- Engineering additions:
  - `src/specdec/benchmarking.py`
    - `benchmark_transformers_proposal_policy_compare_configs(...)`
    - shared-setting validation between the two configs
    - summary effect payload:
      - `round_controller_vs_heuristic`
  - `src/specdec/cli.py`
    - new command:
      - `benchmark-proposal-policy-compare-config`
  - `tests/test_benchmarking.py`
    - payload regression coverage
    - shared-setting validation coverage
- Validation:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests/test_benchmarking.py tests/test_acceptance.py tests/test_decoder_greedy.py`
    - pass

### Compare artifact

- `outputs/benchmarks/benchmark_proposal_policy_compare_20260322_211545_468501.json`

### Noise-reduced read-back (`repeat_runs = 5`)

- target-only:
  - `~1.715 s`
- heuristic:
  - `~1.674 s`
  - `target_calls = 29`
  - `draft_calls = 41`
  - `acceptance ~= 90.24%`
- round-controller (`future_token_value_ms = 50.89`):
  - `~1.696 s`
  - `target_calls = 27`
  - `draft_calls = 44`
  - `acceptance ~= 88.64%`

### Interpretation

- After the future-step prior fix, the calibrated round-controller is now clearly in
  the same performance band as the heuristic.
- But under the new apples-to-apples shared-process compare, the current
  `future_token_value_ms = 50.89` controller point is still slightly slower than
  the heuristic:
  - about `+0.0218 s`
  - with `2` fewer target calls
  - but `3` extra draft calls
- So the controller is no longer structurally broken; it now looks tuneable.

## 2026-03-22 Future-Token-Value Retune After Controller Fix

- Used the new shared-process proposal-policy compare runner to resweep:
  - `proposal_cost_model_future_token_value_ms`
- Sweep summary artifact:
  - `outputs/analysis/proposal_policy_sweep/proposal_policy_future_value_sweep_20260322_211904.json`
- Per-point compare artifacts:
  - `outputs/analysis/proposal_policy_sweep/benchmark_proposal_policy_compare_20260322_211731_333685.json`
  - `outputs/analysis/proposal_policy_sweep/benchmark_proposal_policy_compare_20260322_211759_196633.json`
  - `outputs/analysis/proposal_policy_sweep/benchmark_proposal_policy_compare_20260322_211827_309878.json`
  - `outputs/analysis/proposal_policy_sweep/benchmark_proposal_policy_compare_20260322_211904_251612.json`

### Sweep read-back

- `future_token_value_ms = 55.0`
  - too aggressive again
  - `draft_calls = 49`
  - wall-clock fell below target-only
- `future_token_value_ms = 45.0`
  - still slightly slower than heuristic
  - remained comfortably above target-only
- `future_token_value_ms = 50.89`
  - similar regime to the original post-fix controller point
- `future_token_value_ms = 40.0`
  - best result in this sweep
  - controller collapsed back toward the heuristic draft-call budget:
    - `draft_calls = 41`
  - but with a slightly different tradeoff:
    - `target_calls = 31`
    - `acceptance ~= 82.93%`

### Confirmation run for the tuned point

- Confirmation artifact:
  - `outputs/benchmarks/benchmark_proposal_policy_compare_20260322_212033_580629.json`
- Using `future_token_value_ms = 40.0` and `repeat_runs = 5`:
  - target-only:
    - `~1.739 s`
  - heuristic:
    - `~1.718 s`
  - tuned round-controller:
    - `~1.711 s`
- Controller vs heuristic at the tuned point:
  - wall-clock saved:
    - `~0.0063 s`
  - tokens/s ratio:
    - `~1.0025x`
  - draft calls:
    - equal at `41`
  - target calls:
    - controller is now higher (`31` vs `29`)

### Updated interpretation

- The calibrated controller can now be tuned into the same or slightly better
  wall-clock regime as the heuristic on this maintained stack.
- The current best point is not “strictly dominates heuristic”; it trades:
  - slightly better wall-clock / tokens-per-second
  - for:
    - more target calls
    - lower acceptance
- This is still useful:
  - it proves the controller is not just correctness-safe but also tuneable on real
    hardware once the future-step prior is fixed.
- New saved config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_tuned_fv40_20260322.yaml`

## 2026-03-22 Proposal-Policy Joint Search Addendum

- Added a maintained shared-process joint search runner for:
  - `future_token_value_ms`
  - `proposal_cost_model_target_verify_ms_by_proposal_length`
- New benchmark entrypoint:
  - `benchmark_transformers_proposal_policy_joint_search_configs(...)`
- New CLI command:
  - `benchmark-proposal-policy-joint-search-config`
- Real-model pilot artifact:
  - `outputs/analysis/proposal_policy_joint_search/benchmark_proposal_policy_joint_search_20260322_222130_298500.json`
- Pilot grid:
  - `future_token_value_ms`:
    - `35.0`
    - `40.0`
    - `45.0`
  - verify schedules:
    - `[16.6073, 21.5955]`
    - `[18.4525, 23.9950]`
    - `[20.2978, 26.3945]`
- Best controller point in this grid:
  - `future_token_value_ms = 45.0`
  - verify schedule:
    - `[16.6073, 21.5955]`
- Baseline comparison:
  - heuristic:
    - `~2.3106 s`
    - `target_calls = 29`
    - `draft_calls = 41`
  - best controller:
    - `~2.3347 s`
    - `target_calls = 27`
    - `draft_calls = 44`
- Main interpretation:
  - joint search is worth keeping because it exposes cross-axis sensitivity that
    scalar sweeps hide
  - but on the current maintained stack, jointly retuning these two scalar cost
    axes is still not enough to beat the heuristic baseline robustly
  - target-call reduction still does not guarantee wall-clock improvement

## 2026-03-22 Proposal-Policy Quality-Signal Addendum

- Added a new controller knob:
  - `proposal_cost_model_observed_quality_weight`
- New controller behavior:
  - compare observed round-local accept-prob estimates against context priors
  - use the residual to shift future-step prior acceptance estimates
- Also upgraded proposal-policy benchmark stats with:
  - `run_count`
  - wall-time median / MAD / min / max
  - tokens-per-second median / MAD / min / max
  - aggregate throughput
  - paired-cycle wall-time deltas
- High-repeat artifact on tuned `fv40` line:
  - `outputs/analysis/quality_signal_compare/quality_signal_weight_sweep_20260322_225339.json`
- High-repeat artifact on more aggressive `fv45` line:
  - `outputs/analysis/quality_signal_compare/quality_signal_weight_sweep_fv45_20260322_225813.json`
- Main read-back:
  - on both `fv40` and `fv45`, the tested quality-signal weights did not beat the
    heuristic baseline
  - the best tested point remained the no-quality-signal controller within each
    local sweep
  - therefore the current residual-bias form of the quality signal should be
    kept as an experimental capability, not promoted as the new mainline setting

## 2026-03-23 Round Controller Expected-Cost Semantics Fix

- Re-read the acceptance calibration builder/model and confirmed an important
  semantics point:
  - the round-level acceptance artifact stores cumulative / joint acceptance
    probabilities
  - step `i` means:
    - probability that the first `i` proposal tokens all survive verification
  - `next_step_by_observed_step` also behaves as a cumulative probability for
    reaching the next accepted position
- The decoder round controller had drifted from that semantics:
  - some expected-cost math still treated these values like conditional
    survival probabilities
- Patched `src/specdec/decoder.py` so round-level scoring is directly aligned
  with cumulative probabilities:
  - `_expected_round_emitted_tokens(...)` now uses:
    - rejection at step `i`:
      - `c_{i-1} - c_i`
    - full-accept path:
      - `c_L`
  - future cumulative probabilities are clamped to be non-increasing across
    steps
  - observed probabilities are also clamped before scoring
- Added focused regression tests in `tests/test_decoder_greedy.py`:
  - direct cumulative expected-emitted-token math
  - future cumulative probability clamp against the previous accepted prefix
- Validation:
  - `ruff check src/specdec tests`
    - pass
  - `pytest`
    - pass

## 2026-03-23 Real-Model Spot Check After Semantics Fix

- Ran shared-process compare on the maintained SmolLM2 path:
  - heuristic config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
  - controller config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_greedy_marginal_fv40_20260323.yaml`
  - artifact:
    - `outputs/analysis/controller_compare_followup_20260323/benchmark_proposal_policy_compare_20260323_022734_751073.json`
- Spot-check result:
  - target-only:
    - `~2.669 s`
  - heuristic:
    - `~2.777 s`
    - `target_calls = 29`
    - `draft_calls = 41`
    - `acceptance = 90.24%`
  - cumulative-semantics greedy-marginal controller:
    - `~2.926 s`
    - `target_calls = 27`
    - `draft_calls = 43`
    - `acceptance = 88.37%`
- Interpretation:
  - the controller is now more mathematically correct
  - but this fix alone did not make `greedy_marginal` beat the maintained
    heuristic baseline
  - on this stack it still trades:
    - fewer target calls
    - for:
      - more draft work
      - slightly worse acceptance
      - worse wall-clock

## 2026-03-23 Guardrail Follow-Up After Semantics Fix

- Re-ran the guarded controller variant:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_greedy_marginal_guardrail_1_0_fv40_20260323.yaml`
  - artifact:
    - `outputs/analysis/controller_compare_followup_20260323/benchmark_proposal_policy_compare_20260323_022844_233011.json`
- Spot-check result:
  - target-only:
    - `~1.704 s`
  - heuristic:
    - `~1.801 s`
  - guarded greedy-marginal controller:
    - `~1.992 s`
    - `target_calls = 32`
    - `draft_calls = 41`
    - `acceptance = 82.93%`
- Interpretation:
  - the corrected expected-cost semantics do not subsume the guardrail
  - and in this short spot check the guarded variant was also worse than the
    heuristic
  - absolute wall-clock moved because this was a separate process / load cycle,
    so the reliable conclusion is relative ranking inside each compare run

## 2026-03-23 Small Neural Network Controller Note

- A small neural network is still a plausible future extension, but it is not
  the highest-leverage next step today.
- Reason:
  - the current blocker is not lack of function capacity first
  - it is that we were still repairing the controller's probability semantics
    and runtime tradeoff accounting
- A learned controller would add new engineering costs:
  - dataset curation
  - prompt / model / runtime generalization risk
  - calibration drift
  - harder correctness and interpretability review
- Practical recommendation:
  - keep the controller interpretable and cost-model driven for now
  - only try a tiny MLP scorer after the calibrated expected-cost baseline
    clearly plateaus

## 2026-03-23 Expected-Cost Controller Semantics Addendum

- Re-read the round-level controller math against the acceptance calibration artifact
  semantics.
- Confirmed that the calibration artifact stores cumulative / joint acceptance-style
  probabilities by step, not conditional survival probabilities.
- Upgraded `src/specdec/decoder.py` so the round controller now:
  - treats observed and future step probabilities as cumulative
  - clamps future cumulative acceptance probabilities to be monotone non-increasing
  - computes expected emitted tokens from cumulative rejection mass directly
- Added dedicated regression tests for:
  - cumulative expected-emitted-token math
  - clamping future acceptance estimates against the previous cumulative probability
- Validation:
  - `pytest`
    - pass
  - `ruff check src/specdec tests`
    - pass
- New real-model compare artifact:
  - `outputs/analysis/controller_compare/benchmark_proposal_policy_compare_20260323_022748_249484.json`
- Real-model read-back on the maintained SmolLM2 path:
  - heuristic:
    - `~2.3651 s`
    - `target_calls = 29`
    - `draft_calls = 41`
    - `acceptance = 90.24%`
  - upgraded `best_total_score` controller:
    - `~2.3773 s`
    - `target_calls = 27`
    - `draft_calls = 43`
    - `acceptance = 88.37%`
- Main interpretation:
  - the controller is now more semantically aligned with the calibration data and
    more directly expected-cost based
  - it does reduce target verifies further
  - but on this maintained runtime stack, the saved target work is still eaten back
    by extra draft work often enough that heuristic remains the safer wall-clock
    baseline

## 2026-03-23 Logit-Space Quality Signal Addendum

- Upgraded the round-level controller's observed-quality signal from:
  - additive probability residual
  - to:
    - logit-space posterior shift on future acceptance priors
- The maintained controller still uses the existing knob:
  - `proposal_cost_model_observed_quality_weight`
- But the meaning is now better aligned with calibrated probability shaping:
  - measure observed-vs-prior quality in logit space
  - apply the averaged logit shift to future prior acceptance probabilities
  - clamp the result back into monotone cumulative acceptance form
- Added direct regression coverage for the new math in:
  - `tests/test_decoder_greedy.py`
    - logit-space shift identity
    - updated round-level quality-signal test
- Validation:
  - `pytest`
    - pass
  - `ruff check src/specdec tests`
    - pass
- Real-model sweep artifact:
  - `outputs/analysis/quality_signal_compare_20260323/quality_weight_compare_summary.json`
- Tested weights on the maintained SmolLM2 path:
  - `0.5`
    - controller wall-clock improved over heuristic
  - `1.0`
    - over-discounted and became worse
  - `2.0`
    - also worse
- Confirmed config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv40_quality_0_5_20260323.yaml`
- Confirmed 7-run shared-process artifact:
  - `outputs/analysis/quality_signal_compare_20260323/benchmark_proposal_policy_compare_20260323_024816_729585.json`
- Confirmed read-back:
  - heuristic:
    - `~1.7110 s`
    - `target_calls = 29`
    - `draft_calls = 41`
    - `acceptance = 90.24%`
  - logit-shift quality controller (`weight = 0.5`):
    - `~1.6807 s`
    - `target_calls = 27`
    - `draft_calls = 43`
    - `acceptance = 88.37%`
- Main interpretation:
  - the new quality signal is not just theoretically cleaner; it is now producing a
    real wall-clock improvement against the heuristic baseline on the maintained
    speculative path
  - however, target-only is still faster than both speculative variants on this run
  - so this is a meaningful controller win, but not yet the end-to-end runtime win
    we ultimately want

## 2026-03-23 Quality-Aware Retune Addendum

- Re-probed the maintained quality-aware controller baseline instead of continuing to
  rely on older pre-quality-signal microcost inputs.
- New draft-side read-back:
  - `session_append_token_from_fork`
    - about `30.43 ms`
  - `session_append_tokens_from_fork` for 4 tokens
    - about `31.31 ms`
- Main runtime interpretation from the re-probe:
  - draft single-token continuation is still the dominant marginal proposal cost
  - batched multi-token append remains dramatically cheaper per token
  - so controller tuning should continue to price each extra draft single-token step
    very carefully
- New target verify wrapper read-back:
  - length `1`
    - about `22.08 ms`
  - length `2`
    - about `23.06 ms`
- New probe artifacts:
  - `outputs/analysis/quality_signal_reprobe_20260323/decode_runtime_probe_20260323_030025.json`
  - `outputs/analysis/quality_signal_reprobe_20260323/target_verify_forward_breakdown_probe_20260323_030030.json`
  - `outputs/analysis/quality_signal_reprobe_20260323/target_verify_forward_breakdown_probe_20260323_030035.json`
  - `outputs/analysis/quality_signal_reprobe_20260323/quality_signal_reprobe_summary.json`
- Ran a quality-aware joint search around:
  - `future_token_value_ms`
    - `36`
    - `38`
    - `40`
    - `42`
  - verify schedules:
    - `[18.4525, 22.4525]`
    - `[18.4525, 23.9950]`
    - `[18.4525, 25.9525]`
- Joint-search artifact:
  - `outputs/analysis/quality_aware_joint_search_20260323/benchmark_proposal_policy_joint_search_20260323_030559_515889.json`
- Best point from that grid:
  - `future_token_value_ms = 42.0`
  - verify schedule:
    - `[18.4525, 25.9525]`
- Saved maintained config for that point:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv42_schedule3_quality_0_5_20260323.yaml`
- Follow-up confirmation compare artifact:
  - `outputs/analysis/quality_aware_joint_search_20260323/benchmark_proposal_policy_compare_20260323_030807_458652.json`
- Confirmed read-back on that point:
  - heuristic:
    - `~1.9449 s`
    - `29` target calls
    - `41` draft calls
  - retuned quality-aware controller:
    - `~1.9246 s`
    - `27` target calls
    - `43` draft calls
  - target-only:
    - `~1.8443 s`
- Main interpretation:
  - retuning around the quality-aware controller does help a bit more
  - the controller still wins against heuristic, and the confirmed gain is now about
    `20.2 ms` on this compare
  - but target-only remains materially faster, so the remaining wall-clock gap is
    now more clearly a runtime-side problem than a controller-only problem

## 2026-03-23: `after_full_accept_margin_ms` follow-up did not hold up

- Tested an additional round-controller guardrail:
  - `proposal_cost_model_after_full_accept_margin_ms`
- Intended semantics:
  - after an `after_full_accept` round state, only continue beyond the already
    observed accepted count when the modeled score gain over stopping clears a
    minimum margin
- Why this was worth checking:
  - runtime reprobe still shows draft single-token continuation is expensive
  - trace inspection suggested many controller decisions were effectively a `1 vs 2`
    choice right after a fully accepted round
- First sweep looked only weakly promising at one point:
  - artifact:
    - `outputs/analysis/after_full_accept_margin_guardrail_20260323/after_full_accept_margin_guardrail_summary.json`
  - best-looking point:
    - `margin = 1.0 ms`
- Stronger confirmation compare used the existing shared-process interleaved runner:
  - `warmup_runs = 1`
  - `repeat_runs = 7`
  - artifact:
    - `outputs/analysis/after_full_accept_margin_guardrail_confirm_20260323/benchmark_proposal_policy_compare_20260323_034347_988192.json`
- Confirmed read-back:
  - heuristic:
    - `~1.9412 s`
    - `29` target calls
    - `41` draft calls
  - controller with `after_full_accept_margin_ms = 1.0`:
    - `~1.9737 s`
    - `31` target calls
    - `41` draft calls
  - target-only:
    - `~1.7068 s`
- Paired-cycle delta for controller minus heuristic:
  - mean:
    - `+32.5 ms`
  - median:
    - `+71.2 ms`
  - std:
    - `~81.1 ms`
- Interpretation:
  - the guardrail does suppress some extra continuation
  - but it does so by increasing target verify frequency
  - the saved draft work is smaller than the extra target-side cost
- Decision:
  - do not promote this feature into the maintained controller line
  - keep `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv42_schedule3_quality_0_5_20260323.yaml`
    as the main speculative baseline
  - keep this as a negative result for future controller design reference

## 2026-03-23: `after_full_accept_draft_append_ms` also failed as a scalar fix

- Explored a softer variant of the same idea:
  - instead of a hard guardrail, increase only the modeled draft continuation cost
    for rounds whose previous state is `after_full_accept`
- This path was attractive because the runtime reprobe still says:
  - one extra draft single-token continuation is expensive
  - and many live controller decisions are effectively `1 vs 2` right after a
    fully accepted round
- The relevant controller knob already existed in code:
  - `proposal_cost_model_after_full_accept_draft_append_ms`

### Wide sweep

- Artifact:
  - `outputs/analysis/after_full_accept_draft_append_ms_sweep_20260323/after_full_accept_draft_append_ms_sweep_20260323_035959_325429.json`
- Values tried:
  - `30.43`
  - `32.0`
  - `34.0`
  - `36.0`
- Structural read-back:
  - maintained base controller in this sweep:
    - `27` target calls
    - `43` draft calls
    - `88.37%` acceptance
  - `30.43`:
    - `31` target calls
    - `41` draft calls
    - `82.93%` acceptance
  - `32.0`, `34.0`, `36.0`:
    - all kept pushing the controller toward much more frequent verification
    - the extreme points reached `36` target calls and only `35` draft calls
- Main interpretation:
  - the controller does respond to this pricing change
  - but it responds in the wrong way for end-to-end latency
  - saved draft continuation is outweighed by the extra target verify frequency

### Near-base sweep

- Artifact:
  - `outputs/analysis/after_full_accept_draft_append_ms_near_base_sweep_20260323/after_full_accept_draft_append_ms_near_base_sweep_20260323_041441_467474.json`
- Values tried:
  - `28.0`
  - `28.5`
  - `29.0`
  - `29.5`
- Read-back:
  - `28.0` left the base controller's call counts unchanged
    - `27` target calls
    - `43` draft calls
    - but still did not improve paired wall-clock
  - `28.5+` again pushed the controller toward
    - `31` target calls
    - `41` draft calls
    - `82.93%` acceptance
- So even the gentle, near-base inflation region did not reveal a clean sweet spot.

### Measurement caveat

- These two sweeps used many speculative variants in a single shared-model run.
- Their absolute wall-clock numbers inflated badly relative to the cleaner
  3-scenario compare runner.
- Therefore:
  - do not compare their raw seconds directly against the maintained
    `heuristic vs controller vs target-only` benchmark artifacts
  - do use them for directional conclusions inside each sweep
- The directional result is still stable enough to matter:
  - every tested `after_full_accept_draft_append_ms` point was neutral-to-worse
  - and the worse points all shared the same structural symptom:
    more target verifies, lower acceptance, no compensating runtime win

### Conclusion

- `proposal_cost_model_after_full_accept_draft_append_ms` is not a good scalar
  controller fix for this SmolLM2 HF-native path.
- This closes out another version of the same broad idea:
  - “make after-full-accept continuation more expensive everywhere”
- The next controller-side direction should be more selective than a scalar state
  penalty, for example:
  - richer gap-conditioned continuation valuation
  - or a learned decision rule that only suppresses the truly low-value
    continuation cases

## 2026-03-23: `after_full_accept_draft_append_ms` also did not show a clean win

- I tried a softer variant of the same idea:
  - instead of a hard guardrail, give the round controller a higher
    after-full-accept continuation price by adding an experimental
    `proposal_cost_model_after_full_accept_draft_append_ms`
- Motivation:
  - keep the controller fully in expected-cost mode
  - reduce continuation only when the extra draft work is not worth it
  - avoid the abrupt target-call spike seen with the hard margin guardrail
- Coarse shared-process interleaved sweep artifact:
  - `outputs/analysis/after_full_accept_draft_append_cost_20260323/after_full_accept_draft_append_sweep_summary.json`
- Coarse sweep read-back:
  - maintained baseline controller:
    - `~2.6244 s`
    - `27` target calls
    - `43` draft calls
  - `after_full_accept_draft_append_ms = 29.5`:
    - `~2.9110 s`
    - `31` target calls
    - `41` draft calls
  - `30.5`, `32.0`, `35.0` were all clearly worse, with either much slower wall-clock
    or a strong rise in target calls
- Interpretation from the coarse sweep:
  - raising the after-full-accept continuation price again tends to push the
    controller into more target verifies
  - and that target-side penalty dominates the saved draft continuation work
- I also ran a narrower sweep close to baseline:
  - artifact:
    - `outputs/analysis/after_full_accept_draft_append_cost_20260323/after_full_accept_draft_append_narrow_sweep_summary.json`
- Important caveat:
  - that narrow sweep suffered severe runtime distortion, with target-only and
    speculative wall times jumping to implausibly high values
  - so I do not trust it as an optimization signal
- Decision:
  - do not keep this feature in the working tree
  - do not promote any config using this knob
  - treat this as another negative or inconclusive result in the broader
    “after_full_accept-specific continuation suppression” family
## 2026-03-23 Prompt-Set Proposal-Policy Compare Addendum

- Added a new shared-process interleaved prompt-set compare runner:
  - `benchmark_transformers_proposal_policy_prompt_set_compare_configs(...)`
- Added a matching CLI command:
  - `benchmark-proposal-policy-prompt-set-compare-config`
- New real-model artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323/benchmark_proposal_policy_prompt_set_compare_20260323_081004_437876.json`
- Aggregate prompt-set result on the maintained SmolLM2 path:
  - target-only:
    - `2.114285 s`
  - heuristic:
    - `2.240310 s`
  - gain-vs-stop:
    - `1.886922 s`
  - runtime-aligned:
    - `1.999802 s`
- Ranking:
  - `gain_vs_stop` beat `runtime_aligned`, and both beat the heuristic baseline
- Prompt-level winner counts:
  - `gain_vs_stop`:
    - `8 / 10`
  - `runtime_aligned`:
    - `2 / 10`
- Structural interpretation:
  - on this stack, the best wall-clock policy is still the one that suppresses
    draft continuation most effectively, even if it accepts slightly more target
    verify frequency
- Important correctness caveat surfaced by the broader compare:
  - all speculative variants matched target-only on only `6 / 10` prompts
  - the same four prompts mismatched across all variants
- Working conclusion:
  - the new prompt-set runner is a better benchmark than the earlier single-prompt
    compare
  - but the current broad wall-clock win should not be treated as final until the
    prompt-set correctness gap is understood

## 2026-03-23 Prompt-Set Mismatch Root-Cause Addendum

- Direct single-prompt reproduction confirmed the mismatch is not created by the
  prompt-set compare runner itself.
- The mismatch source is the maintained HF-native greedy speculative path, not the
  exact full-forward target-only reference.
- Two distinct failure modes are now confirmed:
  - live target-session drift on:
    - `prompt_3`
    - `prompt_6`
    - `prompt_9`
  - fresh multi-token cached verify mismatch on:
    - `prompt_10`
- Key evidence:
  - for `prompt_3`, `prompt_6`, `prompt_9`:
    - exact prefix and live logical prefix match
    - fresh cached verify matches exact
    - live cached verify does not
  - for `prompt_10`:
    - fresh cached verify already disagrees with exact on the mismatch round
    - live cached verify matches that same fresh cached answer
- Root-cause note:
  - `.codex/research/prompt_set_mismatch_root_cause_20260323.md`
- New follow-up compare artifact on current HEAD:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_followup/benchmark_proposal_policy_prompt_set_compare_20260323_090658_881900.json`
- Follow-up aggregate ranking stayed stable:
  - `gain_vs_stop`
  - `runtime_aligned`
  - `heuristic`
- Follow-up correctness also stayed stable:
  - `6 / 10` prompt matches for each speculative variant
- Additional engineering fix:
  - hardened `src/specdec/cli.py::_print_json_payload(...)` against Windows
    `UnicodeEncodeError`
  - added regression coverage in `tests/test_cli.py`

## 2026-03-23 Dual Correctness Reporting Addendum

- The benchmark layer now reports prompt-set correctness against both target-only
  reference kernels at the same time:
  - `exact_full_forward`
  - `incremental_cached`
- This was added specifically to separate two very different failure classes:
  - reference-kernel mismatch
  - live maintained-session drift
- Engineering design:
  - keep the existing top-level correctness booleans and prompt-set aggregates as
    backward-compatible aliases for the primary reference kernel selected by
    `resolve_target_only_reference_kernel(...)`
  - add:
    - `reference_kernel`
    - `by_reference_kernel`
  - do this both for:
    - single-run benchmark correctness payloads
    - prompt-set per-prompt correctness payloads
    - prompt-set aggregate correctness payloads
- Practical consequence:
  - future prompt-set compare runs can say whether a mismatch is:
    - wrong only against `exact_full_forward`
    - wrong only against `incremental_cached`
    - wrong against both
  - without having to re-run ad hoc probes just to understand what the benchmark
    correctness field meant
- CLI follow-up:
  - `benchmark-proposal-policy-prompt-set-compare-config` now prints both
    reference summaries instead of only one flattened correctness row
- Important non-goal:
  - this change does not repair the maintained greedy speculative path itself
  - it improves diagnostic quality so the remaining target drift / cached-verify
    bugs can be analyzed without semantic ambiguity

## 2026-03-23 Dual-Correctness Real-Model Follow-Up

- Re-ran the real-model three-way prompt-set compare after landing dual-reference
  correctness reporting.
- New artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_dual_correctness/benchmark_proposal_policy_prompt_set_compare_20260323_093811_651432.json`
- Aggregate wall-clock ranking remained stable:
  - `gain_vs_stop`
  - `runtime_aligned`
  - `heuristic`
- Aggregate times on this run:
  - target-only:
    - `1.713223 s`
  - heuristic:
    - `1.772592 s`
  - gain-vs-stop:
    - `1.536774 s`
  - runtime-aligned:
    - `1.624983 s`
- New correctness read-back:
  - against `exact_full_forward`
    - heuristic:
      - `6 / 10`
    - gain-vs-stop:
      - `6 / 10`
    - runtime-aligned:
      - `6 / 10`
  - against `incremental_cached`
    - heuristic:
      - `4 / 10`
    - gain-vs-stop:
      - `3 / 10`
    - runtime-aligned:
      - `3 / 10`
- This confirms the benchmark split was worth doing:
  - the exact-baseline mismatch set remains the old core set
  - but the incremental-cached reference disagrees with speculative even more often

## 2026-03-23 Target-Only Exact-vs-Incremental Prompt Split

- Direct target-only comparison on the same 10-prompt file showed:
  - `exact_full_forward` and `incremental_cached` match on:
    - `prompt_5`
    - `prompt_8`
    - `prompt_9`
  - they differ on:
    - `prompt_1`
    - `prompt_2`
    - `prompt_3`
    - `prompt_4`
    - `prompt_6`
    - `prompt_7`
    - `prompt_10`
- Practical interpretation:
  - `prompt_9` remains the cleanest live speculative drift case because the two
    target-only references agree there
  - `prompt_1`, `prompt_2`, `prompt_4`, `prompt_7` are not good primary bug-fix
    targets for the speculative path because target-only reference ambiguity is
    already present before speculative decoding enters the picture

## 2026-03-23 Live Drift Deep-Dive on `prompt_9`

- Added a one-off live-vs-fresh prepare probe around
  `SpeculativeDecoder._prepare_target_cached_batched_round(...)`.
- Key result:
  - the first live/fresh divergence occurs exactly on mismatch round `12`
  - before that round, all earlier cached-batched verify calls matched fresh
    recomputation from the same session prefix
- Observed round state at first divergence:
  - session prefix length:
    - `31`
  - verification prefix length:
    - `32`
  - deferred target token:
    - `20931`
  - proposed ids:
    - `[198, 29]`
  - live argmaxes:
    - `[198, 29, 1413]`
  - fresh argmaxes from the same prefix:
    - `[198, 29, 37140]`
- Important interpretation:
  - this is not gradual drift visible from round `0`
  - the live cache remains aligned until a specific later round, then diverges
    while the logical prefix and current next-token argmax are still consistent
  - the corruption is therefore in maintained cached state, not in the logical
    prefix bookkeeping

## 2026-03-23 Negative Experiments on Target Drift Repair

- Tried a code-path spike that forced cached-batched greedy verify to use a forked
  verification session instead of mutating the live rewindable target session.
- Result:
  - no improvement on real-model spot checks for:
    - `prompt_3`
    - `prompt_6`
    - `prompt_9`
    - `prompt_10`
- Decision:
  - reverted this spike
  - do not keep the extra maintenance surface in the mainline

- Tried a one-off runtime experiment that refreshed the target session from
  `prefix_token_ids` before each cached-batched verify call.
- Result on the four key prompts:
  - `prompt_6`
    - repaired against `exact_full_forward`
  - `prompt_9`
    - repaired against both references
  - `prompt_3`
    - did not repair
  - `prompt_10`
    - did not repair
- Interpretation:
  - there is real evidence that some live-drift cases can be repaired by
    rebuilding target cache state from prefix
  - but this is not a universal fix for the full mismatch set
  - so the next fix should be more selective than “refresh every round”

## 2026-03-23 Selective Refresh Attempt On Live Cache Corruption

- Implemented and tested a narrower repair attempt on the maintained HF-native
  greedy cached-batched path:
  - only refresh the target verification session from
    `target_session.prefix_token_ids`
  - only when:
    - deterministic greedy verify is active
    - target cache supports rewind
    - `deferred_target_token_id is not None`
- Important engineering detail from the spike:
  - a refresh is not useful if the refreshed verification session is only used
    transiently for logits
  - to affect later rounds, the refreshed verification session must also be
    allowed to become the new maintained live target session after verify

### Real-model spot check

- On the four key prompts:
  - `prompt_3`
    - still mismatched
  - `prompt_6`
    - repaired against `exact_full_forward`
  - `prompt_9`
    - repaired against both references
  - `prompt_10`
    - still mismatched

### Prompt-set compare outcome

- Compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_selective_refresh/benchmark_proposal_policy_prompt_set_compare_20260323_100940_165894.json`
- Aggregate correctness vs `exact_full_forward`:
  - heuristic:
    - stayed at `6 / 10`
  - gain-vs-stop:
    - improved to `7 / 10`
  - runtime-aligned:
    - stayed at `6 / 10`
- But the fix was not monotone:
  - newly repaired:
    - `prompt_6`
    - `prompt_9`
  - newly broken:
    - `prompt_1`
    - `prompt_7`
    - and for some variants also `prompt_1`

### Runtime cost

- The selective refresh materially increased target-side work.
- Example aggregate read-back on the prompt-set run:
  - target-only:
    - `64` target calls
  - heuristic:
    - `62` target calls
  - gain-vs-stop:
    - `69` target calls
  - runtime-aligned:
    - `65` target calls
- This defeats one of the core goals of speculative decoding on this stack.

### Decision

- Reverted the selective-refresh code spike.
- Rationale:
  - it repairs some live-drift cases
  - but introduces new regressions on other prompts
  - and it materially worsens target-call and wall-clock economics
- Current conclusion:
  - the repository should not keep this workaround in mainline form
  - the remaining live cache corruption bug likely needs a more precise root-cause
    fix than “refresh when deferred token exists”
- 2026-03-23 action-selector audit:
  - the current learned `learned_total_length` controller is a regressor over
    per-candidate utility values, not a decision-level selector
  - the existing grouped-by-decision total-length examples should be reusable
    for a selector because every decision already contains the full candidate set
- the smallest coherent refactor is likely:
  - keep the same feature rows per candidate
  - derive one action label per decision
  - train a model that scores all candidates within the decision and selects
      the labeled action directly
  - runtime integration should move from "score every candidate independently"
    toward "ask artifact for selected total length / action" to reduce semantic
    mismatch between training and inference

## 2026-03-23 Action-selector implementation result

- The planned refactor is now implemented.
- Added a new total-length training style:
  - `training_style = "action_selector"`
- The chosen implementation keeps the existing candidate-row representation and
  trains a decision-level selector by:
  - grouping candidate rows by `decision_id`
  - scoring all candidates in the group
  - optimizing grouped cross-entropy against the oracle best total length
- New learned artifact mode:
  - `prediction_mode = "candidate_action_logit"`
- Runtime compatibility is preserved:
  - old `candidate_utility_ms` artifacts still work
  - both artifact styles now flow through:
    - `score_total_length_candidate(...)`
    - `select_total_length_candidate(...)`
- Important semantic fix:
  - `proposal_cost_model_margin_ms` only makes sense for utility-valued
    `candidate_utility_ms` artifacts
  - it is now bypassed for `candidate_action_logit` artifacts because selector
    logits are relative preferences, not millisecond gains
- Added tests for:
  - action-selector fit / save / load
  - round-level runtime selection with `candidate_action_logit`
  - round-start `target_only` gating with `candidate_action_logit`
  - fit-config plumbing of `total_length_training_style`
- Validation:
  - `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_learned_controller.py tests/test_decoder_greedy.py tests/test_benchmarking.py tests/test_config_loader.py -q`
    - `124 passed`
- Follow-up still pending:
  - train a real-model selector artifact
  - run at least one maintained compare/smoke on the new path

## 2026-03-23 Real-model action-selector smoke result

- That pending follow-up is now complete.
- Trained a real-model selector artifact on the maintained SmolLM2 path with:
  - `target_mode = runtime_aligned`
  - `training_style = action_selector`
  - `model_type = mlp`
  - 48-prompt large training file
- New artifact:
  - `outputs/analysis/learned_round_controller_action_selector_20260323/learned_round_controller_artifact_20260323_185256_070225.json`
- Artifact confirms:
  - `prediction_mode = candidate_action_logit`
- Key fit metrics:
  - `validation_selection_accuracy = 0.710526`
  - `validation_policy_gain_ms = 0.631156`
  - `validation_regret_ms = 7.045379`
- Held-out 24-prompt compare against:
  - gap-heuristic baseline
  - maintained `best_total_quality` controller
  - old runtime-aligned learned regressor
- Aggregate ranking on that smoke compare:
  1. `runtime_aligned_action_selector`
  2. `best_total_quality`
  3. `heuristic`
  4. `runtime_aligned_regressor`
- Aggregate wall times:
  - `target_only = 1.7182 s`
  - `runtime_aligned_action_selector = 1.9450 s`
  - `best_total_quality = 1.9534 s`
  - `heuristic = 1.9703 s`
  - `runtime_aligned_regressor = 1.9894 s`
- Aggregate call pattern suggests where the win came from:
  - old regressor:
    - `44` target calls
    - `44` draft calls
  - action selector:
    - `41` target calls
    - `44` draft calls
  - the selector improved over the regressor mainly by reducing target verify
    frequency without paying extra draft work
- Relative to `best_total_quality`, the selector traded:
  - slightly more target calls:
    - `41 vs 40`
  - materially fewer draft calls:
    - `44 vs 49`
  - and ended slightly faster overall
- Important limitation remains:
  - exact-full-forward prompt matches stayed only at `15 / 24`
  - this is better than `best_total_quality` (`14 / 24`) but not better than the
    old regressor in a meaningful way
  - `target_only` is still clearly faster than every speculative variant
- Current conclusion:
  - the decision-level action selector is a real controller improvement
  - but the repo's central bottleneck is still the maintained runtime path, not
    the absence of a better controller objective

## 2026-03-23 Wall-Clock-Aligned Total-Length Target Mode

- Added a new learned total-length target mode:
  - `wall_clock_aligned`
- This target is more direct than the existing `runtime_aligned` mode:
  - `runtime_aligned` still scores candidates as
    `emitted_tokens * future_token_value_ms - speculative_runtime_ms`
  - `wall_clock_aligned` instead uses realized gain against a target-only
    wall-clock baseline:
    - `candidate_realized_wall_clock_gain_vs_target_only_ms`
    - baseline:
      - `realized_emitted_tokens * target_only_step_ms`
    - speculative runtime:
      - `realized_future_draft_runtime_ms + realized_verify_runtime_ms`
- Important engineering choice:
  - during
    `fit_transformers_learned_round_controller_config(...)`
  - when `total_length_target_mode = wall_clock_aligned`
  - the fit pipeline now measures `target_only_step_ms` on the same prompt set
    before building controller examples
  - that measured value is injected into the collection decode config via
    `proposal_cost_model_target_only_step_ms`
- This closes an earlier gap in the supervision story:
  - previously, the learned objective still depended on a controller-side proxy
    (`future_token_value_ms`)
  - now we can train against a value that is anchored to the actual target-only
    wall-clock baseline used on the same prompt set
- Dataset/reporting improvements landed together:
  - learned total-length examples now record:
    - `candidate_realized_target_only_baseline_ms`
    - `candidate_realized_wall_clock_runtime_ms`
    - `candidate_realized_wall_clock_gain_vs_target_only_ms`
  - fit payloads now record:
    - `target_only_step_measurement`
    - `collection_summary.target_only_step_ms_for_fit`
    - `collection_summary.target_only_step_ms_source`
  - dataset payload objective naming now includes:
    - `total_length_wall_clock_aligned`
- Validation:
  - `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
    - `175 passed`
  - `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
    - passed

## 2026-03-23 Wall-Clock-Aligned Action-Selector Real-Model Follow-up

- Trained a real-model `wall_clock_aligned` learned total-length action selector on the
  maintained SmolLM2 line.
- New fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323/learned_round_controller_artifact_20260323_211410_230811.json`
- New maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_wall_clock_aligned_large_train_round_start_gate_20260323.yaml`
- Important measured runtime constant:
  - `proposal_cost_model_target_only_step_ms = 34.642247`
- Fit summary:
  - `validation_selection_accuracy = 0.873494`
  - `validation_policy_gain_ms = 0.0`
  - `validation_regret_ms = 1.451379`
- Held-out 24-prompt compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_212949_356853.json`
- Aggregate wall times:
  - `target_only = 2.5720 s`
  - `runtime_aligned_action_selector = 3.4325 s`
  - `heuristic = 3.4484 s`
  - `wall_clock_aligned_action_selector = 3.4515 s`
  - `best_total_quality = 3.4916 s`
- Aggregate call pattern:
  - runtime-aligned action selector:
    - `41` target calls
    - `44` draft calls
  - wall-clock-aligned action selector:
    - `46` target calls
    - `37` draft calls
- Correctness against `exact_full_forward`:
  - heuristic:
    - `17 / 24`
  - runtime-aligned action selector:
    - `15 / 24`
  - wall-clock-aligned action selector:
    - `13 / 24`
- Current interpretation:
  - the new objective makes the selector more conservative
  - it suppresses draft continuation, but gives back too much target verify work
  - on this maintained stack it is not better than the existing
    `runtime_aligned_action_selector`

## 2026-03-24 Cost-Sensitive Action-Selector Follow-up

- Added a new learned total-length training style:
  - `action_selector_cost_sensitive`
- This keeps the same runtime artifact shape:
  - `prediction_mode = candidate_action_logit`
- But replaces grouped cross-entropy with an expected-regret loss over the
  decision's candidate actions.

### `wall_clock_aligned + action_selector_cost_sensitive`

- Fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_cost_sensitive_20260323/learned_round_controller_artifact_20260323_233132_983906.json`
- Fit read-back:
  - `validation_selection_accuracy = 0.996988`
  - `validation_policy_gain_ms = 0.0`
  - `validation_regret_ms = 0.012501`
- Prompt-set compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_cost_sensitive_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_234757_499723.json`
- Real-model result:
  - aggregate wall time:
    - `3.719 s`
  - target calls:
    - `64`
  - draft calls:
    - `64`
  - acceptance:
    - `75.00%`
- Interpretation:
  - this collapsed toward an almost single-step policy
  - it paid draft cost while also giving back nearly all target-call savings

### `runtime_aligned + action_selector_cost_sensitive`

- Fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_cost_sensitive_20260323/learned_round_controller_artifact_20260323_235451_617007.json`
- Fit read-back:
  - `validation_selection_accuracy = 0.683735`
  - `validation_policy_gain_ms = 0.0`
  - `validation_regret_ms = 3.069432`
  - `validation_selected_target_ms = 0.0`
- Prompt-set compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_runtime_aligned_cost_sensitive_action_selector/benchmark_proposal_policy_prompt_set_compare_20260324_000753_011667.json`
- Real-model result:
  - aggregate wall time:
    - `3.077 s`
  - target calls:
    - `57`
  - draft calls:
    - `53`
- Interpretation:
  - this also became too conservative and clearly lost to the maintained
    `runtime_aligned_action_selector`

### Stable conclusion

- Pure expected-regret training is not the right next controller objective on this
  maintained stack.
- The likely next move is a hybrid objective:
  - keep grouped cross-entropy as an anchor
  - add a smaller regret-aware regularizer

## 2026-03-24 Hybrid Action-Selector Follow-up

- Added a new learned total-length training style:
  - `action_selector_hybrid`
- Loss design:
  - grouped action-selection cross-entropy
  - plus `selector_regret_weight * expected_regret`
- Default regret weight wired through CLI / benchmarking / artifact metadata:
  - `0.05`

### Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest tests/test_learned_controller.py tests/test_benchmarking.py -q`
  - `40 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `179 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

### `runtime_aligned + action_selector_hybrid(weight=0.05)`

- Fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_artifact_20260324_004455_842194.json`
- Fit read-back:
  - `validation_selection_accuracy = 1.0`
  - `validation_policy_gain_ms = 0.0`
  - `validation_regret_ms = 0.0`
- Maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_hybrid_regret_0_05_large_train_round_start_gate_20260324.yaml`
- Prompt-set compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_runtime_aligned_hybrid_0_05/benchmark_proposal_policy_prompt_set_compare_20260324_010451_520871.json`
- Aggregate result:
  - `target_only = 2.320 s`
  - `runtime_aligned_action_selector = 3.069 s`
  - `runtime_aligned_action_selector_hybrid_0_05 = 3.070 s`
  - `heuristic = 3.078 s`
  - `best_total_quality = 3.102 s`
- Aggregate call pattern:
  - `runtime_aligned_action_selector`
    - `41` target calls
    - `44` draft calls
  - `runtime_aligned_action_selector_hybrid_0_05`
    - `46` target calls
    - `37` draft calls
- Correctness against `exact_full_forward`:
  - `runtime_aligned_action_selector`
    - `15 / 24`
  - `runtime_aligned_action_selector_hybrid_0_05`
    - `13 / 24`

### Key diagnosis

- The runtime-aligned training set is almost completely stop-dominated:
  - `best_total_length_histogram = {1: 1328, 2: 3}`
- That means the hybrid objective still sees almost no positive supervision for
  speculative continuation.
- The regret regularizer therefore reinforces the conservative solution instead
  of fixing it.

### Stable conclusion

- `action_selector_hybrid(weight=0.05)` does not improve the maintained line.
- The next higher-value step is not a tiny weight sweep.
- The next higher-value step is to fix the supervision / action-distribution
  problem:
  - rebalanced labels
  - cost-aware class weighting
  - richer action sets

### Current-workspace rerun

- Re-ran the same `runtime_aligned + action_selector_hybrid(weight=0.05)` line
  after the code landed cleanly in the current workspace.
- New fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_artifact_20260324_004646_323555.json`
- New compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_runtime_aligned_hybrid/benchmark_proposal_policy_prompt_set_compare_20260324_011559_602649.json`
- Rerun aggregate result:
  - `target_only = 1.923 s`
  - `runtime_aligned_action_selector = 2.395 s`
  - `runtime_aligned_action_selector_hybrid_0_05 = 2.401 s`
  - `best_total_quality = 2.431 s`
  - `heuristic = 2.458 s`
- Rerun call pattern:
  - maintained selector:
    - `41` target calls
    - `44` draft calls
  - hybrid:
    - `46` target calls
    - `37` draft calls
- Rerun correctness stayed worse for hybrid:
  - maintained selector:
    - `15 / 24`
  - hybrid:
    - `13 / 24`
- Also tested `selector_regret_weight = 0.01` on fit only:
  - `validation_selection_accuracy = 0.990964`
  - `validation_policy_gain_ms = 0.0`
  - `validation_regret_ms = 0.011591`
- Stable lesson from the rerun:
  - the earlier negative conclusion was not a one-off noisy run
  - a lighter regret weight does not fix the stop-dominated supervision

## 2026-03-24 No Round-Start Target-Only Gate Follow-up

- Tested the user's hypothesis by disabling only:
  - `proposal_cost_model_round_start_target_only_gate`
- New maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_no_round_start_gate_20260324.yaml`
- New fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_no_round_start_gate_20260324/learned_round_controller_artifact_20260324_013159_246927.json`
- New compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_no_round_start_target_only_gate/benchmark_proposal_policy_prompt_set_compare_20260324_014922_148542.json`

### Important clarification

- The main `learned_total_length` selector does not include `target_only = 0`.
- The explicit `target_only` candidate only appears in the
  `round_start_target_only_gate` branch.
- So this experiment removes the extra round-start abstain path, not the main
  stop-vs-continue candidate at `observed_count`.

### Key fit read-back

- `validation_selection_accuracy = 0.692771`
- `validation_policy_gain_ms = 0.419780`
- `validation_regret_ms = 7.424613`

### Key dataset diagnosis

- The no-gate training set is close to balanced:
  - `best_total_length_histogram = {1: 669, 2: 662}`
- This is much healthier than the stop-dominated lines we were worried about.

### Aggregate compare result

- `target_only = 1.649 s`
- `runtime_aligned_action_selector_no_target_only_gate = 1.964 s`
- `runtime_aligned_action_selector_gate_on = 2.017 s`
- `best_total_quality = 2.018 s`
- `heuristic = 2.025 s`

### Aggregate call pattern

- gate-on maintained selector:
  - `39` target calls
  - `47` draft calls
  - `63.83%` acceptance
- no-target-only-gate selector:
  - `37` target calls
  - `48` draft calls
  - `66.67%` acceptance

### Correctness against `exact_full_forward`

- gate-on maintained selector:
  - `15 / 24`
- no-target-only-gate selector:
  - `16 / 24`

### Stable conclusion

- Disabling the extra round-start `target_only` gate is a real improvement.
- It gives the current best maintained learned-selector line.
- The remaining optimization work should now build on this no-gate baseline.
