# Speculative Decoding Mini 开发复盘（二）
## 从 Correctness 恢复到 Wall-Clock 性能探索

## 1. 这份文档的定位

这份文档是上一份复盘文档 [development_retrospective_20260321.md](/d:/Code/python/Speculative%20Decoding/.codex/research/development_retrospective_20260321.md) 的续篇。

上一份文档主要讲清楚了前半段工作：

- 项目为什么这样设计
- toy backend 和 HF backend 是怎么搭起来的
- Qwen 路径为什么不适合当前 `transformers` 语义下的 cached batched verify
- 为什么后来切到 SmolLM2 做 attention-only probe
- 为什么 greedy 路径最后需要做 deterministic verify/correct
- 如何把 correctness 恢复到和 `target-only exact/full-forward` 一致

这份续篇关注的是后半段工作，也就是我们在“已经恢复 correctness、也已经把 target calls 压下去”之后，为什么 wall-clock 依然明显慢于 `target-only`，以及我们是如何一步一步定位、修正、再验证的。

这份文档会重点回答下面几个问题：

1. 当时我们已经处在什么状态，为什么会把重心转到性能问题上。
2. 我们是如何构建 profiling 和 benchmark 基础设施的。
3. 我们如何区分“代码写得不好导致的慢”与“这条 runtime/backend 天生就慢”。
4. 每一轮优化具体改了什么，为什么改，效果如何。
5. 哪些问题已经解决，怎么解决的。
6. 哪些问题仍然没有解决，为什么没有解决。
7. 如果后面你要继续学习或扩展这条路线，建议按什么顺序看。

---

## 2. 续篇开始时的项目状态

在进入这份文档涉及的阶段之前，项目已经达成了几个非常关键的里程碑：

- `SpeculativeDecoder` 主流程已经完整可运行。
- `BigramModelAdapter` 已经把算法 correctness 在 toy 场景下锁住。
- `HFModelAdapter` 已经能跑真实模型。
- SmolLM2 路径已经验证：
  - `single-token cached append` 和 `full forward` 对齐；
  - `multi-token cached verify` 和 `full forward` 对齐。
- `target-only` 基线已经切到 `exact_full_forward`，不再用有歧义的旧基线。
- `greedy` 路径已经实现了 deterministic verify/correct：
  - accept iff `draft_token == argmax(target_logits)`
  - reject 时直接发 `argmax(target_logits)`
- correctness 已经恢复为 exact match：
  - `token_ids_match = true`
  - `generated_text_match = true`
  - `full_text_match = true`
- target calls 已经压下去：
  - 比如在一条关键 SmolLM2 cached-batched 路径上，`64 -> 32`，后来又进一步做到 `64 -> 17`

但是，一个更棘手的问题出现了：

- correctness 虽然恢复了；
- target calls 虽然下降了；
- wall-clock 依然明显慢于 `target-only`。

这意味着我们已经不能再用“算法不对”或者“target verify 没压下去”来解释性能问题了。
从这个节点开始，问题正式转变成一个性能工程问题：

- 慢，究竟慢在哪里？
- 是 Python 层面的问题，还是 GPU forward 本身的问题？
- 是实现上的浪费，还是这条 runtime 路径本来就不适合 speculative？

---

## 3. 这一阶段的总目标

这一阶段的总目标不是“盲目追求更快”，而是把性能问题拆解清楚。

具体来说，我们想做四件事：

1. 先把 wall-clock 拆成可观测的内部步骤，而不是靠猜。
2. 区分“实现税”和“算法/后端天然成本”。
3. 先做低风险、证据明确的优化。
4. 如果一条优化路线最终不成立，要留下清楚的失败结论，而不是模糊地说“试过但没用”。

这也是为什么这一阶段会非常强调：

- profiling
- benchmark 方法学
- artifact 留存
- discarded artifact 标记
- “什么结论可信，什么结论不可信”的明确边界

---

## 4. 第一轮：先把 Profiling 基础设施搭起来

### 4.1 为什么先做 profiling

在没有 profiling 之前，我们虽然知道 speculative 比 `target-only` 慢，但这只是宏观现象。

如果没有更细的拆解，就会陷入几种低质量判断：

- 可能是 `sampling` 太慢；
- 可能是 Python 循环太慢；
- 可能是 cache 没用好；
- 可能是 target verify 还是太贵；
- 也可能是 draft 太慢。

这些猜测都可能有一点点道理，但如果没有量化，优化就会变成“拍脑袋调代码”。

### 4.2 具体怎么做的

我们新增了一个 profiling 模块：

- [profiling.py](/d:/Code/python/Speculative%20Decoding/src/specdec/profiling.py)

设计原则是：

- profiling 是 opt-in 的，不影响普通运行；
- 用装饰器记录：
  - `call_count`
  - `total_wall_time_sec`
  - `self_wall_time_sec`
- 支持嵌套统计，避免父函数把子函数时间全部吞掉；
- 对真正的 GPU leaf forward 强制 CUDA synchronize，使 step-level timing 有意义。

接着我们把关键路径都打了点：

- `decoder.generate`
- `decoder.propose`
- `decoder.advance_draft_after_rejection`
- `decoder.advance_target_after_commit`
- `autoregressive` 路径
- `HFModelAdapter` 与 `HFModelSession` 的 forward 相关函数

然后在 CLI 中新增了：

- `profile-config`

相关文件包括：

- [cli.py](/d:/Code/python/Speculative%20Decoding/src/specdec/cli.py)
- [benchmarking.py](/d:/Code/python/Speculative%20Decoding/src/specdec/benchmarking.py)

### 4.3 第一轮 profile 发现了什么

第一轮关键 artifact：

- [profile_20260321_180136.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_180136.json)

关键结论非常清晰：

- `target-only` 的 wall-clock 几乎完全由 `hf.forward_causal_lm` 主导；
- `speculative` 也是一样；
- speculative 慢，不是因为某个小 Python helper 神秘地吃掉了时间；
- 主要原因是 speculative 一共发了更多 forward。

当时最重要的读数是：

- `target-only`
  - wall time 约 `1.926 s`
  - 几乎 `95.56%` 在 `hf.forward_causal_lm`
- `speculative`
  - wall time 约 `5.067 s`
  - 几乎 `95.42%` 在 `hf.forward_causal_lm`
  - 总 forward 数约 `125`
  - 而 `target-only` 只有 `64`

这一步的意义非常大，因为它直接排除了一个常见误区：

- 问题主因不是 `sampling.distribution_from_logits`
- 也不是 `sampling.sample_token`
- 也不是 `rewind`
- 更不是 trace / metrics 这种外围 bookkeeping

真正的故事是：

- speculative 路径虽然减少了 target calls；
- 但 draft 侧 proposal、replay、以及 target session refresh 带来了大量额外 forward；
- 总 forward 开销更大，wall-clock 自然更慢。

---

## 5. 第二轮：先区分哪些是“天然成本”，哪些是“实现税”

### 5.1 为什么要做这一步

知道“慢在 forward”还不够，因为 forward 慢也有两类：

1. 本来就该花的时间
2. 我们自己实现方式带来的额外浪费

如果不区分这两类，很容易优化错方向。

### 5.2 我们当时怎么分类

基于第一轮 profiling，我们把成本分成了三类。

第一类：天然成本

- target-only 本来就要不断 full forward
- target batched verify 也不是零成本
- speculative 运行 draft 本来就会多出一部分开销

第二类：正确性税

- 为了 correctness，target cached-batched greedy 路径上曾经需要频繁 refresh target session
- 这不是“写得烂”，而是一个 correctness workaround

第三类：实现税

- draft replay after rejection
- proposal session 的 fork / deepcopy cache
- 不必要的 CPU logits 物化
- 不必要的 clone
- benchmark 方法本身带来的噪声

### 5.3 这一步的工程意义

这一步其实是在建立优化优先级：

- 先打实现税
- 再尝试减少 correctness 税
- 最后如果还不够，再怀疑 runtime/backend 本身

这也是后面一系列优化尝试的顺序来源。

---

## 6. 第三轮：优化 Draft Replay After Rejection

### 6.1 问题是什么

在 rejection 发生时，旧实现会让 committed `draft_session` 重新 replay：

- 已接受的 draft tokens
- 然后再 append correction token

这意味着：

- 这些 token 明明刚刚在 `proposal_session` 上已经走过一遍；
- 但 rejection 后又在 committed draft session 上再走一遍。

这是一种很典型的实现层浪费。

### 6.2 具体怎么改的

核心改动在：

- [decoder.py](/d:/Code/python/Speculative%20Decoding/src/specdec/decoder.py)

思路是：

- `_propose(...)` 返回 proposal-side 的 logits history；
- 在 rejection 时，如果 proposal session 支持 rewind：
  - 直接 rewind proposal session 到 accepted prefix；
  - 复用 proposal-side cache；
  - 只 append correction token；
- 非 rewindable session 才走旧的 replay fallback。

### 6.3 怎么验证

我们做了几件事：

- 补 toy regression test，锁住 draft call 数的变化
- 重新跑：
  - `ruff check src/specdec tests`
  - `pytest tests`
  - benchmark
  - profile

关键 artifact：

- [benchmark_20260321_182253.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_182253.json)
- [profile_20260321_182337.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_182337.json)

### 6.4 结果如何

这轮优化是真正有效的。

主要改善包括：

- `draft_model_calls`
  - `93 -> 80`
- speculative 总 forward 数
  - `125 -> 112`
- `decoder.advance_draft_after_rejection`
  - 大约 `905.1 ms -> 354.7 ms`

这说明原先的 draft replay 确实是实打实的实现税，而不是“看起来可疑但其实占比很小”。

### 6.5 但为什么还不够

虽然 rejection recovery 成本明显下降了，但 speculative 还是慢。

新的 profile 显示：

- 主要瓶颈仍然是 draft proposal 本身；
- `hf.session.append_token` 仍然很重；
- target session refresh 仍然是一个不小的 correctness 税。

这一步的结论是：

- draft replay 是必须修的；
- 但它不是最终的大头；
- 继续优化必须进入 target refresh 问题。

---

## 7. 第四轮：把 Target Session Refresh 改成 Deferred Target Token

### 7.1 问题是什么

在 cached-batched greedy 路径里，为了 correctness，我们当时每轮在提交 correction 或 extra token 后，会 refresh target session。

为什么这么做？

- 因为之前已经观察到 repeated single-token target append 会跨轮 drift；
- 而 multi-token cached verify 在 SmolLM2 上是对齐的。

所以旧策略是对的，但代价很高：

- 每轮结束后多做一次 `start_session(full_ids)`；
- 这直接增加了 target 侧额外 forward。

### 7.2 新思路是什么

我们当时没有直接冒险把 refresh 改成普通 `append_token(...)`，因为那会重新回到已知 drift 风险。

新的思路更保守，也更工程化：

- 不在本轮末尾立刻 materialize 最后那个 committed target token；
- 把它延迟到下一轮；
- 下一轮把它作为 deferred token，和 proposal 一起喂进 `append_tokens(...)`；
- 这样 target path 尽量保持在“已经 probe 过、语义更可信”的 batched verify 轨道上。

### 7.3 具体改了什么

关键 helper 包括：

- `_prepare_target_cached_batched_round(...)`
- `_advance_target_session_after_commit(...)`

主改动仍在：

- [decoder.py](/d:/Code/python/Speculative%20Decoding/src/specdec/decoder.py)

### 7.4 如何验证

验证非常严格，因为这一步一旦做错，容易 silent drift：

- 重新跑 `ruff`
- 重新跑 `pytest`
- 跑单次 benchmark
- 跑多次 benchmark
- 跑 sequential profile

关键 artifact 包括：

- [benchmark_20260321_183847.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_183847.json)
- [benchmark_20260321_184026.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_184026.json)
- [profile_20260321_184159.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_184159.json)

### 7.5 结果如何

这轮优化在 target 侧非常成功。

最关键的结果是：

- correctness 仍然 exact
- `target_model_calls`
  - `32 -> 17`
- `tokens_per_target_call`
  - `2.0 -> 3.765` 左右
- `hf.adapter.start_session`
  - 从大热点基本退出

在 profile 上，之前最显眼的 target refresh 成本几乎消失了。

### 7.6 为什么 wall-clock 还是没赢

这一步的结果很重要，因为它说明：

- target 端“看起来可疑”的 correctness workaround 的确有真实开销；
- 但是把它拿掉之后，wall-clock 仍然没有赢。

换句话说：

- target refresh 是真问题；
- 但不是最大问题。

新的主瓶颈已经非常明确：

- `decoder.propose`
- `hf.session.append_token`

也就是 draft 侧 eager single-token decode latency。

---

## 8. 第五轮：修正 Benchmark 方法学，先让测量可信

### 8.1 为什么这一步很重要

当时一个新问题出现了：

- 不同 benchmark 结果之间有时会出现“gamma=2 更好”和“gamma=4 更好”的摇摆；
- 如果 benchmark 方法本身不够干净，那么很容易把噪声误判成结论。

这时候再继续优化代码，结论会越来越不可靠。

### 8.2 原 benchmark 的问题

旧的 `benchmark-config` 流程把很多东西混在一起：

- target-only benchmark
- speculative benchmark
- correctness measurement
- prompt-length measurement
- 多次模型加载

这些都可能引入不同的：

- allocator 状态
- kernel warm state
- GPU 热状态
- runtime 抖动

### 8.3 我们怎么改的

核心改动在：

- [benchmarking.py](/d:/Code/python/Speculative%20Decoding/src/specdec/benchmarking.py)

思路是：

- 单进程
- 共享已加载模型
- 交错顺序执行不同 scenario
- 新增 gamma sweep CLI

命令入口：

- `benchmark-gamma-sweep-config`

### 8.4 结果如何

关键 artifact：

- [benchmark_gamma_sweep_20260321_191222.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_gamma_sweep_20260321_191222.json)
- [benchmark_20260321_191303.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_191303.json)

这一步的关键价值不在于“立刻变快”，而在于：

- benchmark 终于更可信了；
- 我们开始能区分“真实提升”和“测量噪声”。

重要结论包括：

- `gamma=2` 和 `gamma=4` 的差距没有想象中那么稳定；
- 之前一些结论部分来自测量噪声；
- 当前实现的主问题仍然是 draft-side eager cached decode latency，而不是 target verify。

### 8.5 一个非常重要的方法学收获

这一轮让我们真正建立了一个原则：

- benchmark 不是“跑一下有个数字”就结束；
- benchmark 方法本身也要工程化；
- 尤其在 GPU 场景下，artifact 是否可信必须明确标注。

后面我们也因此开始显式记录：

- reliable artifact
- discarded artifact

这对后续判断非常关键。

---

## 9. 第六轮：优化 Greedy Logits 生命周期

### 9.1 问题是什么

虽然前面已经确认大头在 forward，但我们仍然在 adapter 里发现了一项很可疑的实现税：

- 每次 next-token logits 都会立刻被转成 CPU `float64`

这个设计在最初是为了让概率运算和 debugging 更简单，但在 greedy 路径里，它其实不总是必要：

- greedy 很多时候只需要 `argmax`
- 不需要每一步都 eagerly 做 CPU `float64` 物化

### 9.2 怎么改的

核心改动仍在：

- [hf.py](/d:/Code/python/Speculative%20Decoding/src/specdec/adapters/hf.py)

思路包括：

- cached logits 先保留在 model device
- 只有真正进入 `Sampler.distribution_from_logits(...)` 时再转 CPU `float64`
- 缓存 input device，避免反复解析
- benchmark/profile/correctness 路径统一关闭 traces

### 9.3 如何验证

验证方式包括：

- 重新跑 microbenchmark
- 重新跑 gamma sweep
- 重新跑 profile

关键 artifact：

- [benchmark_gamma_sweep_20260321_194147.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_gamma_sweep_20260321_194147.json)
- [profile_20260321_194228.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_194228.json)

### 9.4 结果如何

这轮优化是有效的，而且是很典型的“实现税被移除”的例子。

微基准层面：

- draft cached append
  - 大约 `36-40 ms -> 33-35 ms`

共享进程 gamma sweep 层面：

- `gamma=2`
  - `3.308 s -> 3.062 s`
- `gamma=4`
  - `3.281 s -> 3.013 s`

profile 上也能看到：

- `hf.session.append_token` 总成本进一步下降

### 9.5 这一轮带来的理解

这一轮说明：

- 虽然 forward 是大头；
- 但这不代表所有 Python / adapter 层优化都不值得做。

更准确地说是：

- 小优化如果正好踩在 hot path 上，仍然会产生有意义的收益；
- 只是这些收益还不足以改变“当前 runtime 不适合 eager draft decode”的大方向判断。

---

## 10. 第七轮：减轻 Trace 与 Clone 的额外负担

### 10.1 问题是什么

在上一轮之后，我们继续排查剩余实现税，发现还有两类问题：

- `collect_traces=False` 时，代码仍然会创建和维护 trace 对象；
- HF cached path 里还残留着一些不必要的 `clone()`

这类问题每一项都不大，但因为在高频路径里，会累积成真实开销。

### 10.2 怎么改的

主要修改包括：

- `collect_traces=False` 时真正跳过 trace object 创建和 mutation
- 删除 `ProposalStep.distribution_shape`
- 减少：
  - append 里的 clone
  - append_tokens 里的 clone
  - rewind 里的 clone
  - cached history 里的 clone

相关文件包括：

- [schemas.py](/d:/Code/python/Speculative%20Decoding/src/specdec/schemas.py)
- [hf.py](/d:/Code/python/Speculative%20Decoding/src/specdec/adapters/hf.py)
- [decoder.py](/d:/Code/python/Speculative%20Decoding/src/specdec/decoder.py)

### 10.3 怎么验证

关键 artifact：

- [benchmark_gamma_sweep_20260321_195134.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_gamma_sweep_20260321_195134.json)
- [profile_20260321_195215.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_195215.json)

同时我们明确丢弃了一个不可信的中间结果：

- [benchmark_gamma_sweep_20260321_194958.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_gamma_sweep_20260321_194958.json)
- [profile_20260321_194946.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_194946.json)

丢弃原因是：

- gamma sweep 和 profile 意外并行跑在同一张 GPU 上；
- 这种 artifact 不能再拿来做性能判断。

### 10.4 结果如何

这轮优化继续带来了实打实的提升。

关键结果：

- speculative wall-clock
  - `2.712 s -> 2.399 s`
- `hf.session.append_token`
  - `2121.9 ms -> 1880.4 ms`
- `hf.session.append_tokens`
  - `518.2 ms -> 453.8 ms`

而且这时一轮更完整的 gamma sweep 给出：

- `gamma=2` 又重新成为当前最好的 wall-clock 点

### 10.5 这一步的意义

到这一步为止，我们已经完成了一串很有代表性的“低风险热路径清理”：

- draft replay reuse
- deferred target token
- logits lifecycle cleanup
- trace/clone cleanup

这些优化加起来已经把 speculative 和 `target-only` 的差距缩小了很多。

但最重要的是：

- 即使这样，speculative 还是慢。

这说明我们已经逐渐逼近“当前 runtime ceiling”。

---

## 11. 第八轮：尝试 HF StaticCache + torch.compile Spike

### 11.1 为什么要做这轮 spike

到前面那一步时，我们已经有一个越来越清晰的判断：

- 问题核心已经不是 target verify；
- 也不是 trace / clone / CPU logits 这种小实现税；
- 剩下的主要瓶颈是 draft 侧 eager single-token decode latency。

这时候自然就会出现一个问题：

- 还要不要换 runtime/backend？

用户的偏好很明确：

- 尽量不要依赖 SGLang / vLLM 这种外部优化 runtime；
- 尽量更多地自己实现和掌控。

所以我们优先尝试了一条 HF-native 路线：

- `StaticCache + torch.compile`

这是一个典型的 engineering spike：

- 不承诺它一定成功；
- 但要把可行性、收益、限制、失败点都摸清楚。

### 11.2 我们先确认了什么

在真正改仓库代码之前，我们先确认了几件关键事实：

- 当前环境确实是：
  - `transformers 5.3.0`
  - `torch 2.10.0+cu128`
- `StaticCache` API 可用
- `CompileConfig` 和 `model.get_compiled_call(...)` 也可用
- SmolLM2-135M 这条路在 HF 下本质上是 `LlamaForCausalLM`
- 它的 forward 支持：
  - `past_key_values`
  - `cache_position`
  - `logits_to_keep`

这说明从 API 层面，HF-native spike 是能做的。

### 11.3 具体做了什么

我们在配置层新增了 opt-in runtime 开关：

- `cache_implementation: dynamic | static`
- `max_cache_len`
- `compile_enabled`
- `compile_fullgraph`
- `compile_dynamic`
- `compile_backend`
- `compile_mode`

相关代码在：

- [config.py](/d:/Code/python/Speculative%20Decoding/src/specdec/config.py)
- [hf.py](/d:/Code/python/Speculative%20Decoding/src/specdec/adapters/hf.py)

同时新增了实验配置：

- [smollm2_pair_static_draft.example.yaml](/d:/Code/python/Speculative%20Decoding/configs/smollm2_pair_static_draft.example.yaml)

第一版 spike 刻意把范围收得很小：

- target 侧继续走当前已验证的 dynamic cache
- 只把 draft 模型切到 static cache

这是一个很重要的工程取舍，因为：

- 当前主要瓶颈本来就主要在 draft 侧；
- target 侧 correctness 风险更高；
- 先只动 draft，可以把风险面降到最低。

### 11.4 这轮 spike 遇到的第一个坑：StaticCache 并不真正可 rewind

这是这轮 spike 里最重要的语义发现之一。

一开始看起来，HF `StaticCache` 顶层对象是有 `crop()` 的，因此很容易误判：

- “它应该也能像 dynamic cache 一样 rewind”

但实际跑起来后，我们发现：

- `StaticCache` 的底层 `StaticLayer` 不支持我们 speculative decoder 所需的 crop 语义
- 真实报错是：
  - `AttributeError: 'StaticLayer' object has no attribute 'crop'`

这意味着：

- `StaticCache` 不能被当作当前 decoder 所需意义上的 rewindable cache

我们最终的工程修正是：

- static-cache session 仍然允许 `fork`
- 但不再宣称 `supports_rewind`
- 也补了 regression test 锁住这个约束

相关测试文件：

- [test_sessions.py](/d:/Code/python/Speculative%20Decoding/tests/test_sessions.py)

### 11.5 这轮 spike 遇到的第二个坑：torch.compile 在当前环境里跑不起来

我们把 `compile_enabled` 的代码路径也接好了，并且做了 smoke probe。

结果是：

- 当前 Windows `specdec` 环境里，compiled forward 仍然失败
- 项目层面现在会抛出包装过的可读错误：
  - `Compiled Hugging Face forward failed. Disable compile_enabled or fix the local torch.compile/Triton setup for this environment.`

这说明：

- 不是代码没接上；
- 而是当前本机环境没有满足 compiled decode 所需的 Triton/backend 条件。

这一步的意义在于：

- 我们把“不能用 compile”的结论从猜测，变成了被代码和实测验证的工程结论。

### 11.6 StaticCache 本身有没有带来收益

我们做了两层测量。

第一层：隔离 microbenchmark

- dynamic cached single-token decode
  - 约 `49.6 ms/token`
- static cached single-token decode
  - 约 `46.4 ms/token`

看起来像是有一点点收益，大约：

- `1.07x`

第二层：真实 speculative end-to-end benchmark

动态 draft 参考 artifact：

- [benchmark_20260321_220606.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_220606.json)

结果：

- `target_only = 1.413 s`
- `speculative = 2.226 s`

static-draft spike artifact：

- [benchmark_20260321_220736.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_220736.json)

结果：

- `target_only = 1.432 s`
- `speculative = 2.901 s`

也就是说：

- isolated microbenchmark 看起来 static 稍快
- 但真实 speculative loop 里，static draft 反而更慢

### 11.7 profile 告诉了我们什么

关键 artifact：

- [profile_20260321_220839.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_220839.json)

最重要的几个读数：

- `hf.forward_causal_lm`
  - `105` calls
  - 约 `2705.7 ms`
- `hf.session.append_token`
  - `78` calls
  - 约 `2273.7 ms`
- `hf.session.fork`
  - `25` calls
  - 约 `71.5 ms`

这里有一个很关键的结论：

- slowdown 并不是主要因为 `fork()` / deepcopy static cache

因为：

- `hf.session.fork` 占比很小

真正变慢的是：

- `hf.session.append_token` 对应的 kernel 路径本身

所以结论不是：

- “StaticCache 本来行，只是我们 fork 得太笨”

而是：

- “在当前 eager HF 路径上，StaticCache 单独接入并没有给真实 speculative loop 带来我们需要的收益”

### 11.8 这轮 spike 最终解决了什么，没解决什么

解决了：

- 我们成功把 HF-native static/compile 实验入口工程化落地
- 我们确认了 static cache 的真实语义边界
- 我们确认了 compile 路径的真实环境阻塞点
- 我们确认了 eager `StaticCache` alone 不是这台机器上的 wall-clock 解法

没有解决：

- draft decode 仍然没有被实质性提速到足以战胜 dynamic eager path
- `torch.compile` 在当前环境里仍然不可用

没解决的原因也很明确：

- 不是这条路线没有代码；
- 而是当前 backend / 环境条件不满足，或者 eager static kernel 本身不够好。

---

## 12. 这一整段过程中，哪些问题已经解决了

这里把后半段真正解决掉的问题单独汇总一下。

### 12.1 我们解决了“看不清到底慢在哪里”

解决方式：

- 新增 profiling 基础设施
- 对主路径做 step-level timing

结果：

- 不再靠猜性能瓶颈

### 12.2 我们解决了“draft replay after rejection 的实现税”

解决方式：

- 复用 proposal-side cache
- rewind proposal session，而不是重新 replay accepted tokens

结果：

- `draft_model_calls` 下降
- rejection recovery cost 大幅下降

### 12.3 我们解决了“target refresh 是一个大 correctness 税”

解决方式：

- deferred target token

结果：

- `target_model_calls` 进一步降到 `17`
- `start_session(full_ids)` 基本退出热点

### 12.4 我们解决了“benchmark 方法容易误导结论”

解决方式：

- 单进程共享模型
- 交错 scenario
- gamma sweep 命令
- 丢弃并行污染 artifact

结果：

- benchmark 更可信
- 能明确标注 reliable vs discarded artifact

### 12.5 我们解决了几项真实的 adapter / tracing 实现税

解决方式：

- 避免 eager CPU `float64` logits 物化
- 关闭 traces 时真正跳过 trace 构造
- 减少 clone

结果：

- speculative wall-clock 进一步下降
- `hf.session.append_token` / `hf.session.append_tokens` 成本继续下降

### 12.6 我们解决了“StaticCache 被误判为可 rewind”这个工程坑

解决方式：

- 修正 capability 判定
- 补 regression test

结果：

- 避免未来再次走进一个语义上错误的分支

---

## 13. 哪些问题没有解决，为什么没有解决

### 13.1 最大未解决问题：speculative 仍然慢于 target-only

这是当前最核心的未解问题。

到目前为止，虽然我们已经做了多轮优化，但仍然看到：

- `target-only` 更快
- speculative 还没有真正打赢 wall-clock

为什么没解决？

- 因为真正的大头仍然是 draft-side eager decode latency；
- 而前面几轮优化虽然都有效，但更多是在减实现税，而不是改变底层 decode kernel 的效率等级；
- 也就是说，我们已经接近“当前 HF eager 路径的性能上限”。

### 13.2 `torch.compile` 在当前环境中仍然不可用

为什么没解决？

- 代码已经接好；
- 但本机 Triton/backend 环境不满足条件；
- 这不是再改一点 decoder 逻辑就能解决的。

### 13.3 `StaticCache` alone 没有成为真正的性能突破口

为什么没解决？

- isolated microbenchmark 的一点点收益，没能转化成真实 speculative loop 的收益；
- 真实 loop 里 `append_token` 对应的 kernel 行为仍然不够好；
- 所以 `StaticCache` 单独接入不够。

### 13.4 Qwen 路径仍然不适合当前 cached-batched verify 主线

这个问题其实不是这份续篇里第一次出现，但它在这阶段仍然没有被推翻。

为什么没解决？

- 当前 `transformers 5.3.0 + Qwen` 路径上的 cache 语义限制仍然成立；
- multi-token cached append 不可靠；
- 当前后半段所有性能探索都默认建立在 SmolLM2 这条更干净、更可验证的路线上。

---

## 14. 这一阶段最大的几个方法论收获

### 14.1 correctness、target calls、wall-clock 是三件不同的事

这一阶段不断在提醒我们：

- correctness 对了，不代表 wall-clock 快；
- target calls 降了，也不代表 wall-clock 快；
- 只有当 draft-side 额外工作足够便宜，speculative 才可能真的赢。

### 14.2 benchmark 方法学本身就是工程对象

你不能把 benchmark 当成“只是运行一下命令”。

在真实 GPU 场景里，你需要关心：

- 是否共享模型
- 是否交错运行
- 是否有并行污染
- 是否要丢弃 artifact
- 比较的是不是同一个 reference kernel

### 14.3 失败的 spike 也是高价值结果

HF `StaticCache + torch.compile` 这轮 spike 虽然没有带来立刻的速度突破，但它仍然非常值钱，因为它明确回答了：

- 这条路能不能接
- 这条路卡在哪里
- `StaticCache` 的语义边界在哪里
- 当前环境为什么跑不通 compile

这比“总觉得可以，但始终没系统试过”强得多。

### 14.4 性能优化要分层做

这一阶段的顺序其实很合理：

1. 先做观测
2. 再打实现税
3. 再打 correctness 税
4. 再修 benchmark 方法
5. 最后再试 runtime spike

如果顺序反过来，很容易浪费很多时间。

---

## 15. 当前代码库在这一阶段之后的真实状态

到这份文档完成时，项目的真实状态可以总结为：

- 算法 correctness 已经站稳
- cached-batched target verify 已经站稳
- target-only 参考面已经站稳
- profiling / benchmark / probe 基础设施已经比较完整
- 多轮低风险优化已经做完，并且都带来了真实收益
- speculative 和 `target-only` 的 wall-clock 差距已经显著缩小
- 但最终仍未实现 wall-clock 反超
- 当前最大的剩余瓶颈仍然是：
  - HF eager runtime 下的 draft single-token decode latency

换句话说，项目现在已经不处在“什么都不确定”的阶段了，而是处在：

- 正确性基本确定
- 基线基本可信
- 主要瓶颈基本定位清楚
- 下一步要么继续攻 runtime，要么换更适合 decode 的执行层

---

## 16. 如果你之后要继续学习，建议这样看

如果你想按“后半段性能探索”的逻辑重新学习一遍，我建议顺序如下：

1. 先看上一份总复盘  
   [development_retrospective_20260321.md](/d:/Code/python/Speculative%20Decoding/.codex/research/development_retrospective_20260321.md)

2. 再看 profiling 基础设施  
   [profiling.py](/d:/Code/python/Speculative%20Decoding/src/specdec/profiling.py)

3. 看性能分析主文档  
   [performance_profiling_notes.md](/d:/Code/python/Speculative%20Decoding/.codex/research/performance_profiling_notes.md)

4. 看 decoder 里几个关键 helper 的演化  
   [decoder.py](/d:/Code/python/Speculative%20Decoding/src/specdec/decoder.py)

5. 看 HF adapter 的热路径实现  
   [hf.py](/d:/Code/python/Speculative%20Decoding/src/specdec/adapters/hf.py)

6. 看 benchmark 方法学相关改动  
   [benchmarking.py](/d:/Code/python/Speculative%20Decoding/src/specdec/benchmarking.py)

7. 再回来看这份续篇文档，把“为什么这么改”串起来

如果你更关心“证据链”，建议直接对照这些 artifact：

- [profile_20260321_180136.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_180136.json)
- [profile_20260321_182337.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_182337.json)
- [profile_20260321_184159.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_184159.json)
- [profile_20260321_195215.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_195215.json)
- [profile_20260321_220839.json](/d:/Code/python/Speculative%20Decoding/outputs/profiles/profile_20260321_220839.json)

以及这些 benchmark：

- [benchmark_20260321_182253.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_182253.json)
- [benchmark_20260321_184026.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_184026.json)
- [benchmark_gamma_sweep_20260321_195134.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_gamma_sweep_20260321_195134.json)
- [benchmark_20260321_220606.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_220606.json)
- [benchmark_20260321_220736.json](/d:/Code/python/Speculative%20Decoding/outputs/benchmarks/benchmark_20260321_220736.json)

---

## 17. 一句话版本的当前结论

如果把这份续篇压缩成一句话，那就是：

我们已经把 speculative decoding 这条 SmolLM2 + HF 路线的 correctness、target-call reduction、benchmark 参考面和主要瓶颈都做到了“可解释、可验证、可复现”，并且清楚地证明了当前剩余问题主要不是代码粗糙，而是 HF eager draft decode runtime 本身已经接近这条路线的性能瓶颈；因此后续真正有潜力的突破点，要么是让 HF-native compiled decode 真正跑起来，要么是进入更深一层的 runtime/kernel 设计问题。
