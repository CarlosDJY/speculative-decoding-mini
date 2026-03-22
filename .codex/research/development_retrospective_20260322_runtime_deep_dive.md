# Speculative Decoding Mini 开发复盘（三）
## 从 HF-Native Runtime 深挖到 Target Verify 单次耗时分析

## 1. 这份文档的定位

这是一份新的续篇文档，承接前两份回顾：

- `development_retrospective_20260321.md`
- `development_retrospective_20260321_performance_followup.md`

更准确地说，这份文档主要承接的是第二份续篇结束之后的阶段，也就是大致从：

- `2026-03-21 HF Compile Usability Follow-Up`

一直写到：

- `2026-03-22 Target Verify Runtime Follow-Up`

前两份文档分别解决了两个大问题：

1. 这个项目最初是怎么从零搭起来的。
2. 在 correctness 恢复之后，我们是怎么把性能问题拆开，并逐步定位到 draft side runtime 的。

这第三份文档继续往后写，但重点已经不再是“把 profiling 和 benchmark 基础设施搭起来”，而是下面这些更靠近工程深水区的问题：

1. 在当前 HF-native 路线上，`torch.compile` 到底有没有真正用起来。
2. Native Windows 上哪些 backend 是可行的，哪些其实已经可以判定为不适合继续投入。
3. Draft 单 token decode 为什么还是这么贵。
4. 我们做了哪些“减少调用次数”的优化，它们为什么有效，为什么有些虽然看起来合理却没有换来 wall-clock 改善。
5. Target cached-batched verify 单次 runtime 到底还能不能再压。
6. 当前有哪些问题已经足够明确，可以视为阶段性结论；哪些问题还没有解决，以及为什么还没有解决。

如果说上一份续篇的核心主题是：

- “为什么 correctness 已经恢复了，但 wall-clock 还不快”

那么这份文档的核心主题就是：

- “在 HF-native、可维护、可验证这条路线下，我们到底还能把 runtime 挖到多深，以及哪些方向已经值得暂时收口”

---

## 2. 这次续写开始时，项目已经处在什么状态

在这份文档开始对应的时间点，项目已经不再处于“算法还不稳定”的阶段，而是已经具备了相当清晰的主线：

- SmolLM2 路径已经成为维护主线：
  - draft: `HuggingFaceTB/SmolLM2-135M`
  - target: `HuggingFaceTB/SmolLM2-1.7B`
- `greedy + cached_batched` 路径已经恢复 exact correctness。
- `target-only` 基线已经切到了 `exact_full_forward`，不再和 speculative 路径比较两个不同的 reference kernel。
- profiling、benchmark、probe 三套基础设施都已经成形。
- Draft 和 target 的主要调用路径已经可以被稳定测量。
- 主要热点已经被定位到：
  - draft single-token decode
  - 以及后续逐渐暴露出来的 target cached-batched verify

换句话说，进入这一阶段时，我们已经知道：

- “哪里慢”大概在哪。
- “不是哪里慢”也大概知道了。
- 但还不知道：
  - 这个慢到底是实现层浪费，
  - 还是当前 runtime/backend 的天然 ceiling。

这正是这一阶段最重要的工程问题。

---

## 3. 这一阶段的总目标

这一阶段不是单纯地继续“盲调参数”，而是围绕一个非常明确的工程目标展开：

- 在不放弃 HF-native、可读、可维护、可验证的前提下，尽可能把 speculative decoding 的 runtime 问题拆清楚。

这句话里面其实包含了三个约束：

### 3.1 继续坚持 HF-native

用户已经明确表达过偏好：

- 尽量不要太早依赖 vLLM / SGLang 这类外部优化 runtime；
- 更希望先把核心逻辑、cache 语义和 runtime 认知尽量掌握在自己手里。

所以这个阶段的重点不是“换一个现成引擎”，而是：

- 在 `transformers + torch` 之上继续深挖。

### 3.2 允许做 spike，但不允许无限扩张维护面

这一阶段我们确实尝试了不少实验路线，比如：

- `aot_eager`
- `cudagraphs`
- `inductor`
- manual CUDA graph runner
- target static / compiled verify
- adaptive gamma

但这些 spike 的共同原则是：

- 可以试；
- 可以失败；
- 但一旦判断不值得长期维护，就应该及时收口，不把它们留成主线包袱。

### 3.3 证据要能落成 artifact，而不是只靠印象

这一阶段所有关键结论几乎都对应一个或多个 artifact：

- benchmark JSON
- profile JSON
- runtime probe JSON

这样后面回看时，我们不会只剩一句模糊的话：

- “我记得这个方向好像试过，不太行”

而是能回答：

- 什么时候试的；
- 用的什么配置；
- 测到了什么；
- 为什么判定它不适合继续投入。

---

## 4. 第一段：把 HF-native 编译路径从“能不能用”变成“可验证的已知状态”

这一段工作的起点，是上一次续篇最后留下的一个核心问题：

- `HF StaticCache + torch.compile` 这条路到底只是“还没接好”，还是“真的不适合当前环境”？

### 4.1 Compile 可用性追查：先把接口接通

我们先做的是 compile 可用性跟踪，而不是立刻追求收益。

具体做法包括：

- 把 `HFModelConfig` 扩展出完整的 compile 相关字段：
  - `cache_implementation`
  - `max_cache_len`
  - `compile_enabled`
  - `compile_fullgraph`
  - `compile_dynamic`
  - `compile_backend`
  - `compile_mode`
- 在 `HFModelAdapter` 里真正接入：
  - `CompileConfig`
  - `model.get_compiled_call(...)`
- 增加配置文件，让 draft static / compiled 路径可以被 YAML 驱动。

这一段最重要的收获不是“加速了”，而是我们第一次把 compile 从概念变成了：

- 项目里可以真实配置；
- 可以 smoke；
- 可以 benchmark；
- 可以 profile 的一条工程路径。

### 4.2 compile_mode 的真实问题：不是 compile 不可用，而是参数语义不对

接着我们发现了一个很有代表性的工程问题：

- `transformers` 会把 `mode` 直接透传给 `torch.compile`
- 但 `backend='cudagraphs'` 和 `backend='aot_eager'` 并不总是能接受非 `None` 的 `mode`

这导致了一个很典型的误判风险：

- 表面看像是 “compile backend 不行”
- 但实际上是 “compile 参数组合不对”

最后我们做的不是回避这个问题，而是把它制度化：

- `compile_mode` 允许为 `null`
- 只有 `inductor` 这类真正消费 `mode` 的 backend 才保留非空值
- `cudagraphs` 和 `aot_eager` 统一规范化到 `mode=None`

这一点很重要，因为它让 compile 的失败边界变得更准确：

- 失败就真的是 runtime/backend 问题；
- 而不再是“我们把参数传歪了”。

### 4.3 `cudagraph_mark_step_begin()` 是一个真正的 runtime glue

后面最关键的一步，是补上了：

- `torch.compiler.cudagraph_mark_step_begin()`

在当时这不是一个“美化代码”的小修改，而是一个真正改变结论的点。

补上它之后，我们第一次看到：

- `cudagraphs` draft 配置开始明显优于 `aot_eager`
- 而且比当时不少其它 compiled 尝试更接近可维护主线

这一步的意义在于：

- 我们不再停留在 “compile 似乎能跑”
- 而是进入了 “compile 真正开始改变 mainline runtime 行为”

### 4.4 `inductor + Triton` 在 native Windows 上的结论

我们还专门做了一个 `inductor + Triton` spike。

结论非常清楚：

- 在当前 native Windows `specdec` 环境里，这条路可以视为 blocked。

理由不是拍脑袋，而是有多层证据：

- `torch.compile(..., backend='inductor')` 最小 probe 失败
- 本地 `import triton` 失败
- 包分发层面也对不上
- 项目内 real smoke 同样失败

这意味着：

- 如果未来还想走 `inductor`，正确的下一步不是继续 native Windows packaging 折腾；
- 而是转去 Linux / WSL2。

这是一个很有价值的“停止条件”结论。

因为工程里最浪费时间的事情之一，就是在已经基本不成立的路径上继续无限试错。

---

## 5. 第二段：尝试更激进 runtime 路线，但控制维护面

当 compile 可用性被基本摸清以后，我们开始尝试更激进一些的 runtime 思路。

这一段最有代表性的有两条：

- native Windows 下继续打磨 `cudagraphs`
- manual CUDA graph runner spike

### 5.1 Native Windows `cudagraphs` 继续跟进，但不神化它

我们做过几类跟进：

- `gamma` sweep
- `dtype` / `compile_dynamic` / `compile_fullgraph` 等低风险配置扫
- 非 rewindable draft rejection replay 的 batched 化

这些工作带来的结论很一致：

- 当前 native Windows 下，最值得继续维护的 HF-native 编译主线还是 `cudagraphs`
- 但它并不是一个“打开开关就自动赢”的魔法按钮

也就是说，这一阶段我们开始把 `cudagraphs` 放在一个更成熟的位置看待：

- 它是当前最好的已知 compile 路线；
- 但它依然需要和算法工作流、调用形状、cache 语义一起调；
- 它不是替代整个优化工作的终点。

### 5.2 Manual CUDA graph runner：值得做 spike，但不值得留在主线

这一段很有代表性，因为它完整展示了我们对“可行”和“应该维护”是如何区分的。

我们一度实现了一个更手写、更直接的 draft single-token CUDA graph runner。

这条路线的好处是：

- 理论上可以比通用包装层更可控；
- 更贴近“只为一个 decode kernel 定制”的风格。

但实测以后，虽然它在功能上是可行的，甚至还修掉了两类生命周期 bug：

- 不该直接持有 `past_key_values`
- 不该持有完整输出对象导致间接引用 `past_key_values`

最终它还是没有成为主线，原因很工程化：

1. 它没有比现有 `torch.compile(..., backend='cudagraphs')` 明显更快。
2. 它显著增加了维护面。
3. 某些 CLI benchmark 路径在 native Windows 上还出现了明显失真的夸张时延。

所以这一轮最正确的动作不是“继续磨它”，而是：

- 把它作为历史 spike 记录下来；
- 然后整体撤掉，回到一条更简单、更统一的主线。

这是这阶段一个非常重要的方法论示例：

- 有些实验不是因为“做不出来”才放弃；
- 而是因为“做出来了，但不值得长期维护”。

---

## 6. 第三段：把热点继续往下挖，证明 wrapper 不是主要问题

当编译路径基本稳定之后，我们开始做一件更细的事：

- 不再满足于知道“慢在 append_token / append_tokens”
- 而是继续往下问：
  - 到底是 wrapper 慢；
  - 还是 kernel 本体慢？

### 6.1 先做 thin decode-step wrapper

我们先给 `cudagraphs` 路径补了一个更薄的 fast path：

- 对 draft static-cache single-token append，走更窄的 `model.forward(...)` decode-step callable
- 保留 generic Hugging Face `__call__` 作为 fallback

这一步本质上是在测试一个假设：

- 如果 generic wrapper 太重，那么把它剥薄以后应该能明显提速。

结果是：

- 有帮助；
- 但帮助不大。

这说明 wrapper 可能有税，但不是最大那笔税。

### 6.2 Phase-level append profiling：把 `append_token` 和 `append_tokens` 拆开看

随后我们把 `HFModelSession.append_token(...)` 和 `append_tokens(...)` 内部也继续拆了：

- `prepare`
- `cache_position`
- `forward`
- `materialize_logits`
- `commit`

同时也把 `forward_causal_lm(...)` 里面的：

- `build_kwargs`
- `model_call`

单独测出来。

这个阶段最重要的结论非常清楚：

- `prepare_input_ids`
- `cache_position`
- `logits materialization`
- `session commit`

这些都不是主因。

最大头几乎全都在：

- `forward`
- 而且主要是在 compiled draft single-token decode path 本体

换句话说：

- 不是 Python token 规范化慢；
- 不是 cache_position 构造慢；
- 不是 commit 慢；
- 也不是 `forward_causal_lm(...)` 包装层本身慢。

### 6.3 Loop-free runtime probe：把“看起来像”变成“测出来就是”

为了彻底排除“高层 profile 读错了”的风险，我们又专门做了 loop-free runtime probe。

这个 probe 的价值非常大，因为它直接测了固定 prefix 下的几类 kernel：

- `session_append_token_from_fork`
- `forward_causal_lm_cached_single_token_eager`
- `forward_causal_lm_cached_single_token_compiled`
- `compiled_forward_cached_single_token_direct`

得到的结论很关键：

- compile 的确在帮忙
- eager 到 compiled 有明显收益
- 但 `forward_causal_lm(..., compiled)` 和 direct compiled-forward 之间的差异已经非常小

这就把问题进一步收敛成了：

- 不是我们这层 Python glue 还没打磨好；
- 而是当前 compiled decode runtime 本身就已经成了主瓶颈。

这一段是整个项目里很重要的“无罪证明”：

- 它证明我们不该再花太多时间怀疑 `forward_causal_lm(...)` 这种包装函数本身。

---

## 7. 第四段：开始从“减少单次成本”转向“减少调用次数”

当我们确认 draft single-token decode 本体已经接近当前 runtime ceiling 时，一个很自然的方向就出现了：

- 既然单次调用已经不容易再便宜很多，那就尽量减少不必要的调用次数。

这一段最重要的两轮优化，都是围绕这个思想展开的。

### 7.1 Deferred final proposal append：不要提前 append 最后一个可能用不上的 token

原来的 `_propose(...)` 会在 proposal loop 里把每个 proposed token 都 append 进 proposal session。

但最后一个 proposal token 在很多情况下其实并不需要立刻 append：

- 如果这一轮最后会 reject
- 或者这一轮已经到预算边界
- 又或者 draft 在 proposal 过程中直接给出了 EOS

那么这次 append 就会变成无谓工作。

于是我们把它改成：

- 最后一个 proposal token 不再默认立即 append
- 只有在整轮 all-accepted 且生成还要继续时，才在后面做真正的 catch-up

这一步看起来很小，但它很像一种“工作流级剪枝”：

- 不改变算法结果
- 只减少明显不必要的 runtime 支出

### 7.2 Batched greedy draft catch-up：把两个单 token append 合并成一次 batched append

紧接着我们又把 all-accepted 分支里的 draft catch-up 做成 batched 版本：

- 用一次 `append_tokens([last_proposed, extra])`
- 替代两个分开的 single-token append

这个动作很重要，因为它不是微调，而是在明确顺着 probe 已经证实的方向走：

- batched append 在这个栈上是更好的执行形状

这两轮优化叠加以后，第一次出现了一个非常鼓舞人的结果：

- 某一批次 benchmark 里，speculative 确实跑得比 target-only 更快

虽然这个结果不能过度解读，因为单批 benchmark 会有噪声，但它至少证明：

- “减少 draft single-token 调用次数”这条方向是对的。

### 7.3 为什么这一段很重要

这一段最有价值的地方，在于它改变了后面的优化思路。

在这之前，我们更像在问：

- 单次 `append_token(...)` 还能不能更快？

而在这之后，问题变成了：

- 哪些 `append_token(...)` 根本不该发生？
- 哪些应该合并成 `append_tokens(...)`？

这就是 runtime 优化里很典型的一个拐点：

- 当单次调用成本接近底时，最有效的优化通常不是再继续抠单次 latency；
- 而是重构调用形状。

---

## 8. 第五段：证明 batched append primitive 本身不是坏东西

这一段是后面所有 target-side 判断的基础。

因为如果我们不知道 batched append primitive 本身到底快不快，就无法判断：

- `hf.session.append_tokens(...)` 是不是就是罪魁祸首；
- 还是说它只是“被调用得太多了”。

### 8.1 Draft single-token probe 的二次确认

我们重复做了更稳健的 single-token runtime probe，并修掉了 probe 自身的问题：

- direct compiled-forward validation 绕开了 `inference_mode()` 的问题
- graph-pooled 输出不该在 timed loop 里长期保留

这一步非常重要，因为它提醒我们：

- probe 本身也可能有生命周期 bug；
- 不把 probe 先做对，后面的结论就不稳。

### 8.2 Batched append decomposition：四个 token batched append 几乎和一个 single-token append 差不多贵

随后我们把 probe 扩展到了 batched 场景，测了：

- sequential single-token replay
- one-shot `append_tokens(...)`
- direct multi-token eager forward
- direct multi-token compiled forward

结果非常关键：

- 一个 4-token batched append 的成本，几乎和一次单 token append 同一量级；
- 但如果把这 4 个 token 拆成 4 次 sequential single-token append，成本会显著更高。

这几乎直接给出了一个工程结论：

- `append_tokens(...)` 不是问题；
- 相反，它已经是相对高效的 primitive。

### 8.3 Caller-split batched profile：真正的大头是谁

然后我们又在 decoder 调用点上继续拆 batched append：

- `decoder.target_cached_batched_verify_call`
- `decoder.draft_all_accepted_catchup_batched_call`
- `decoder.draft_rejection_replay_batched_call`

这一轮的作用非常大，因为它终于告诉我们：

- batched append 虽然大，但不是一个统一的黑盒；
- 其中最大的 batched bucket 是 target cached-batched verify；
- 第二大是 draft all-accepted catch-up；
- rejection replay 反而已经变成三者里最小的一块。

这让后面的优化方向变得非常明确：

- 不是去怀疑 `append_tokens(...)` 这种 primitive；
- 而是去研究：
  - 哪些调用方在最频繁地消耗它；
  - 这些调用是不是可以减少；
  - 或者是不是可以把平均 shape 再改好一些。

---

## 9. 第六段：尝试从策略层减少 target verify 频率，但结果并不自动变好

当 caller-level split 已经证明 target cached-batched verify 是 batched bucket 里的第一大头以后，一个很自然的策略层尝试就是：

- 能不能少做几轮 target verify？

这就是 adaptive gamma 试验的来由。

### 9.1 Adaptive gamma 为什么值得试

它的出发点并不复杂：

- 如果一段时间一直 all-accepted，说明 draft 和 target 比较一致；
- 那么也许可以暂时多提一些 token，减少 target verify 轮数。

反过来：

- 如果发生 rejection，就把 gamma 缩回来。

这是一种很典型的工程 heuristic：

- 它不改变 correctness 语义；
- 只改变一轮 propose 多少 token。

### 9.2 Adaptive gamma 真正带来的两个结果

这个实验带来了两个很不同层面的结论。

第一个结论是正面的：

- adaptive gamma 的确能显著减少 target verify 次数。

第二个结论是更重要的：

- 在当前这条 HF-native SmolLM2 栈上，它并没有带来更好的 wall-clock。

原因也很清楚：

- target call 虽然减少了；
- 但 draft 工作增加得更快。

这再次证明了一个很容易被忽略的事实：

- 减少 target calls，并不自动等于更快。

### 9.3 这个实验还顺手逼出了一个真实 runtime bug

adaptive gamma 还有一个很有价值的副产物：

- 它让 draft multi-token chunk 的长度开始变化；
- 一变化，就把原来 generic multi-token compiled wrapper 的 shape 假设问题逼出来了。

于是我们做了 runtime hardening：

- 为每个 token_count 懒构建一个 multi-token thin `cudagraphs` path
- 如果 specialized path 失败，就 fallback 到 generic compiled
- 如果 generic 也失败，再 fallback 到 eager

这一步虽然不是直接让 wall-clock 赢下来的关键，但它很重要，因为它让 runtime 栈变得更稳、更泛化：

- 后面只要 chunk 长度变化，不会立刻把整条路径搞炸。

这是一种很典型的“实验本身没赢，但逼出了值得保留的工程改进”的情况。

---

## 10. 第七段：直接深挖 target cached-batched verify 单次 runtime

在 adaptive gamma 之后，方向就更清楚了：

- 既然 target verify 仍然是最大的 batched bucket；
- 那就直接问：
  - 单次 target verify 能不能更便宜？

### 10.1 Target static / compiled 路线为什么最后没有进入主线

我们非常直接地做了一个 target runtime compare：

- dynamic target
- static eager target
- static + compiled target

结果很清楚：

- 当前 HF-native SmolLM2 栈上，dynamic target 仍然是更好的简单基线；
- static eager 更慢；
- static + compiled 更慢得更多。

这件事的意义在于，它直接结束了一个非常容易反复纠缠的猜想：

- “是不是 target 也切成 static + compiled 就好了？”

至少在当前这台机器、当前 backend、当前模型家族下，答案可以先视为：

- 不是。

### 10.2 Attention backend 也确认过了：已经是 SDPA

我们还确认了一件事情：

- 当前 SmolLM2 target 已经在 `sdpa` attention 实现上了。

这意味着又一个常见猜想可以先排除：

- 不是“attention backend 还没切到更优实现”导致的问题。

### 10.3 `logits_to_keep=token_count`：一个值得保留的小优化

虽然 target static / compiled 不成立，但这一轮里我们还是找到了一项低侵入优化：

- 对 multi-token cached verify，显式传入 `logits_to_keep=token_count`

这个修改为什么值得保留：

1. 它不改变 correctness。
2. 它不引入太多维护面。
3. 在 direct target-model cached forward 的固定形状测量里，它确实能把 raw forward 再压下一些。

但它的局限也要说清楚：

- 它并没有从根本上改变 caller-level `target_cached_batched_verify_call` 的大头。
- 也就是说，它是“方向对的小优化”，不是“足以改写战局的大优化”。

### 10.4 这一段的最终结论

Target side 这一轮最重要的不是“提了多少速”，而是完成了清晰的收口：

- target dynamic path 仍是当前主线更好的选择；
- target static / compiled 现在不应该进入主线；
- target verify 的大头仍然主要是模型 forward 本身，而不是 Python 侧材料化和 bookkeeping。

这让后续判断轻松很多，因为我们不用再不断回头怀疑：

- “是不是 target 这边其实有个很大的漏项没试到？”

至少目前看，已经没有这种高优先级漏项了。

---

## 11. 这一阶段到底解决了哪些问题

这一阶段真正解决掉的问题，主要有下面这些。

### 11.1 我们解决了“compile 到底能不能在项目里真正用起来”

不是停留在口头上，而是把它落成了：

- 配置项
- adapter 接口
- smoke
- benchmark
- profile

并且分清楚了：

- `cudagraphs` 可用
- `inductor` 在 native Windows 上当前 blocked

### 11.2 我们解决了“wrapper 税到底是不是主要矛盾”

通过 phase-level profiling 和 loop-free runtime probe，我们基本证明了：

- 主要矛盾不是 Python wrapper；
- 而是 compiled draft decode runtime 本体的固定成本。

### 11.3 我们解决了若干不必要的 draft 调用

包括：

- deferred final proposal append
- batched greedy draft catch-up
- non-rewindable rejection replay 的 batched 化

这些都确实减少了 single-token draft 调用，属于很扎实的工程收益。

### 11.4 我们解决了 batched runtime 的鲁棒性问题

adaptive gamma 虽然没有赢下 wall-clock，但它逼我们修掉了：

- varying token counts 下 generic multi-token compiled wrapper 的脆弱性

现在 runtime 对 batched multi-token shape 变化的承受能力更强了。

### 11.5 我们解决了 target verify 路线里的几个悬而未决猜想

至少现在已经可以比较确定地说：

- 不是 target static / compiled 更优；
- 不是 attention backend 没切到位；
- 不是 batched append primitive 本身太差。

这种“排除法结论”本身就是很高价值的工程结果。

---

## 12. 哪些问题还没有解决，为什么没有解决

这一阶段结束后，仍然有几个问题没有真正解决。

### 12.1 最核心的未解问题：speculative 还没有稳定、显著地赢过 target-only

虽然已经出现过：

- speculative 某批次快于 target-only

但到当前为止，我们还不能诚实地说：

- 它已经在这条维护主线上稳定获胜。

原因不是一个单点 bug，而是更结构性的：

- draft decode runtime 仍然很贵；
- target verify 虽然被压缩了，但仍然不便宜；
- 任何“减少 target work”的策略，都会立刻面对“draft work 会不会反噬”的问题。

### 12.2 HF-native 路线的 ceiling 已经越来越明显

前面几轮优化越来越指向同一个事实：

- 当前 HF-native 路线下，compiled draft single-token decode 本体已经很像这条路径的 ceiling。

这并不是说项目没写好，而是说明：

- 继续在高层 Python 结构上抠，很可能越来越难换来数量级收益。

### 12.3 adaptive gamma 不能默认启用

因为它虽然减少 target calls，但没有带来更好的 wall-clock。

这说明它可以保留为实验开关，但还不具备主线资格。

### 12.4 target side 仍然没有一个“显然更强的新 backend”

我们已经试过：

- dynamic
- static eager
- static compiled

目前看没有哪条 target-side 替代路径在当前栈上形成明显优势。

所以 target 侧后续要么：

- 继续深挖 dynamic path 本体；
- 要么就必须接受“需要换更底层 runtime”的现实。

---

## 13. 这一阶段最大的几个方法论收获

这一阶段除了代码和 benchmark，本身也留下了几条很重要的方法论。

### 13.1 有些结论必须通过“排除掉多个常见猜想”才能建立

比如：

- 不是 wrapper 税；
- 不是 input_ids / cache_position 小开销；
- 不是 batched primitive 本身；
- 不是 attention backend 没切对；
- 不是 target static/compiled 漏试了。

当这些都被排掉以后，剩下的 runtime ceiling 判断才变得可信。

### 13.2 一个失败的 spike，价值也可能非常高

这阶段的代表性失败路线包括：

- `inductor + Triton` on native Windows
- manual CUDA graph runner 进入主线
- target static / compiled verify
- adaptive gamma 默认启用

它们虽然没有进入主线，但每一条都帮我们缩小了不确定性。

### 13.3 优化到后面，问题会从“怎么更快”变成“什么还值得继续维护”

这也是为什么我们最终撤掉了 manual CUDA graph runner。

它并不是“做不出来”，而是：

- 成本和收益不匹配。

这是一种非常成熟的工程判断。

### 13.4 性能优化必须同时盯住三层

这一阶段反复证明：

1. 算法层：
   - propose 多长
   - accept / reject 结构如何
2. 工作流层：
   - 哪些调用根本可以不做
   - 哪些调用可以合批
3. runtime 层：
   - 同一个逻辑形状，在不同 backend 下单次成本到底是多少

只盯其中一层，最后通常都会卡住。

---

## 14. 当前最真实的阶段性状态

如果尽量诚实地总结当前状态，我会这样描述：

这个项目现在已经不再是“一个可能正确、也可能只是碰巧跑通”的原型，而是一个：

- correctness 边界比较清楚；
- benchmark 方法学比较清楚；
- runtime 主瓶颈比较清楚；
- 失败路线也有明确历史记录；
- 可以继续做更深优化，也可以理性决定换 backend 的研究型工程原型。

这是一种很好的状态。

因为现在我们真正知道了：

- 哪些方向值得继续；
- 哪些方向当前不值得；
- 哪些问题是代码层面的；
- 哪些问题已经开始触碰 runtime/backend ceiling。

---

## 15. 如果你之后要继续学习，建议这样看

如果你要沿着这份文档对应的阶段继续学习，我建议按这个顺序：

1. 先读上一份续篇  
   `development_retrospective_20260321_performance_followup.md`

2. 再读当前性能主笔记  
   `performance_profiling_notes.md`

3. 再看当前维护主线的 HF adapter  
   `src/specdec/adapters/hf.py`

4. 再看 decoder 里和调用形状优化最相关的部分  
   `src/specdec/decoder.py`

5. 再看 runtime probe 工具  
   `src/specdec/probing.py`

6. 再回过头对照 benchmark / profile / probe artifact

最值得对照看的 artifact 包括：

- `outputs/benchmarks/benchmark_20260321_224322.json`
- `outputs/profiles/profile_20260321_224412.json`
- `outputs/profiles/profile_20260322_010253.json`
- `outputs/probes/decode_runtime_probe_20260322_012808.json`
- `outputs/benchmarks/benchmark_20260322_020033.json`
- `outputs/profiles/profile_20260322_020048.json`
- `outputs/profiles/profile_20260322_022451.json`
- `outputs/benchmarks/benchmark_20260322_024654.json`
- `outputs/profiles/profile_20260322_024824.json`
- `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032834.json`
- `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032846.json`
- `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032927.json`
- `outputs/benchmarks/benchmark_20260322_033106.json`
- `outputs/profiles/profile_20260322_033055.json`

如果你是从学习角度来读，这些 artifact 最好不要孤立看数字，而是总是带着三个问题去看：

1. 这次测量试图回答什么问题？
2. 这个 artifact 的结论为什么可信？
3. 它改变了我们后面哪一个工程决策？

---

## 16. 一句话版本的当前结论

如果把这第三份续篇压缩成一句话，那么就是：

我们已经把 SmolLM2 + HF-native 这条 speculative decoding 主线在 runtime 层挖到了一个相当深入的程度，明确证实了当前主要瓶颈已经不再是高层 Python 实现税，而是 draft decode 与 target verify 在当前 backend 下的真实 forward 成本；因此后续真正有潜力的突破，要么来自进一步重构调用形状和 target verify 频率，要么就来自更底层、更适合 decode 的 runtime 方案，而不是继续无止境地在高层包装层上做小修小补。
