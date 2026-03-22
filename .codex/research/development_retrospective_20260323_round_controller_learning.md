# Speculative Decoding Mini 开发复盘（六）
## 从 Heuristic Proposal Policy 到 Learned Round-Level Controller

## 1. 这份文档的定位

这是一份新的延续性复盘文档，承接前面的几份材料：

- `development_retrospective_20260321.md`
- `development_retrospective_20260321_performance_followup.md`
- `development_retrospective_20260322_runtime_deep_dive.md`
- `development_retrospective_20260322_system_followup.md`
- `development_retrospective_20260322_proposal_policy_followup.md`

如果说前几份文档主要回答的是这些问题：

1. 这个项目为什么这样搭起来。
2. 为什么先做 toy correctness，再接真实 Hugging Face 模型。
3. 为什么 Qwen 在当时的 `transformers` 语义下不适合作为 cached-batched verify 的维护主线。
4. 为什么后来切到 SmolLM2，以及如何把 `greedy + cached_batched` 路径恢复到 exact correctness。
5. 为什么在 correctness 已经恢复、target calls 也压下去之后，wall-clock 还是不够理想。

那么这份文档重点讲的是更靠后的这一段：

1. 当我们已经把 runtime 热点基本摸清之后，为什么优化重心开始从“继续抠单次 forward”转向“proposal policy / controller”。
2. 我们具体是如何把 proposal policy 从手工 heuristic，一步一步推进到 calibrated round controller，再推进到 learned binary controller，最后推进到 learned total-length controller 的。
3. 在这个过程中，哪些问题已经真正解决，哪些问题只是被澄清，哪些问题依然没有解决。
4. 当前维护主线的真实状态是什么，下一步为什么应该往哪里继续走。

这份文档会尽量避免写成 changelog。重点不是“改了哪些代码”，而是：

- 我们当时在试图回答什么问题。
- 为什么要这样设计实验和代码。
- 哪些直觉后来被证明是错的。
- 哪些结论现在已经足够稳定，可以作为后续学习和开发的基础。

---

## 2. 写这份文档时，项目已经处在什么状态

进入这一阶段时，项目已经不再是“算法刚刚跑起来”的阶段，而是进入了一个更真实、更工程化的阶段。

### 2.1 当前维护主线

当前维护主线大致是：

- draft model:
  - `HuggingFaceTB/SmolLM2-135M`
- target model:
  - `HuggingFaceTB/SmolLM2-1.7B`
- runtime:
  - `transformers + torch`
- draft runtime:
  - `static cache + torch.compile(..., backend='cudagraphs')`
- target runtime:
  - `dynamic cache + cached_batched verify`
- sampling:
  - `greedy`

### 2.2 correctness 基线已经稳定

到这一阶段时，下面这些关键 correctness 决策已经稳定下来：

- `decode.target_verify_mode = cached_batched` 时，`target-only` 基线不再使用旧的 incremental cached baseline，而是切到 `exact_full_forward`。
- `greedy` 路径不再沿用一般采样语义，而是单独做 deterministic verify/correct：
  - accept iff `draft_token == argmax(target_logits)`
  - reject 时直接发 `argmax(target_logits)`

这两个决策非常重要，因为它们解决了后面所有 benchmark 的前提问题：

- 我们到底在和谁比。
- speculative 路径和 target-only 路径是不是在做同一件事。
- benchmark 上看到的“快/慢”，究竟是不是可解释的。

### 2.3 runtime 热点已经被基本定位

在这份文档开始对应的阶段之前，我们已经知道：

- 高层 Python wrapper 不是主要瓶颈。
- trace / metrics / sampling 这些外围 bookkeeping 不是主要瓶颈。
- draft side 的单 token decode 很贵。
- target side 的 cached-batched verify 也不便宜。

也就是说，问题已经从“哪里慢还不知道”，转变成了：

- 当单次调用成本已经比较难继续大幅压低时，能不能通过更好的 proposal policy，减少不值得发生的调用。

这就是为什么 proposal policy / controller 开始成为主角。

---

## 3. 为什么我们开始怀疑：继续扫 heuristic 阈值已经不够了

在这一阶段开始之前，我们已经做过不少 heuristic 工作，尤其是围绕：

- `proposal_logit_gap_threshold`
- `proposal_logit_gap_start_step`
- round-level speculate-or-not gating

这些工作带来了两个很重要的结论。

### 3.1 第一个结论：heuristic 不是没用，而是有明显 tradeoff

我们后来把旧的 top-1 probability 信号换成了更轻的 `top1 - top2 logit gap`。
这样做的好处是：

- 避免额外做 `logsumexp`
- 减少 heuristic 自己的计算负担
- 让 greedy proposal path 的“置信度信号”更直接、更轻

这条线是有效的。它确实能：

- 在某些情况下减少 draft continuation
- 带来一部分 wall-clock 改善

所以 heuristic 不是“完全没用”，而是真实有收益的。

### 3.2 第二个结论：heuristic 的收益很快就见顶

但当我们继续做 interleaved threshold sweep 时，事情开始变得很清楚：

- 在当前维护主线 `gamma = 2` 下，像 `gap threshold = 1.0` 这样的点，已经接近 heuristic 的比较好位置。
- 再往更高 threshold 推，往往会出现：
  - draft calls 再少一点
  - 但 target verify 频率被抬回来
  - acceptance 下降
  - 总 wall-clock 并没有继续明显变好

这意味着一个很重要的工程判断开始出现：

- 继续只靠扫 threshold，已经很难再得到结构性的新信息。

换句话说，我们需要从“手工规则调参”，进入“显式建模决策收益”的阶段。

---

## 4. proposal controller 的核心想法是什么

### 4.1 它要解决的不是“能不能 propose”，而是“值不值得继续 propose”

heuristic 的逻辑本质上是：

- 如果当前 gap 不够大，就早点停。

这当然有用，但它只是在看一个局部信号，没有显式比较：

- 继续 proposal 的成本
- 继续 proposal 的期望收益
- 当前 round state 对未来 acceptance 的影响

proposal cost-model controller 想解决的是一个更完整的问题：

- 如果我现在已经观察到了前面若干个 proposal token 的 gap，
- 那么在当前这个 round 里，应该把 proposal 长度停在多少才最划算。

这一步很重要，因为它把“早停”从一个规则问题，变成了一个 expected-cost / expected-value 决策问题。

### 4.2 从 step-level 走向 round-level

最开始的 controller 还比较朴素，主要依赖几个显式 cost：

- `proposal_cost_model_draft_append_ms`
- `proposal_cost_model_future_token_value_ms`
- `proposal_cost_model_target_verify_ms` 或 verify cost schedule

再配合一个由 gap 推 acceptance 的估计。

但很快我们就意识到，这还不够。因为真正的问题不是：

- “下一步要不要继续”

而是：

- “这一轮的总 proposal 长度应该选多少”

对于当前主线 `gamma = 2` 来说，这个问题看起来像在比较：

- 长度 `1`
- 长度 `2`

但它背后的建模方式已经是 round-level 的。这个思想后来直接演化成了：

- `best_total_score`
- `greedy_marginal`
- learned binary round controller
- learned total-length round controller

---

## 5. acceptance calibration 为什么是必要的

controller 想做 expected-cost 决策，就必须估计未来 token 被 target 接受的概率。

如果没有 calibration，controller 的逻辑就只能停留在：

- gap 大，大概更容易被接受
- gap 小，大概更不容易被接受

这在直觉上没错，但工程上远远不够，因为 acceptance 会受到多种上下文影响：

- 当前 draft 的 layer variant
- previous round state
- 当前是 proposal 的第几步
- 当前 gap 所落入的区间

于是我们做了 gap -> acceptance calibration artifact。

### 5.1 calibration artifact 大概存了什么

核心设计是按 context 分桶统计：

- `layer_variant`
- `previous_round_state`
- `step_index`
- `gap bin`

再配合：

- `smoothing_alpha`
- `min_bin_samples`
- `min_step_samples`

让在线估计时可以按层级回退：

1. 先找最具体的 context + step + bin。
2. 不够时退到更粗的 context prior。
3. 再不够时退到 default prior。

这样设计的目的是：

- 一方面尽量保留真实差异，
- 另一方面避免因为样本稀疏而让 controller 被极端噪声牵着走。

### 5.2 layer-conditioned calibration 为什么关键

后来很快就发现，cropped draft 或变体 draft 的质量变化，往往比 runtime 下降更严重。

也就是说：

- draft 更便宜，不代表 speculate 更值钱。

如果 calibration 不按 layer variant 区分，controller 很容易把“便宜”误当成“划算”。这会直接导致：

- 更激进地 speculate
- acceptance 掉得更厉害
- target verify 被重新抬回来
- 最终 wall-clock 反而更差

这一点后来也在 joint search 和 controller compare 中不断被重复验证。

---

## 6. 这一条线最先暴露出来的工程问题

proposal controller 真正接入真实模型以后，最先暴露出来的不是调参问题，而是两个很典型的工程接口问题。

### 6.1 第一个问题：calibration artifact 一度是空的

问题表面现象是：

- calibration CLI 跑完了
- 也生成了 artifact
- 但真正用起来时，artifact 里面没有有效的 gap 数据

根因在于一个很容易忽略的实现细节：

- 正常 speculative run 在 controller / heuristic 都关闭时，默认不会计算 greedy proposal gap
- 但 calibration 恰恰需要在这种场景下仍然收集 gap

这意味着：

- calibration 虽然“跑完了”，
- 但并没有真正把需要的数据收上来

解决方式是：

- 在 generate 路径里显式增加 `collect_greedy_proposal_logit_gaps`
- 把这个开关一路传到 `_propose(...)`
- 修改 gap 计算条件，使 calibration 可以强制收集 gap
- calibration CLI 也相应改成用这个显式开关

这是一个很值得记住的工程经验：

- 有时候问题不是模型估计错了，而是训练/校准数据其实根本没被正确采上来。

### 6.2 第二个问题：controller 一开始读不进 calibration payload

第二个问题更像一个典型的“生产者-消费者 payload 形状不一致”：

- calibration CLI 输出的是一个带 wrapper 的 payload
- controller loader 最初只接受“裸 calibration artifact”

于是出现了：

- 生产者和消费者各自都“看起来合理”
- 但两边对 payload 形状的预期不一致

修复方式是：

- 让 `GapAcceptanceCalibrationModel.from_payload(...)` 同时接受：
  - 纯 calibration payload
  - 顶层带 `{"calibration": ...}` 的 wrapper payload

这个修复的价值在于：

- CLI 产物终于可以直接被 controller 消费
- 不再需要人为二次处理 artifact

---

## 7. 一个非常关键的真实 bug：controller 一度退化成 proposal length = 1

这是这一阶段最值得学习的一段，因为它展示了：

- benchmark 不变，不一定是“参数不敏感”
- 也可能是 controller 实际上已经结构性退化了

### 7.1 问题现象

我们当时扫 `proposal_cost_model_future_token_value_ms`，从一个值扫到更高值，结果发现：

- `target_model_calls`
- `draft_model_calls`
- `acceptance_rate`

几乎都不变。

这非常不正常。因为如果 controller 真在做 cost-based decision，这么关键的 scalar 不应该完全没有影响。

### 7.2 我们是怎么定位的

这次我们没有继续盲扫 benchmark，而是回到 round trace 级别，直接看：

- `selected_total_length`
- `best_score_ms`
- `stop_score_ms`
- `acceptance_context_key`
- `proposal_round_state`

结果一下就看清楚了：

- controller 在真实运行中根本没有选过长度 `2`
- 所有 speculative rounds 都退化成了 `proposal_length = 1`

也就是说：

- 它不是“偶尔更保守”
- 而是实际上已经塌成了 gamma=1 风格的路径

### 7.3 真正根因

根因不是 benchmark 噪声，而是 acceptance-model 的 future-step fallback 逻辑。

在当时的 `gamma = 2` 主线里：

- calibration 稳定收集到的是 `step = 1` 的 gap 数据
- 但 `step = 2` 由于 proposal 语义的原因，经常没有足够直接样本

于是 artifact 里经常只有：

- `by_step["1"]`

而没有可靠的：

- `by_step["2"]`

修复前的 `prior_accept_probability(...)` 回退逻辑过于粗暴：

- 如果你请求 `step = 2`
- 但当前 context 没有 `step = 2`
- 它直接退回全局 default prior

这样会导致一个大偏差：

- 当前 context 本身也许并不悲观
- 但 controller 对 future step 的估计却突然掉到一个很保守的全局值

结果就是：

- “从长度 1 继续到长度 2”的增量收益被系统性压成负数
- controller 自然永远不会选长度 2

### 7.4 这个问题是怎么修的

修复核心不是调参数，而是修正 fallback 语义：

- 优先用当前 layer/state context 内的 overall prior
- 只有在 context 信息也不足时，才退到更全局的 default

这个修复后，controller 才真正回到了“可以响应 cost 参数变化”的状态。

这是一类很典型、也很隐蔽的工程问题：

- 表面看像调参无效，
- 其实是估计函数的 fallback 语义把整个控制面压死了。

---

## 8. 我们如何证明：减少 draft continuation 有时确实比少做 target verify 更值钱

这一步非常重要，因为它改变了我们对 controller 优化方向的理解。

### 8.1 我们先做了真实模型 controller compare

在维护主线上，我们比较过：

- heuristic
- `best_total_score`
- `greedy_marginal`
- `greedy_marginal + after_full_accept guardrail`

其中一个很典型的现象是：

- 某些 guardrail 会让 target calls 上升
- 但 draft calls 下降更多
- 最终 wall-clock 反而略有改善

如果只看“target calls 上去了”，很容易误判为 controller 更差。
但当时我们专门做了 microcost readback，才把这个 tradeoff 解释清楚。

### 8.2 我们测了 draft 和 target 的微观成本

当时的 probe 结果大意是：

- 一个 draft single-token append 大约比一个 1-token target verify 更贵

于是就出现了一个非常重要的结论：

- 在当前 HF-native SmolLM2 维护主线上，
- “少一次 draft continuation，多一次 target verify”
- 不一定是坏交换，
- 反而可能是 wall-clock 上划算的交换

这件事非常关键，因为它直接解释了后面 learned controller 的一个重要现象：

- 它们有时并没有进一步压 target calls
- 但仍然可能比 heuristic 更快一点

这不是“结果怪”，而是 runtime 成本结构本身决定的。

---

## 9. 从 heuristic controller 到 learned binary round controller

当我们确认 heuristic 收益开始见顶后，下一步自然是：

- 不再只靠手写规则，
- 而是尝试让 controller 从数据里学习“在当前状态下是否还值得多 speculate 一步”。

### 9.1 为什么先做 learned binary，而不是一上来就做 full round selector

这是一个很典型的工程取舍。

我们没有一开始就上复杂模型，而是先做一个更小、更容易验证的版本：

- 在已经观察到 `k` 个 draft proposal gap 之后，
- 只决定：
  - 停在 `k`
  - 还是继续到 `k + 1`

这样做的好处是：

- 数据构造简单
- 训练目标简单
- runtime 集成风险更低
- 更容易和现有 heuristic/controller 做 apples-to-apples 对比

### 9.2 learned binary 是怎么做的

这条线新增了完整的训练与推理闭环：

- 从真实 round trace 中抽样
- 构造 feature
- 训练 `linear` 或 `mlp`
- 存 artifact
- runtime 加载 artifact
- 每观察到一个新的 gap，就做一次 continue/stop 预测

它不是一个离线报告，而是 repo 内真正可运行的能力。

### 9.3 这条线里一个很重要的数据工程修复

真实 greedy trace 里，某些 proposal step 的 `top1-top2 logit gap` 会变成 `inf`。

如果不处理，哪怕某个权重是 `0`，也会出现：

- `0 * inf -> nan`

然后把整个 controller 的输出污染掉。

所以 learned controller 里专门加了 gap sanitization：

- `nan -> 0.0`
- `inf -> clamp to +12.0`
- `-inf -> clamp to -12.0`
- 正常 gap 也做上界裁剪

这一步很值得学习，因为它说明：

- learned path 的失败，很多时候不是模型结构不够强，
- 而是输入统计特性没先处理干净。

### 9.4 learned binary 的真实模型结果

我们当时拿 10 个 prompt 做了真实 artifact 训练，并比较了 linear 和 MLP。

其中一组代表性结果是：

- heuristic baseline:
  - wall time `1.790151 s`
  - `35.7541 tok/s`
  - target calls `29`
  - draft calls `41`
- learned binary controller:
  - wall time `1.747761 s`
  - `36.6287 tok/s`
  - target calls `33`
  - draft calls `37`

这组结果非常重要，因为它说明：

- learned controller 不是“只在训练脚本里成立的概念”
- 它在真实模型 compare 中确实产生了一个小幅正收益

但它也暴露出一个限制：

- 收益主要来自少做 draft continuation
- 并不是靠更少的 target verify 获得的

也就是说，learned binary 学到的更像是：

- “什么时候继续 speculate 不划算”

而不是：

- “怎样通过更好的 round-length 决策，让 target verify 总体更少”

---

## 10. 为什么 learned binary 还不够

learned binary 的优点是低风险、容易接入。
但它有一个天然局限：

- 它始终只在做 `k` vs `k + 1` 的局部二分类。

这意味着它仍然不是一个真正的 round-level selector。

它回答不了的问题是：

- 在当前 round state 下，长度 `1` 和长度 `2` 谁更划算，我是不是应该直接选一个总长度，而不是每一步都做局部 stop/continue。

这也是为什么我们后面要继续升级到：

- learned total-length round controller

---

## 11. 从 learned binary 升级到 learned total-length round controller

这一步是本阶段最重要的模型升级。

### 11.1 升级目标

用户的要求其实很明确：

- acceptance / quality 信号要更直接地并进 feature
- controller 不要再停留在 `k vs k+1` 二分类
- 要升级成真正的 round-level expected total cost selector

这正好对应 learned total-length 的设计目标。

### 11.2 设计思路

这次我们不再为每个观察点只构造一个“继续/停止”标签，
而是对同一个 `decision_id` 构造多个 candidate：

- 一个 observed stop candidate
- 一个或多个更长的 candidate total length

对每个 candidate 都计算：

- candidate realized utility
- candidate baseline score
- candidate gain-vs-stop
- candidate verify cost
- candidate expected emitted tokens

runtime 的行为也随之改变：

- 不再只问“继续一步吗”
- 而是枚举当前 round 的所有 candidate `total_length`
- 对每个 candidate 打分
- 选择预测 utility 最优的那个总长度

### 11.3 acceptance / quality 信号是怎么更直接并进 feature 的

这是这次升级真正的重点。

新的 feature 不再只看 prefix gap 摘要，而是显式引入了：

- observed cumulative acceptance summaries
- observed marginal acceptance summaries
- `quality_adjustment`
- candidate verify cost
- candidate expected emitted tokens
- candidate baseline score
- candidate baseline gain-vs-stop

这意味着 controller 在做决定时，不再只是凭“局部 gap 大小”，而是更接近在使用：

- 当前观察到的 acceptance 质量
- 当前 round 的价值结构
- 继续 proposal 的未来代价

### 11.4 一个很关键的工程设计：训练和 runtime 共用 candidate builder

这次我们专门避免了一个很常见的坑：

- 离线训练时的 candidate 语义是一套
- runtime 推理时的 candidate 语义又是一套

所以专门把共享逻辑提取成：

- `build_learned_round_controller_total_length_candidate_infos(...)`

这样做的好处是：

- 训练和推理使用同一套 candidate construction semantics
- 后面如果 candidate 语义改动，不会出现 train/infer 偏移

这是一个非常典型的软件工程收益：

- 很多看似是“模型问题”的东西，实际来源是训练时和运行时语义不一致。

### 11.5 artifact 形态也升级了

之前的 learned binary artifact 只需要输出：

- `binary_continue_probability`

这次的 learned total-length artifact 需要支持：

- `candidate_utility_ms`

所以 artifact 结构也升级了，同时保留 backward compatibility。

这一步工程上也做得比较干净：

- `learned_binary` 继续可用
- 新模式 `learned_total_length` 单独受控
- decoder 初始化时会显式校验 artifact prediction mode，避免错用

---

## 12. learned total-length 的真实结果告诉了我们什么

这次真实模型 compare 的代表性结果是：

- heuristic:
  - wall time `1.4961 s`
  - `42.79 tok/s`
  - target calls `29`
  - draft calls `41`
- learned total-length:
  - wall time `1.4515 s`
  - `44.10 tok/s`
  - target calls `36`
  - draft calls `35`

### 12.1 哪些问题已经被真正解决

这条结果说明，下面这些事情已经是“真解决”了，而不是概念验证：

- acceptance / quality 信号已经被更直接地并入 learned feature。
- controller 已经不再是伪装成 learned 的 stop/continue classifier。
- runtime 已经能做真正的 round-level candidate-length selection。
- 整条链路从离线训练、artifact 落盘、运行时加载、trace 可视化到真实模型 compare，已经全部接通。

### 12.2 这个结果最值得注意的地方

最值得注意的是：

- learned total-length 的 wall-clock 比 heuristic 略快
- 但 target calls 反而更高
- draft calls 更低

这再一次说明：

- 当前这条 HF-native SmolLM2 维护主线上的最优 operating point，
- 不一定对应“更少的 target verify”，
- 而可能对应“更少的 draft continuation”

这和前面 guardrail 及 microcost 分析的结论是一致的。

### 12.3 但它没有解决什么

它还没有解决的关键问题是：

- 我们真正想要的，不只是“比 heuristic 稍微更快一点”
- 更是“能不能把 speculative 推到稳定明显优于 target-only 的状态”

而 learned total-length 当前还没有给出这个答案。

更具体地说，它现在更像是：

- 找到了一个稍微更好的 runtime 交换点

而不是：

- 真正学会了如何显著压低 target-side 总工作量

---

## 13. 这个阶段里，哪些问题算“已解决”

这里需要把“已解决”和“只是澄清”严格区分开。

### 13.1 真正已解决的问题

1. proposal policy 已经从手工 heuristic 发展成了完整的 calibrated / learned controller 体系。
2. acceptance calibration 的数据收集和 artifact 消费链已经打通。
3. controller 从“只会局部 stop/continue”升级到了真正的 round-level total-length selection。
4. learned artifact 已经形成稳定的工程闭环：
   - 训练
   - 保存
   - 加载
   - runtime 推理
   - trace 暴露
   - benchmark 对比
5. 一些关键 bug 已被明确修复：
   - calibration artifact 为空
   - calibration payload loader 不匹配
   - future-step fallback 过度保守导致 controller 退化
   - learned 输入中的 `inf/nan gap` 污染

---

## 14. 哪些问题算“已经澄清，但还不能说解决了”

这一类问题很重要，因为它们经常最容易被误写成“我们已经优化完了”。

### 14.1 target calls 不是唯一目标

这一点现在已经澄清得很清楚：

- 在当前维护主线里，少做 draft continuation 有时比少做 target verify 更值钱。

这不是 bug，而是 runtime 成本结构决定的。

但这并不等于我们已经“优化完 controller”了。它只说明：

- controller 的目标函数不能再用“少 target calls”替代。

### 14.2 heuristic 不是错误路线，但它确实开始见顶

这一点也已经很清楚：

- heuristic 在早期和中期是有实际收益的
- 但到了当前阶段，它越来越像一个有效但有限的 baseline

所以 heuristic 不是“错了”，而是：

- 它已经不足以承载下一阶段的主要优化工作

### 14.3 learned controller 已经有正收益，但收益还不够稳定、也不够深

learned binary 和 learned total-length 都已经在真实模型上表现出小幅正收益。
这说明方向是成立的。

但它还不能被过度解读成：

- “learned controller 已经把 speculative 完全做成了”

当前更准确的说法是：

- learned controller 已经成为值得继续迭代的维护主线
- 但还不是最终答案

---

## 15. 哪些问题依然没有解决

### 15.1 最大未解问题：还没有建立对 target-only 的稳定明显优势

这是当前阶段最核心的未解问题。

我们已经做到：

- correctness 恢复
- target verify 机制稳定
- proposal controller 从 heuristic 发展到 learned round selector
- 某些 compare 中相对 heuristic 有小幅优势

但我们仍然没有建立一个足够稳定、足够有说服力的结论：

- 在维护主线和真实 benchmark 条件下，speculative 已经稳定明显优于 target-only

为什么没解决：

- 当前 HF-native runtime 的 draft single-token decode 仍然很贵
- target cached-batched verify 也不便宜
- controller 虽然能改善 operating point，但还没学到足够强的“总成本最优”策略

### 15.2 learned target 仍然只是 utility proxy，不是真实 wall-clock oracle

当前 learned total-length 回归的是 candidate utility proxy。

这已经比纯 heuristic 强很多，但它仍然不等于：

- 真实 wall-clock 最优控制

为什么没解决：

- 真实 wall-clock 带噪声
- prompt 间差异大
- 在线 cost 结构不是完全静态
- 当前样本规模和 feature 集还比较有限

### 15.3 acceptance / quality 建模还可以继续增强

虽然我们已经把 acceptance / quality 更直接并进 feature 了，但还远没到“建模完成”的程度。

仍然可能继续增强的方向包括：

- 按 layer variant / round state 做更细致的质量建模
- 更直接地把 acceptance residual / calibration residual 并进 controller
- 用更丰富的 round state 特征描述当前 proposal 环境

为什么没解决：

- 这类增强需要更多 trace 数据和更稳定的 compare runner
- 否则很容易只是把噪声学进去

### 15.4 learned model 结构仍然偏轻

目前这条线主要用了：

- linear
- 小型 MLP

这保证了工程上容易维护、易于解释、易于落地。
但它也意味着：

- 模型表达力有限

为什么没解决：

- 我们当前仍处在“先把闭环做稳”的阶段
- 如果太早上更复杂模型，可能会把训练不稳定、数据质量和 runtime 集成风险混在一起

---

## 16. 这一阶段最重要的工程方法论收获

这一段我觉得对你后续学习最有帮助，因为它已经不只是这个项目本身，而是做系统型 ML 工程时很通用的经验。

### 16.1 不要把“调不动 benchmark”误判成“参数没用”

有时候 benchmark 不变，不是参数无效，而是：

- controller 实际上已经结构性退化了
- 某个 fallback 语义把控制面压死了

这次 proposal length 退化成 `1` 的问题，就是非常典型的例子。

### 16.2 训练链路和 runtime 链路必须共享语义

如果 candidate construction、feature 语义、state label 体系不共享：

- 你很容易以为“模型没学好”
- 其实是 train / infer 根本不在同一个问题上工作

这也是为什么这次要专门抽出 shared candidate builder。

### 16.3 真正值得长期维护的优化，不只是“能跑”，还要“值得维护”

这一阶段我们已经反复遇到这个问题：

- 有的 spike 是能跑的
- 甚至局部结果也不错
- 但它增加了太多维护面，或者 correctness 风险，或者平台脆弱性

这类方案不应该轻易进主线。

### 16.4 要学会区分三种状态

后面读项目时，你要特别注意这三种不同状态：

1. 真解决了
2. 澄清了，但还没解决
3. 明确知道这条路暂时不值得继续投

如果把这三种状态混起来，复盘会变得非常混乱。

---

## 17. 当前建议的阅读顺序

如果你之后想系统地学习这一阶段，我建议按下面顺序看。

### 17.1 先看连续复盘

1. `development_retrospective_20260321.md`
2. `development_retrospective_20260321_performance_followup.md`
3. `development_retrospective_20260322_runtime_deep_dive.md`
4. `development_retrospective_20260322_system_followup.md`
5. `development_retrospective_20260322_proposal_policy_followup.md`
6. 本文档

### 17.2 再看专题研究笔记

- `controller_tradeoff_20260323.md`
- `learned_round_controller_20260323.md`
- `learned_total_length_round_controller_20260323.md`
- `proposal_policy_joint_search_20260322.md`
- `cost_model_controller_and_joint_search_20260322.md`

### 17.3 最后看代码

建议优先看这些文件：

- `src/specdec/decoder.py`
- `src/specdec/learned_controller.py`
- `src/specdec/benchmarking.py`
- `src/specdec/config.py`
- `src/specdec/cli.py`

理解顺序建议是：

1. 先看 decoder 里 controller 在 runtime 的接线方式。
2. 再看 learned_controller 里数据构造、artifact 和训练逻辑。
3. 最后看 benchmarking / CLI，理解这些能力是如何被真实跑起来并产生 artifact 的。

---

## 18. 当前阶段的简短结论

如果要用几句话概括这一阶段，最准确的说法大概是：

- 我们已经把 speculative proposal policy 从“手工 heuristic”推进到了“可训练、可落盘、可运行、可 benchmark 的 learned round-level controller”。
- 这条线已经在真实模型上给出小幅正收益，说明方向是成立的。
- 但当前收益仍然主要来自减少 draft continuation，而不是显著压低 target-side 总工作量。
- 因此，下一阶段最值得继续做的，不是重新回到简单 heuristic 调参，而是继续把 controller 的目标函数、特征和数据驱动能力做深，让它更接近真实总成本最优。

这也是当前项目最真实的状态：

- 不是“已经做完了”
- 也不是“还只是概念验证”
- 而是已经形成了一条可持续推进、并且值得继续投入的工程主线

