# Speculative Decoding Mini 开发复盘（五）
## 从 Heuristic 早停到 Calibrated Round-Controller 的工程化闭环

## 1. 这份文档的定位

这是一份新的续写型复盘文档，承接前面的几份材料：

- `development_retrospective_20260321.md`
- `development_retrospective_20260321_performance_followup.md`
- `development_retrospective_20260322_runtime_deep_dive.md`
- `development_retrospective_20260322_system_followup.md`

如果前四份文档解决的是这些问题：

1. 这个项目是怎么从零搭起来的。
2. 为什么我们先做 toy correctness，再接 Hugging Face 真实模型。
3. 为什么 Qwen 路线在当时的 `transformers` 语义下不适合作为继续推进 cached batched verify 的主线。
4. 为什么后来切到 SmolLM2，以及如何把 `greedy + cached_batched` 路径恢复到 exact correctness。
5. 为什么 speculative 在 correctness 恢复以后仍然不够快，以及我们如何把主要热点击穿到 draft decode / target verify。

那么这一份文档关注的是再往后的一段，也就是：

- 当我们已经知道“simple heuristic 有用，但不够系统”
- 也已经知道“draft 单 token runtime 很贵”
- 并且明确想继续坚持 HF-native 路线

之后，我们是怎样一步步把 proposal policy 从“手工 heuristic”推进到“数据驱动的 calibrated round-controller”的。

这份文档会重点回答下面这些问题：

1. 当时项目已经处在什么状态，为什么我们开始把优化重点转向 proposal policy。
2. 我们为什么认为单纯继续扫 logit-gap threshold 的收益开始见顶。
3. round-level controller 是怎么设计出来的，它和之前 heuristic 的根本区别是什么。
4. 我们具体做了哪些真实模型实验，遇到了哪些工程 bug 和认知偏差。
5. 哪些问题已经解决了，具体是怎么解决的。
6. 哪些问题还没有解决，为什么暂时不能算“已经解决”。
7. 如果你之后想继续学习或扩展这一段工作，应该按什么顺序阅读代码、配置和 artifact。

这份文档不是 changelog，也不是简单结果汇总。它的目标是把这一段工程推进过程中的“思路转折”“错误假设”“修正依据”和“当前真实边界”写清楚。

---

## 2. 写这份文档时，项目已经处在什么状态

进入这一阶段时，项目已经具备了非常重要的基础：

- 主维护模型对已经稳定在：
  - draft: `HuggingFaceTB/SmolLM2-135M`
  - target: `HuggingFaceTB/SmolLM2-1.7B`
- 主维护 runtime 已经稳定在：
  - `transformers + torch`
  - draft: `static cache + torch.compile(..., backend='cudagraphs')`
  - target: `dynamic cache + cached_batched verify`
- `greedy` 路径已经恢复 exact correctness：
  - accept iff `draft_token == argmax(target_logits)`
  - reject 时直接发 `argmax(target_logits)`
- `target-only` 基线已经切换到 `exact_full_forward`
- profiling、benchmark、runtime probe 三套基础设施已经建立
- 已经能稳定复现“speculative 在 correctness 上完全对齐，但 wall-clock 不一定赢”的现象

换句话说，我们已经不再处于“算法可能写错了”的阶段，而是处于一个更难、也更真实的工程阶段：

- correctness 基本稳定
- runtime 热点基本知道在哪里
- heuristic 已经能带来一些收益
- 但“为什么有时赢、有时不赢”“为什么参数一改就变形”“怎样把这件事做成可持续优化的系统”还没有真正理清

这也是 proposal policy 开始成为主角的原因。

---

## 3. 为什么我们开始怀疑：单纯继续扫 heuristic 已经不够了

在这一阶段开始之前，我们已经做过不少 heuristic 工作，尤其是围绕：

- `proposal_logit_gap_threshold`
- `proposal_logit_gap_start_step`
- round-level speculate-or-not gating

这些工作有两个很重要的结论。

### 3.1 第一个结论：heuristic 是有用的

`top1 - top2` logit gap 替代旧的 top-1 probability 以后，主线 heuristic 的确变得更轻、更干净，也能减少一部分 draft single-token proposal append 次数。

这意味着 heuristic 不是“完全没用”，而是真实存在 tradeoff：

- threshold 小了，proposal 不会缩短太多，收益有限
- threshold 大了，target verify 会被抬回去，收益又会被吃掉

### 3.2 第二个结论：heuristic 的收益很快会见顶

我们后来做了 interleaved threshold sweep，结果非常清楚：

- `1.0` 大致是当前主线 `gamma = 2` 下最好的 heuristic 点
- 再往上推，比如 `1.5 / 2.0 / 3.0`
  - 有时确实还能再省少量 draft calls
  - 但 target calls 会更明显地反弹
  - 总 wall-clock 并没有继续变好

这意味着一个很重要的工程判断开始出现了：

- 我们大概已经把“简单 threshold heuristic”的低风险收益吃得差不多了。

这时如果继续只做：

- 再扫几个 threshold
- 再扫几个 start step
- 再凭直觉调一调 cooldown

很容易进入“看起来还在优化，实际上没有新的结构性信息”的阶段。

所以我们需要一个更系统的问题表述：

- speculative 要不要继续，不应该只靠一个手工 heuristic
- 而应该开始回答：
  - “再多 speculate 一步值不值”
  - “在当前 round state 下，未来 token 的期望收益是多少”
  - “不同 draft 质量下，这个判断是否应该变化”

这就自然把我们推向了 cost model controller。

---

## 4. proposal controller 的核心想法是什么

### 4.1 它想解决的不是“采样”，而是“值不值”

旧 heuristic 的逻辑本质上是：

- 如果当前 gap 太小，就早停

它有用，但它只是在看“局部信号”，没有真正建模：

- 继续 speculate 一步的代价
- 继续 speculate 一步的预期收益
- 当前 round state 对未来 acceptance 的影响

cost-model controller 要解决的是这个更完整的问题：

- 如果我现在已经看到了前面若干 proposal token 的 gap，
- 那么在当前 round 里，长度 `L=1`、`L=2`、`L=3` … 哪个总长度最划算？

这里的“划算”不是拍脑袋，而是一个显式的 expected-cost / expected-value 比较。

### 4.2 我们先做的是 proposal-level cost model controller

第一版 cost model controller 还比较朴素：

- 继续 proposal 的代价：
  - `proposal_cost_model_draft_append_ms`
- 未来一个 token 的价值：
  - `proposal_cost_model_future_token_value_ms`
- 由 gap 推 acceptance 的方法：
  - 最开始是简单 logistic 风格映射

它比 heuristic 进了一步，但仍然不够完整，因为它仍然没有真正吃进去：

- layer variant
- round state
- future step 的 acceptance 结构

所以这条线后来自然又演化成了 round-level controller。

### 4.3 round-level controller 的关键升级

round-level controller 和前面的 proposal-level / heuristic 最大区别有两个：

1. 它不只是问“下一步要不要继续”
2. 它显式枚举“这一轮的总 proposal 长度选多少更优”

对于当前主线 `gamma = 2`，它实际上比较的是：

- 长度 `1`
- 长度 `2`

如果以后扩到更高 `gamma`，它就会比较更多候选总长度。

它需要的额外输入主要有三类：

- draft append 的成本
- target verify 在不同 proposal length 下的成本
- gap -> acceptance 的 calibration artifact

这也解释了为什么它比 heuristic 更“重工程”：

- heuristic 只需要在线看 gap
- round-controller 需要离线收集数据、构建 artifact、再在运行时加载 artifact 做估计

这条路线一旦做对，收益也更系统；一旦做错，bug 也更隐蔽。

---

## 5. acceptance calibration 是怎么设计的

### 5.1 为什么 calibration 是必要的

如果 controller 要决定“继续到长度 2 是否划算”，它必须知道：

- 第 1 个 proposal token 被 target 接受的概率大概是多少
- 如果继续，第 2 个 proposal token 被 target 接受的概率大概是多少

而这些概率不能继续只靠人工设：

- “gap 大就高一点”
- “gap 小就低一点”

因为一旦换了 draft 质量、换了 round state、换了 layer variant，关系就会明显变化。

所以我们做了 `gap -> acceptance` calibration artifact。

### 5.2 artifact 里存了什么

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

1. 先看最具体的 context + step + bin
2. 如果样本不够，再看更粗的 step prior
3. 再不够，再继续回退

这套设计是为了让 artifact 既能表达真实差异，又不会因为样本稀疏而极端抖动。

### 5.3 layer-conditioned calibration 为什么非常关键

这一阶段最早的一批真实 calibration 已经强烈提示了一件事：

- cropped drafts 的质量坍塌远比 runtime 降低更严重

也就是说：

- draft 变便宜，不代表 speculate 更值钱

如果 calibration 不按 layer variant 区分，controller 很容易把“便宜”误当成“划算”，结果就是：

- 更愿意 speculate
- 但 acceptance 掉得太厉害
- target verify 被重新抬回去
- 总 wall-clock 反而更差

这也是后来 joint search 里一个非常清楚的失败模式。

---

## 6. 这一条线最先踩到的两个工程 bug

round-controller 这条线真正进入真实模型以后，首先不是“调参”，而是连续暴露了两个工程 bug。

### 6.1 第一个 bug：calibration artifact 竟然是空的

问题表面现象是：

- CLI 跑完 calibration 了
- 也生成了 artifact
- 但真正用起来时，artifact 根本没有有效的 gap 数据

根因在于一个非常工程化的细节：

- 正常 speculative run 默认不会在 controller / heuristic 都关闭时去计算 `proposal_logit_gap`
- 但是 calibration 恰恰需要在这种场景下仍然收集 gap

这导致：

- calibration 运行虽然走完了
- 但并没有真的把 gap 数据灌进 artifact

解决方式是：

- 在 `SpeculativeDecoder.generate(...)` / `generate_from_text(...)` 里新增
  - `collect_greedy_proposal_logit_gaps`
- 把它一路传进 `_propose(...)`
- 修改 `_should_compute_greedy_proposal_logit_gap(...)`
  - 允许“即使 controller/heuristic 没开，也为了 calibration 强制收 gap”
- calibration CLI 对应改成：
  - `collect_traces=True`
  - `collect_greedy_proposal_logit_gaps=True`

这个修复很重要，因为它解决的不是“数值不准”，而是“数据其实根本没收上来”。

### 6.2 第二个 bug：controller 读不进 calibration payload

第二个问题更隐蔽：

- calibration CLI 输出的是一个带 wrapper 的 payload
- 但 controller loader 只接受“裸 calibration artifact”

于是出现了一个典型的工程接口不匹配：

- 生产者和消费者都“各自看起来合理”
- 但它们对 payload 形状的预期不同

解决方式很直接：

- `GapAcceptanceCalibrationModel.from_payload(...)`
  同时接受：
  - 纯 calibration payload
  - 顶层带 `{"calibration": ...}` 的 wrapper payload

这一修复的价值在于：

- 它把 CLI 产物直接变成了 controller 的可消费输入
- 不再需要人工二次处理 artifact

修完这两个 bug 之后，round-controller 才第一次真正进入“可以讨论策略对不对”的状态。

---

## 7. 真正的关键 bug：为什么 controller 一直退化成 proposal length = 1

这是这一阶段最重要的技术问题，也是最值得学习的一段。

### 7.1 问题现象

我们一开始跑真实模型 round-controller benchmark 时，看到的是一种很奇怪的现象：

- 把 `proposal_cost_model_future_token_value_ms`
  从 `50.89` 扫到 `60.0`、`70.0`
- benchmark 结果几乎完全不变

更具体地说：

- `target_model_calls`
- `draft_model_calls`
- `acceptance_rate`

全都没有动。

这非常不正常，因为如果 controller 真在做 cost-based decision，扫这么关键的 scalar，控制流不应该完全不变。

### 7.2 我们是怎么定位这个问题的

这次我们没有继续盲扫 benchmark，而是回到 round trace 级别，直接看：

- `selected_total_length`
- `best_score_ms`
- `stop_score_ms`
- `acceptance_context_key`
- `proposal_round_state`

结果一眼就看出来了：

- controller 在真实运行里根本没有选过长度 `2`
- 所有 speculative rounds 都退化成：
  - `proposal_length = 1`

也就是说，它不是“有时更保守”，而是“结构上已经塌成 gamma=1”。

### 7.3 真正根因是什么

根因不是 benchmark 噪声，而是 acceptance-model 的 future-step fallback 逻辑。

对当前主线 `gamma = 2` 来说：

- calibration 只能稳定收集到 `step = 1` 的 gap 数据
- 因为最后一个 proposal step 本来就不会再继续 proposal，所以不会去算“最终那一步”的 greedy proposal gap

于是 artifact 里出现了一个关键事实：

- `by_step` 基本只有 `"1"`
- 没有 `"2"`

而修复前的 `prior_accept_probability(...)` 逻辑是：

- 如果你问 `step = 2`
- 但这个 context 下没有显式 `step = 2` 样本
- 它会直接回退到全局 `default` prior
- 而不是先回退到当前 layer/state context 的 overall prior

这会造成一个非常大的偏差：

- 当前 context 也许其实挺乐观
- 但 controller 对 future step 的看法却变成了一个全局保守值

在真实 artifact 上，这个 default future-step prior 大概只有 `0.2141`。

这会直接把“从长度 1 继续到长度 2”的增量收益压成负数。

### 7.4 为什么这个 bug 会让 controller 完全不动

对于 `gamma = 2`，controller 本质上只在比较：

- 停在长度 `1`
- 继续到长度 `2`

增量条件可以近似理解为：

- 第 2 个 token 带来的期望收益
- 是否大于：
  - 多出来的 verify 成本差
  - 再加一轮 draft append 成本

当 future-step accept prior 只剩 `~0.2141` 时，这个增量在真实运行里会稳定为负。

于是 controller 就不是“有点保守”，而是：

- 永远不跨边界

这也解释了为什么把 `future_token_value_ms` 从 `50.89` 扫到 `70.0` 没有效果：

- 因为这几个值都还处在同一侧
- 都不足以把“继续到 2”从负收益翻成正收益

### 7.5 我们怎么修的

修复策略很明确：

- 当目标 step 缺失或样本太稀疏时
- 不要立刻回退到全局 `default`
- 应该优先回退到“当前最具体 context 的 overall prior”

我们同时修改了：

- `estimate_accept_probability(...)`
- `prior_accept_probability(...)`

并加了专门的回归测试，锁住“step 缺失时应使用 context prior”这件事。

### 7.6 修完以后发生了什么

这个修复一落地，controller 行为立刻发生结构性变化：

- 不再全是 proposal length `1`
- 而是开始真实地在 `1` 和 `2` 之间做选择

后修复 round trace 里可以看到：

- `proposal_length_histogram = {"1": 8, "2": 18}`

同时 benchmark 也第一次出现了：

- calibrated round-controller 不只是 correctness-safe
- 而且在那次单独 benchmark 里真的跑赢了 target-only

这一段非常值得学习，因为它展示了一个典型的工程现实：

- controller 的形式本身未必有问题
- 真正让它失效的，可能是一个很小但很关键的 fallback 细节

---

## 8. 为什么修完以后，我们还不能立刻宣布 controller 已经赢了 heuristic

修完 future-step prior fallback 后，单独 benchmark 的确看起来很好：

- round-controller 跑赢了 target-only

但这还不够。

原因很简单：

- heuristic 和 round-controller 不是在同一次 shared-process compare 里测的
- 单独 benchmark 之间仍然可能有：
  - 缓存状态差异
  - cycle order 差异
  - GPU 短时波动

所以如果我们现在就宣布：

- “controller 已经优于 heuristic”

那其实还是不够严谨。

这也是为什么下一步我们没有继续直接调参数，而是先补 benchmark 工具链。

---

## 9. 新增 shared-process compare runner：为什么这是必要的

### 9.1 我们要解决什么问题

此前我们已经有：

- `target_only vs speculative`
- `logit_gap_on vs logit_gap_off`
- `round_gating_on vs round_gating_off`

这些 compare runner。

但 proposal policy 进入这一阶段以后，真正需要的是一个新的 compare 形状：

- `target_only`
- `heuristic`
- `round_controller`

同时必须满足：

- 同一进程
- 同一模型实例
- 同样的 warmup 规则
- 同样的 cycle order 交错执行

否则我们永远会陷入一个很难彻底消除的疑问：

- controller 比 heuristic 快，到底是策略本身真的快，还是测量条件偶然更有利？

### 9.2 我们具体做了什么

这次新增的是一个“两份 config 驱动”的 compare runner：

- heuristic config
- round-controller config

它会先验证两份配置在共享 benchmark 语境上完全兼容：

- runtime
- 模型
- prompt
- sampling
- `gamma`
- `max_new_tokens`
- target verify mode
- round-shape 相关设置

只有策略字段不同，才允许进入 compare。

这样做的好处是：

- benchmark 结果可以真正解释成“策略差异”
- 而不是把配置环境差异混进去

### 9.3 为什么这一步是工程上很重要的“基础设施升级”

很多时候我们会下意识觉得：

- compare runner 只是配套工具，不是主工作

但这次恰恰相反。

没有这个 runner，我们很难严谨地说：

- controller 到底比 heuristic 好多少
- 它好在 wall-clock、tokens/s、target calls、还是 acceptance
- 这种好处是否稳定

也正因为它出现了，后面所有调参第一次有了一个真正可靠的“裁判”。

---

## 10. shared compare 之后，我们真正学到了什么

新的 compare runner 落地后，我们第一次做了 apples-to-apples 的 5-run 对照。

结果很有教育意义。

### 10.1 第一个重要结论：controller 已经不再是“坏掉”的

在 future-step prior bug 修复之后，controller 已经进入和 heuristic 同一性能带。

这意味着：

- controller 的设计方向没有错
- calibration 这条线也不是伪命题

它已经不是之前那个“结构上塌成 length-1-only”的版本了。

### 10.2 第二个重要结论：原始 controller 点仍然略输 heuristic

在 `future_token_value_ms = 50.89` 这个点上，shared-process compare 显示：

- heuristic 稍快一点
- controller 虽然少了 2 次 target calls
- 但多了 3 次 draft calls
- acceptance 也略低

这个结果非常重要，因为它说明：

- controller 并没有天然优于 heuristic
- 但它现在已经“足够接近，值得继续调”

这是一个很典型的项目状态转折：

- 从“这条线是不是不成立”
- 变成了“这条线成立，但当前参数点没对上”

---

## 11. future-token-value retune：为什么 `40.0` 变成了当前最好点

### 11.1 为什么先扫这个参数

在 round-controller 的打分里，`proposal_cost_model_future_token_value_ms` 非常像一个总阀门：

- 值越大，越鼓励继续 speculate
- 值越小，越保守

在 future-step prior bug 修完以后，它终于真正开始参与决策边界了。

所以它成了最自然、也最应该优先重扫的参数。

### 11.2 扫描结果说明了什么

这一轮扫描最有价值的地方，不是“找到了一个更快的点”，而是把 controller 的行为区间画出来了：

- `55.0`
  - 太激进
  - draft calls 膨胀到 `49`
  - wall-clock 又掉回 target-only 以下
- `50.89`
  - 是修复后第一版可工作的 controller
  - 但还略输 heuristic
- `45.0`
  - 比 `50.89` 稍收一点
  - 仍然略慢于 heuristic
- `40.0`
  - 开始把 draft call 预算收回到和 heuristic 相同
  - 同时 wall-clock 略优于 heuristic

这说明当前 controller 的最优区间并不在“更激进”，反而在“比原来更保守一点”。

### 11.3 为什么 `40.0` 的胜利是“真实但有限的”

确认跑之后，`40.0` 的结果是：

- 略快于 heuristic
- 也略快于 target-only

但它不是“全维度支配”：

- draft calls 和 heuristic 一样
- target calls 却更高
- acceptance 也更低

换句话说，它现在的优势是：

- 通过一种不同的 runtime 形状，换来了略优的 wall-clock

而不是：

- 在所有指标上都更好

这很关键，因为它决定了我们对当前 tuned controller 的表述必须克制：

- 它是“当前最好的一个 tuned point”
- 不是“controller 已经最终胜出”

---

## 12. 这一阶段哪些问题已经解决了

### 12.1 已解决：controller 之前为什么完全不动

这已经明确解决，而且根因很清楚：

- 不是 benchmark 噪声
- 不是 controller 公式本身坏掉
- 而是 future-step prior fallback 逻辑错误

### 12.2 已解决：calibration 数据为什么没有真正收上来

通过强制 gap collection 路径，这个问题已经修复。

### 12.3 已解决：CLI artifact 和 controller loader 的 payload 不兼容

wrapper payload / raw payload 双支持已经落地。

### 12.4 已解决：现在能否对 heuristic 和 controller 做真正公平的比较

新的 shared-process compare runner 已经解决了这个问题。

### 12.5 已解决：controller 是否至少进入“可调优区间”

答案是肯定的。

现在它已经不是一个结构性失败路线，而是一条：

- correctness-safe
- 真实可运行
- 可以通过调参进入 heuristic 同级甚至略优区间

的路线。

---

## 13. 哪些问题还没有解决

这一部分同样重要，因为如果这里写得不清楚，后面最容易重复投入。

### 13.1 还没解决：controller 为什么会在 wall-clock 上略赢 heuristic，但 target calls 更高

这是当前最值得继续深挖的问题之一。

表面上看会觉得矛盾：

- target calls 更高，按理说不应该更慢吗

但现实是：

- 它的总 runtime 形状变了
- draft / target 的分布不同
- 单次 batched verify 与 proposal 形状也不同

所以当前需要的不是继续凭直觉猜，而是：

- 联合看 verify cost schedule
- proposal length 分布
- acceptance 结构
- 每轮 emitted tokens 的形状

### 13.2 还没解决：acceptance calibration 仍然偏简单

当前 calibration 主要仍然围绕：

- gap
- layer variant
- previous round state
- step index

这已经比 heuristic 强很多，但仍然可能不够：

- 它还没有吃进更丰富的 round state
- 也还没有显式建模 token-level / context-level 的更细质量信号

所以 controller 现在能调，但它的“认知能力”仍然有限。

### 13.3 还没解决：verify cost schedule 还是很稀疏

当前 `gamma = 2` 下，这个问题还不算致命。

但如果未来要做更完整的 round-level decision，或者扩到更高 `gamma`，现在这套：

- `proposal_length = 1`
- `proposal_length = 2`

的 verify cost 表明显不够细。

### 13.4 还没解决：HF-native runtime ceiling 仍然存在

这一整条 proposal policy 优化线能成立，是因为：

- 它在不换 backend 的前提下，仍然能挖出一些系统层面的收益

但它并没有改变一个更大的现实：

- 当前 HF-native 路线的 runtime ceiling 仍然是存在的
- 尤其在 draft single-token decode 和 target batched verify 上

也就是说：

- 现在是在同一条受限赛道里跑得更好了
- 不是这条赛道的上限已经彻底突破了

---

## 14. 这一阶段最值得学习的工程经验

如果把这一整段过程提炼成几个最值得学习的工程经验，我会总结成下面几条。

### 14.1 不要把“控制器行为不变”第一时间解释成 benchmark 噪声

这次最关键的问题之一恰恰就是：

- 控制流完全不变

而它最后证明不是噪声，而是：

- 决策边界根本没被触碰到
- 更深层是 future-step prior fallback 出了错

### 14.2 策略优化如果没有公平 compare runner，很容易讨论失真

proposal policy 的世界里，单独 benchmark 很容易让人误判。

真正有说服力的是：

- 同一进程
- 同一组模型
- 同一 cycle order
- 同一 warmup 规则

下的 interleaved compare。

### 14.3 一条路线从“坏掉”到“可调优”，往往靠的是修对一个很具体的小 bug

future-step prior fallback 就是典型例子。

它不是 glamorous 的大创新，但它一修好，整条 controller 线就从：

- 看起来像无效思路

变成：

- 一个真实可调的系统

### 14.4 调参本身不是坏事，但调参必须发生在工具链已经足够可靠之后

如果 compare runner 还不可信、artifact 还不一致、payload 还不兼容，
那时做再多 sweep 价值都很低。

这次能把 `40.0` 找出来，是因为之前的基础设施已经足够稳定。

---

## 15. 如果你之后要继续学习这一段，建议怎么读

建议按下面顺序。

### 15.1 先读前序复盘，建立上下文

建议顺序：

1. `development_retrospective_20260321.md`
2. `development_retrospective_20260321_performance_followup.md`
3. `development_retrospective_20260322_runtime_deep_dive.md`
4. `development_retrospective_20260322_system_followup.md`
5. 再读这份文档

### 15.2 再读代码主线

建议重点看：

- `src/specdec/decoder.py`
- `src/specdec/acceptance.py`
- `src/specdec/benchmarking.py`
- `src/specdec/cli.py`

阅读顺序建议是：

1. 先看 `decoder.py` 里 proposal / verify / round trace 的主流程
2. 再看 `acceptance.py` 里 calibration artifact 的构造和 fallback 逻辑
3. 再看 `benchmarking.py` 里的 compare runner
4. 最后看 CLI，把配置和代码运行方式串起来

### 15.3 再看配置与 artifact

重点配置：

- `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_20260322.yaml`
- `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_tuned_fv40_20260322.yaml`

重点 artifact：

- `outputs/analysis/acceptance_calibration_20260322_204415_433705.json`
- `outputs/analysis/round_trace_analysis_20260322_205520_976105.json`
- `outputs/analysis/round_trace_analysis_20260322_210237_870481.json`
- `outputs/benchmarks/benchmark_proposal_policy_compare_20260322_211545_468501.json`
- `outputs/analysis/proposal_policy_sweep/proposal_policy_future_value_sweep_20260322_211904.json`
- `outputs/benchmarks/benchmark_proposal_policy_compare_20260322_212033_580629.json`

用这几组 artifact 去对照：

- 修复前
- 修复后
- compare runner 落地后
- retune 后

会非常容易理解这一段为什么是一个完整的工程闭环。

---

## 16. 当前最真实的结论

截至这份文档写成时，最真实、最克制的结论是：

1. heuristic 并没有“失效”，它仍然是一个很强的 baseline。
2. calibrated round-controller 也不是纸上谈兵，它已经在真实模型和真实 compare runner 里跑通了。
3. controller 曾经长期“不动”的核心原因已经找到并修复。
4. controller 现在已经能被调到和 heuristic 同级，甚至略优的 wall-clock 区间。
5. 但它目前还没有形成“全指标严格支配 heuristic”的结论。
6. 因此，下一步最值得做的不是再回去做纯 heuristic 微调，而是继续沿：
   - richer acceptance calibration
   - verify cost schedule
   - joint search
   这条线往前推进。

这就是这一阶段真正的价值：

- 我们没有神奇地把问题彻底解决
- 但我们已经把问题从“混乱且不确定”
- 推进到了“边界清楚、工具可靠、下一步方向明确”

对于一个偏 runtime / systems / inference engineering 的项目来说，这其实已经是非常高质量的进展。
