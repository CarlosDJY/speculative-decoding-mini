# Data-Driven Cost Model Notes

## Why We Need This

到现在为止，我们已经做了很多性能方向的“定性判断”，例如：

- draft single-token append 很贵
- target cached-batched verify 也不便宜
- 减少 target verify 次数不一定会赢，因为 draft 会把收益吃回去

这些判断都对，但如果下一步还要继续做更细的 gating / gamma / runtime shaping，
仅靠直觉会越来越不够。

所以需要一个非常简单、工程上可落地的成本模型，用数据回答：

- 再少一次 target verify，值多少钱？
- 为了少这一次 verify，我们往往要多做多少 draft 工作？
- 在什么条件下“继续 speculate”是划算的？
- 在什么条件下应当直接保守一点，缩成 single-step round？

## 我们并不需要一个复杂模型

这里的关键词是：

- `simple`
- `data-driven`
- `decision-supporting`

它不是要做学术级精确预测，也不是要替代 benchmark。

它只需要足够回答下面这个工程问题：

> 当前 round 再多 speculate 一步，预期收益是否大于预期成本？

## 已经有的数据基础

我们现在手上其实已经有不少可复用信号了：

### 1. 宏观 benchmark 数据

例如：

- `target-only` wall-clock
- `speculative` wall-clock
- `draft_model_calls`
- `target_model_calls`
- `acceptance_rate`

### 2. 细粒度 profiling / breakdown 数据

我们已经能看见很多内部耗时标签，例如：

- `draft.proposal_append_token`
- `draft.all_accepted_catchup_append_tokens`
- `draft.rejection_recovery_append_token`
- `decoder.target_cached_batched_verify_call`
- `hf.forward_causal_lm.model_call`

### 3. round trace 数据

当前 trace 里已经能看到：

- 每轮 draft proposal token 序列
- accept / reject 位置
- correction token
- extra token
- 新增的 round mode / gating reason

这些已经足够支撑一个第一版轻量成本模型。

## 第一版模型应该长什么样

我建议第一版非常保守，做成一个线性近似模型。

### 目标变量

我们真正关心的是：

- 下一轮选择某种策略时的 `expected wall-clock delta`

比如比较两种动作：

1. 正常 speculative round
2. conservative single-step round

### 最小特征

先只用最少几类特征：

1. `proposal_length`
2. `accepted_count`
3. `rejection_happened`
4. `target_verify_calls`
5. `draft_append_token_calls`
6. `draft_append_tokens_calls`
7. `round_start_logit_gap`
8. `previous_round_was_correction`

## 一个很实用的建模方式

### 方案 A: 手工参数化成本模型

先不训练模型，只是从 profiling 中读出几个“单次成本”：

- `C_target_verify`
- `C_draft_single_append`
- `C_draft_batched_catchup`
- `C_draft_rejection_replay`

然后把一个 round 的预估成本写成：

```text
cost(round)
= target_verify_calls * C_target_verify
+ draft_single_appends * C_draft_single_append
+ draft_batched_catchup_calls * C_draft_batched_catchup
+ draft_rejection_replay_cost
```

这其实已经足够支持很多策略比较了。

例如：

- 一个 full speculative round
- 一个 single-step round
- 一个 `gamma=2` round
- 一个 `gamma=3` round

我们可以直接比较它们的估计成本。

### 方案 B: 用离线数据拟合一个小回归

如果后面数据积累更多，可以再往前走一步：

- 收集每轮真实 wall-clock
- 记录每轮结构化特征
- 用最简单的线性回归或树模型拟合

但这一步不应该抢在方案 A 前面。

原因很简单：

- 现在数据量还不大
- 运行噪声仍然存在
- 解释性比预测精度更重要

## 这个成本模型能用来做什么

### 1. 做 round-level gating

最直接的用途就是：

- 在 round 开始前，根据当前信号判断：
  - 继续 full speculative
  - 还是切成 conservative single-step

### 2. 做 adaptive gamma

目前 adaptive gamma 更像手工启发式。

如果有了成本模型，就可以把问题改写成：

- 在 `gamma in {1, 2, 3, ...}` 里，哪一个当前期望收益最好？

### 3. 做 draft runtime shaping 决策

比如未来我们可能会同时有：

- 原始 draft
- 裁剪层数的 draft
- 量化版 draft

成本模型可以帮助判断：

- 某个 runtime shaping 之后，proposal 质量掉了多少？
- 它换来的 per-call 成本下降够不够值？

## 第一批应该记录的数据字段

如果下一步真要开始积累数据，我建议每轮记录下面这些列：

- `round_index`
- `round_mode`
- `gating_reason`
- `proposal_length`
- `accepted_count`
- `rejection_index`
- `used_extra_token`
- `round_start_logit_gap`
- `draft_model_calls_delta`
- `target_model_calls_delta`
- `draft_decoder_layer_time_ms`
- `target_decoder_layer_time_ms`
- `round_wall_time_ms`

这批字段已经足够做：

- 规则分析
- 可视化
- 简单回归

## 当前最推荐的落地顺序

### Step 1

不要急着“学”模型。

先把几种 round 模式的单次成本统计稳定下来：

- normal speculative round
- single-step round
- rejected round
- all-accepted round

### Step 2

把这些统计量沉淀成一个小分析脚本，输出：

- 每类 round 的平均 wall-clock
- 每类 round 的平均 draft decoder-layer time
- 每类 round 的平均 target decoder-layer time

### Step 3

等这些数据稳定后，再试一个简单规则：

- 如果预估 full speculative round 的边际收益不为正，
  就切 single-step

## 为什么它比“纯启发式”更好

纯启发式的问题是：

- 很容易在一个 config 上有效，在另一个 config 上失效；
- 你知道它“看起来有效”，但不知道为什么；
- 换模型、换 runtime、换量化后，需要全部重调。

而哪怕是一个很粗的成本模型，也会把问题变成：

- 单次 target verify 现在值多少？
- 单次 draft append 现在值多少？
- 策略变化影响了哪些成本项？

这样迁移到别的模型 / runtime 时，调参会更有结构。

## 当前结论

“数据驱动地学一个简单成本模型”这件事非常值得做，但正确姿势不是一上来训练一个 fancy 模型。

对我们现在这条主线来说，更合理的版本是：

1. 先把 round-level 结构化数据记录齐
2. 先做可解释的手工成本模型
3. 只有当数据量和噪声水平都合适了，再尝试轻量学习

## 下次要继续时，最适合先做的两件事

1. 给 benchmark / profiling 输出增加 per-round 结构化记录。
2. 写一个离线分析脚本，先估出：
   - `1 次 target verify` 的经验成本
   - `1 次 draft proposal append` 的经验成本
   - `1 次 rejection replay` 的经验成本
