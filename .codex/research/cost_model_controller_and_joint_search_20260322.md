# Cost-Model Proposal Controller And Joint Search (2026-03-22)

## 1. Goal

这一轮的目标不是继续手工扫 `proposal_logit_gap_threshold`，而是先把一个足够轻量、足够工程化的成本模型控制器接进 maintained HF-native 主线，然后回答两个问题：

1. 成本模型驱动的 proposal continuation，能不能比当前 heuristic 更接近 wall-clock 最优？
2. 当 draft runtime 变化时，controller / gamma / layer shaping 的最优点会不会一起变化？

当前 maintained path 仍然是：

- draft: `HuggingFaceTB/SmolLM2-135M`
- target: `HuggingFaceTB/SmolLM2-1.7B`
- draft runtime: `static cache + cudagraphs`
- target runtime: `dynamic cache + cached_batched`
- greedy path: deterministic verify/correct

---

## 2. Implementation

### 2.1 New decode config surface

本轮新增了 proposal cost-model controller 相关字段：

- `proposal_cost_model_controller`
- `proposal_cost_model_draft_append_ms`
- `proposal_cost_model_future_token_value_ms`
- `proposal_cost_model_gap_logit_midpoint`
- `proposal_cost_model_gap_logit_scale`
- `proposal_cost_model_margin_ms`

工程约束：

- 仅支持 `sampling.strategy = greedy`
- 与 `proposal_logit_gap_threshold` 互斥
- 成本输入必须显式提供，不能在 runtime 中静默猜测

### 2.2 Decision point

控制器只接在 `SpeculativeDecoder._propose(...)` 内部。

它不改变：

- target verify semantics
- correction semantics
- target session state machine

它只改变：

- “当前 proposal token 之后，要不要再 append 一步去拿下一个 speculative token”

这意味着：

- `gamma` 现在仍然是上限
- 但在 controller 开启后，实际 round length 会在 `gamma` 以内动态收缩

### 2.3 Acceptance estimate

为了避免再引入更重的信号，本轮直接复用了现有的：

- `top1 - top2 logit gap`

然后用一个简单 logistic 映射把它变成 estimated accept probability：

- `sigmoid((gap - midpoint) / scale)`

### 2.4 Continue rule

当前实现使用的是一个非常直接的 expected-value 近似：

- `expected_continue_value_ms = cumulative_survival_probability * estimated_accept_probability * future_token_value_ms - draft_append_ms`

如果：

- `expected_continue_value_ms >= margin_ms`

则继续 speculate 一步；否则当前 round 提前结束。

这里的设计意图是：

- `draft_append_ms`
  表示为了拿到下一步 proposal token 必须立即支付的 draft 单步成本
- `future_token_value_ms`
  表示“如果这一步 speculate 成功并真正贡献了一个额外 token”，未来大致能省掉多少时间

在这一轮实验中，`future_token_value_ms` 的起始近似取值为：

- `draft_append_ms + target_verify_ms`

即把“一次未来 draft 单步 + 一次未来 target verify”的合并价值，当成额外 speculative token 的粗略收益。

### 2.5 New trace fields

为了方便后面继续做数据驱动分析，本轮也把 proposal-level cost-model信号写进了 trace：

- `draft_token_logit_gaps`
- `draft_token_estimated_accept_probabilities`
- `draft_token_expected_continue_values_ms`
- `draft_token_cost_model_continue_decisions`

---

## 3. Validation

### 3.1 Static / unit checks

通过了：

- `ruff check src/specdec tests`
- `pytest tests/test_config_loader.py tests/test_decoder_greedy.py tests/test_benchmarking.py`

本轮单测重点覆盖了：

- config 字段读取
- config 冲突校验
- toy greedy path 下：
  - expected value 高时继续 speculate
  - expected value 低时提前停止
- benchmark payload 元数据带出新字段

---

## 4. Real-Model Compare

### 4.1 First shared-process controller compare

Artifact:

- `outputs/analysis/controller_compare/controller_compare_20260322_194951_499359.json`

对比对象：

- heuristic baseline:
  - `gamma = 2`
  - `proposal_logit_gap_threshold = 1.0`
- 多组 cost-model 参数

最有信息量的几个点：

- heuristic:
  - wall: `1.729 s`
  - target calls: `29`
  - draft calls: `41`
  - speedup vs target-only: `0.9968x`
- cost model, `midpoint=1.0`, `scale=1.0`:
  - wall: `1.690 s`
  - target calls: `30`
  - draft calls: `41`
  - speedup: `1.0198x`
- cost model, `midpoint=0.5`, `scale=1.0`:
  - wall: `1.668 s`
  - target calls: `27`
  - draft calls: `42`
  - speedup: `1.0331x`

这说明：

- 成本模型 controller 的方向是有效的
- 它不只是“换一种写法的 heuristic”
- 在某些参数点上，它确实能把 draft / target 的 tradeoff 推到更好的区域

### 4.2 Higher-repeat base-path confirmation

Artifact:

- `outputs/analysis/controller_compare/controller_compare_high_repeat_20260322_195621_119424.json`

更高 repeat 下，把对比收敛成三路：

- `target_only`
- `heuristic_gap_1_0`
- `cost_model_best_probe`

读数：

- target-only:
  - wall: `1.583 s`
- heuristic:
  - wall: `1.651 s`
  - target calls: `29`
  - draft calls: `41`
  - speedup: `0.9591x`
- cost model:
  - wall: `1.608 s`
  - target calls: `27`
  - draft calls: `42`
  - speedup: `0.9845x`

更稳的结论是：

- 当前这组成本模型参数还没有稳定超过 target-only
- 但它已经明显优于当前 heuristic 基线
- 也就是说，我们已经把“policy 方向”从 purely hand-tuned heuristic，推进到了“有数据基础、可继续拟合”的阶段

---

## 5. Joint Search

### 5.1 Search shape

这一轮没有新造通用 search framework，而是直接复用了当前 benchmark 基元，做了一个研究性 joint search：

- layer variant:
  - `base`
  - `layers_12`
  - `layers_8`
- policy:
  - `gamma_1_reference`
  - `gamma_2_heuristic`
  - `gamma_2_cost_model`
  - `gamma_3_heuristic`
  - `gamma_3_cost_model`

Artifact:

- `outputs/analysis/layer_gamma_controller_search/layer_gamma_controller_search_20260322_195438_580984.json`

### 5.2 Base draft result

`base` 上最关键的读数：

- `gamma_1_reference`
  - wall: `1.639 s`
  - target calls: `36`
  - draft calls: `35`
- `gamma_2_heuristic`
  - wall: `1.624 s`
  - target calls: `29`
  - draft calls: `41`
- `gamma_2_cost_model`
  - wall: `1.620 s`
  - target calls: `27`
  - draft calls: `42`
- `gamma_3_heuristic`
  - wall: `1.732 s`
- `gamma_3_cost_model`
  - wall: `1.639 s`

解释：

- `base` 路径上，cost model 对 `gamma = 2/3` 都有改善
- 尤其 `gamma = 3`，cost model 明显比 heuristic 更会收住过度 speculate
- 这正是“让 gamma 从 fixed knob 变成 upper bound”的价值

### 5.3 Cropped draft result

但一旦切到 `layers_12` / `layers_8`，情况完全变了：

- `layers_12`
  - `gamma_2_heuristic`: `2.071 s`
  - `gamma_2_cost_model`: `2.319 s`
  - `gamma_3_heuristic`: `2.409 s`
  - `gamma_3_cost_model`: `2.814 s`
- `layers_8`
  - `gamma_2_heuristic`: `1.911 s`
  - `gamma_2_cost_model`: `2.110 s`
  - `gamma_3_heuristic`: `2.089 s`
  - `gamma_3_cost_model`: `2.511 s`

而且 target calls 几乎没有降下来：

- `layers_12`: 基本维持在 `58`
- `layers_8`: 基本维持在 `63`

这说明一个非常重要的问题：

- “draft 更便宜”不等于“应该更激进 speculate”
- 如果 draft quality 已经差到 acceptance 很低，那么 controller 若只看 runtime cost，而没有把质量恶化显式建进模型，就会系统性过度 speculate

这也是为什么本轮 cost model 在 cropped drafts 上反而更差：

- 它确实看到了更低的 `draft_append_ms`
- 但它没有充分感知 acceptance collapse 的幅度

---

## 6. Main Conclusions

### 6.1 Solved

已经解决的问题：

- 成本模型控制器已经以低侵入方式接入 maintained decoder 主线
- 它已经不是“理论想法”，而是可 benchmark、可 trace、可配置的真实实现
- 在 `base` draft 上，它已经能稳定优于当前 `proposal_logit_gap_threshold = 1.0` heuristic

### 6.2 Not solved

还没有解决的问题：

- 这组简单成本模型参数还没有稳定赢过 target-only
- controller 目前仍然缺少对“draft quality 下降速度”的更直接建模
- 因而在 `layers_12 / layers_8` 上会出现过度 speculate

### 6.3 Why this is still useful

虽然它还没成为最终最优策略，但它已经给出了两个很明确的方向：

1. 继续做数据驱动 controller 是对的
   - 因为它已经优于 heuristic
2. 下一个模型不能只看 runtime
   - 必须把 acceptance / quality proxy 更直接并进去

---

## 7. Next Steps

基于这轮结果，后面最值得做的不是继续手扫单个 threshold，而是：

1. 学一个更好的 acceptance proxy
   - 不只用当前 token 的 logit gap
   - 还要显式吸收：
     - layer variant
     - round history
     - 可能的 prompt-local statistics

2. 把 controller 从“单步 continue 决策”扩展成“round-level expected cost”
   - 让它直接比较：
     - 现在继续 speculate
     - 现在停下进入 verify

3. 对 cropped drafts 做分层校准
   - `draft_append_ms` 已经变了
   - `gap -> acceptance` 的映射也需要单独重标定

4. 如果继续做联合搜索
   - 优先搜索：
     - `gamma`
     - controller midpoint / scale
     - possibly layer-specific calibration
   - 不建议直接继续暴力往更低 layer 裁剪

