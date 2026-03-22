# Proposal-Policy Joint Search (2026-03-22)

## 1. Goal

这一轮的目标不是继续单独扫 `proposal_cost_model_future_token_value_ms`，而是把：

- `proposal_cost_model_future_token_value_ms`
- `proposal_cost_model_target_verify_ms_by_proposal_length`

一起放进同一个 shared-process compare runner 里做联合搜索。

这样做主要是为了解决前一轮单维 sweep 的一个边界：

- 当我们只扫一个 scalar 时，默认把 verify cost schedule 当成固定常量
- 但 round-level controller 的 continue / stop 决策，本质上同时依赖：
  - draft append 成本
  - future token value
  - target verify 成本曲线

因此，只扫 `future_token_value_ms` 容易把 controller 的“最优点”误判成某个单独参数的最优，而实际上它可能依赖 verify schedule 的假设。

---

## 2. Implementation

### 2.1 New benchmark capability

本轮新增了一个正式的联合搜索 runner：

- `src/specdec/benchmarking.py`
  - `benchmark_transformers_proposal_policy_joint_search_configs(...)`

它的做法不是重复调用旧的 pairwise compare runner，而是：

1. 一次加载 shared draft / target model
2. 在同一个 interleaved benchmark schedule 里放入：
   - `target_only`
   - `heuristic`
   - 多个 round-controller variant
3. 对所有变体统一输出：
   - wall-clock
   - tokens/s
   - target calls
   - draft calls
   - acceptance
   - correctness
   - relative effect vs heuristic

这样做的工程收益是：

- 避免每个参数点反复加载模型
- 避免每个参数点重复重跑 target-only / heuristic baseline
- 尽可能压低不同 compare artifact 之间的噪声

### 2.2 New CLI entry

新增命令：

- `benchmark-proposal-policy-joint-search-config`

输入形式保持和已有 compare runner 一致：

- `--heuristic-config`
- `--round-controller-config`

搜索轴通过 CLI override 传入：

- `--future-token-value-ms`
- `--verify-cost-schedule`

其中 `--verify-cost-schedule` 使用逗号分隔的 float 序列，例如：

- `18.4525,23.9950`

### 2.3 Validation and payload structure

本轮同时补了：

- benchmark payload regression test
- 浮点搜索轴归一化与去重测试
- verify-cost schedule 归一化与去重测试

联合搜索 payload 里现在会带出：

- heuristic baseline
- round-controller base decode config
- 每个 joint-search variant 的 decode config
- 每个 variant 对 heuristic 的 effect
- 按 wall time 排序后的 ranking
- `best_variant_by_wall_time_sec`

---

## 3. Pilot Search Space

为了先验证这个 runner 在真实模型上是否有信息量，我用当前 maintained path 做了一轮小规模 pilot search：

- heuristic config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- round-controller base config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_tuned_fv40_20260322.yaml`

搜索空间：

- `future_token_value_ms`
  - `35.0`
  - `40.0`
  - `45.0`
- verify cost schedule
  - schedule 1: `[16.6073, 21.5955]`
  - schedule 2: `[18.4525, 23.9950]`
  - schedule 3: `[20.2978, 26.3945]`

这三条 schedule 不是拍脑袋造出来的，而是围绕当前 tuned base schedule 做了一个简易 bracket：

- roughly `0.9x`
- `1.0x`
- `1.1x`

运行设置：

- `warmup_runs = 1`
- `repeat_runs = 3`

Artifact:

- `outputs/analysis/proposal_policy_joint_search/benchmark_proposal_policy_joint_search_20260322_222130_298500.json`

---

## 4. Real-Model Read-Back

### 4.1 Baselines

- target-only:
  - wall: `2.1355 s`
  - tokens/s: `29.98`
  - target calls: `64`
- heuristic:
  - wall: `2.3106 s`
  - tokens/s: `27.71`
  - target calls: `29`
  - draft calls: `41`
  - acceptance: `90.24%`

### 4.2 Best controller point in this pilot grid

当前 pilot grid 里 wall-clock 最好的 controller 点是：

- variant:
  - `fv_45__schedule_1`
- parameters:
  - `future_token_value_ms = 45.0`
  - `verify_cost_schedule = [16.6073, 21.5955]`
- metrics:
  - wall: `2.3347 s`
  - tokens/s: `27.41`
  - target calls: `27`
  - draft calls: `44`
  - acceptance: `88.64%`

相对于 heuristic：

- wall-clock 仍然更慢：
  - `+0.0242 s`
- target calls 更少：
  - `27 vs 29`
- 但 draft calls 更高：
  - `44 vs 41`

### 4.3 Top-3 pattern

排名前三的 controller 点全部落在：

- `future_token_value_ms = 45.0`

只是 verify schedule 不同：

1. `fv_45__schedule_1`
2. `fv_45__schedule_2`
3. `fv_45__schedule_3`

这说明两件事：

1. 在这一轮搜索范围里，controller 更受 `future_token_value_ms` 驱动，而不是更受 verify schedule 的细调驱动
2. verify schedule 不是完全没影响，因为：
   - `schedule_1 / schedule_2` 的结果非常接近
   - `schedule_3` 开始明显更慢，并且 target calls 也回升到了 `30`

---

## 5. Main Conclusions

### 5.1 What this run solved

这一轮首先解决的不是“性能一定更好”，而是工程能力问题：

- 我们现在已经有一个正式的二维 proposal-policy joint search runner
- 它可以在同一个 shared-process benchmark 里比较：
  - heuristic
  - 多个 round-controller variant
- 后续我们终于可以不再手工一个点一个点 compare

### 5.2 What this run clarified

这轮真实 pilot search 给出的最重要数据结论是：

- 在当前这组 SmolLM2 maintained stack 上
- 仅仅同时调 `future_token_value_ms + verify cost schedule`
- 还不足以让 round-controller 稳定打过 heuristic baseline

更具体地说：

- `future_token_value_ms = 40.0` 在前一轮单维 sweep 里看起来是一个不错的 tuned 点
- 但联合搜索以后，这一轮最好点反而整体偏向 `45.0`
- 这说明单维 tuned point 确实会受到另一个假设轴的影响

不过同时也要看到：

- 就算把搜索扩到二维
- 当前 controller 最好的几个点仍然都慢于 heuristic

这意味着当前瓶颈已经不只是“参数没扫到”，而更可能是：

- acceptance model 仍不够强
- controller 对 future return 的估计仍偏粗
- 当前 runtime path 上，少量 target calls 的节省仍然不够抵消多出来的 draft work

### 5.3 What this suggests next

这轮 joint search 更像是在回答：

- “二维 sweep 值不值得做？”

当前答案是：

- 值得做
- 因为它已经开始告诉我们：
  - 单维 sweep 的结论并不稳定
  - verify schedule 的影响是存在的，但在当前小范围里不是主导项
  - controller 的最佳区间正在往更激进一点的 `future_token_value_ms` 偏移

但它同时也告诉我们：

- 继续只做 cost scalar 的 brute-force 联调，收益可能已经接近平台期

---

## 6. Recommended Next Steps

基于这一轮结果，后续更值得做的方向是：

1. 扩大 verify schedule 的搜索形状，而不是只做整体缩放
   - 例如单独改变：
     - length-1 verify cost
     - length-2 verify cost
   - 看 controller 对“前段更贵 / 后段更贵”的敏感性

2. 把 acceptance quality 显式吸进 controller 决策
   - 当前虽然已经有 calibration
   - 但从 joint search 的结果看，controller 仍然没有把“多付出的 draft calls 是否真的值回票价”学得足够准

3. 把 joint search 和 draft shaping 一起做
   - 也就是把：
     - `future_token_value_ms`
     - verify cost schedule
     - `max_decoder_layers`
   - 放到同一个实验框架里

4. 如果继续沿 HF-native 路线推进，下一阶段不要只看 target calls
   - 需要始终盯住：
     - wall-clock
     - draft calls
     - acceptance
     - tokens/s

因为这一轮再次说明了：

- `target_model_calls` 更少
- 并不自动等价于
- `wall-clock` 更快
