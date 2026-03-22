# Proposal-Policy Quality-Signal Follow-Up (2026-03-22)

## 1. Goal

这一轮的目标有两条：

1. 把更直接的 acceptance / quality 信号并进 round-level controller
2. 把 proposal-policy benchmark 的时间统计做得更稳

这两条其实是连在一起的：

- 如果 controller 的优化点只差几毫秒，那么 benchmark 统计不稳时，我们很容易把噪声误判成改进
- 如果 benchmark 统计更稳，我们才能比较诚实地判断：
  - 新的 quality signal 到底有没有帮 controller 减少过度 speculate

---

## 2. Implementation

### 2.1 New quality signal

本轮没有引入新的重型 logits 信号，也没有额外去算 greedy probability。

相反，我采用了一个更轻量、也更贴合当前 maintained path 的做法：

- 在 round-level controller 里，对“本轮已观察 token 的 estimated acceptance”与“同 context / 同 step 的 prior acceptance”做比较
- 把它们的残差，作为当前轮次的 `observed quality residual`
- 再用这个 residual 去修正 future-step prior

直觉上，这个信号表达的是：

- 如果当前这一轮前几个 draft token 的质量，明显比 calibration prior 更差
  - 那么后面 future step 的 prior 也不该继续盲目乐观
- 如果当前轮次的质量明显比 prior 更好
  - future prior 也可以适度上调

本轮新增配置项：

- `proposal_cost_model_observed_quality_weight`

语义是：

- `0.0`
  - 不启用这个信号
- `> 0`
  - 用加权残差去修正 future-step prior

当前实现里，残差是：

- `observed_accept_probability - prior_accept_probability`

并使用 step index 做简单加权，使更靠后的观测略微更重要。

### 2.2 Trace surface

为了后续研究，这轮也把这个信号写进了 trace：

- `ProposalStep.cost_model_quality_adjustment`
- `RoundTrace.draft_token_cost_model_quality_adjustments`

这样以后回看 round trace 时，可以直接看到：

- controller 在每个 proposal step 上到底施加了多大的 quality-based future-prior adjustment

### 2.3 Benchmark statistics improvements

这一轮顺手把 benchmark payload 的统计层补厚了。

新增 helper：

- `src/specdec/benchmarking.py`
  - `_build_benchmark_stats_payload(...)`
  - `_build_paired_cycle_wall_time_delta_payload(...)`

现在 proposal-policy compare / joint-search 相关 payload 里，除了原来的 mean / std 以外，还会带出：

- `run_count`
- `wall_time_mean_sec`
- `wall_time_median_sec`
- `wall_time_mad_sec`
- `wall_time_min_sec`
- `wall_time_max_sec`
- `tokens_per_sec_mean`
- `tokens_per_sec_median`
- `tokens_per_sec_mad`
- `aggregate_tokens_per_sec`

同时，对于 heuristic vs controller 的 compare，现在还会额外输出：

- `paired_cycle_wall_time_delta_sec_round_controller_minus_heuristic`
- 以及它的：
  - mean
  - median
  - MAD
  - std

这个改动非常重要，因为当前 maintained path 上很多比较已经进入“差距不大”的阶段了，仅看单个 summary mean 很容易过度解读。

### 2.4 Default repeat runs

proposal-policy compare 和 joint-search 的默认 `repeat_runs` 也从 `3` 提到了 `5`：

- benchmarking function default
- CLI default

这不是统计学上的根本解决方案，但它至少让默认使用方式更接近“能看”的 benchmark，而不是太容易被单次抖动带偏。

---

## 3. Validation

通过了：

- `ruff check src/specdec tests`
- `pytest tests/test_acceptance.py tests/test_config_loader.py tests/test_decoder_greedy.py tests/test_benchmarking.py`

本轮新增测试重点覆盖了：

- config loader 能读取 `proposal_cost_model_observed_quality_weight`
- `DecodeConfig` 会拒绝非法的负权重
- toy greedy path 下，quality residual 确实可以把 round-level plan 从“继续 speculate”拉回“停在当前长度”
- benchmark payload 带出新的统计字段与 paired-cycle delta 字段

---

## 4. Real-Model Results

### 4.1 First high-repeat compare on the tuned `fv40` controller line

我先在当前 tuned controller 点上做了一轮更高重复次数的 compare：

- heuristic config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- controller base config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_tuned_fv40_20260322.yaml`
- settings:
  - `repeat_runs = 7`
  - `warmup_runs = 1`

Artifact summary:

- `outputs/analysis/quality_signal_compare/quality_signal_weight_sweep_20260322_225339.json`

逐点结果：

- `quality_weight = 0.0`
  - controller wall: `~2.4052 s`
  - heuristic wall: `~2.3235 s`
  - paired delta mean: `+0.0818 s`
- `quality_weight = 1.0`
  - controller wall: `~2.4039 s`
  - paired delta mean: `+0.0846 s`
- `quality_weight = 2.0`
  - controller wall: `~2.4402 s`
  - paired delta mean: `+0.1355 s`

读法很清楚：

- 在 `fv40` 这个已经偏保守的 controller 点上
- quality residual 并没有带来收益
- `1.0` 基本没有改善
- `2.0` 明显更差

### 4.2 Second high-repeat compare on a more aggressive `fv45` line

因为 `fv40` 本身已经比较保守，我又补了一轮更激进的：

- `proposal_cost_model_future_token_value_ms = 45.0`
- `quality_weight in {0.0, 1.0, 2.0}`
- `repeat_runs = 7`

Artifact summary:

- `outputs/analysis/quality_signal_compare/quality_signal_weight_sweep_fv45_20260322_225813.json`

结果：

- `quality_weight = 0.0`
  - controller wall: `~2.3240 s`
  - heuristic wall: `~2.2947 s`
  - paired delta mean: `+0.0293 s`
- `quality_weight = 1.0`
  - controller wall: `~2.3605 s`
  - paired delta mean: `+0.0444 s`
- `quality_weight = 2.0`
  - controller wall: `~2.3442 s`
  - paired delta mean: `+0.0388 s`

这轮同样没有翻盘，反而说明：

- 在更激进的 `fv45` 区域里
- 这个 quality residual 信号也没有把 controller 拉回比 heuristic 更好的 regime
- 它甚至让 draft work 稍微变重了一些：
  - `draft_calls` 从 `44` 变到 `45`

---

## 5. Interpretation

### 5.1 What improved

这一轮首先真正解决的是“研究基础设施”问题：

- controller 现在已经可以消费 round-local quality residual
- benchmark payload 现在终于带有：
  - median
  - MAD
  - paired-cycle delta
- proposal-policy compare 和 joint-search 默认重复次数更高

从工程角度讲，这比单次实验结果本身还重要，因为后续 controller 的小改动终于能在更稳的统计框架里比较了。

### 5.2 What did not improve

但从真实模型结果看，这个 specific quality signal 并没有带来 wall-clock 改善。

最可能的解释有两个：

1. 这个 signal 的方向是对的，但当前 controller 点上它已经不在主要矛盾上
   - `fv40` 本来就比较保守
   - 再往下压 future prior，只会更容易把 speculative 长度压得太短

2. 这个 signal 的形式还不够强
   - 当前只是把“observed vs prior residual”当成一个统一偏移量，加到 future prior 上
   - 但真实 acceptance collapse 可能不是一个简单平移
   - 它更可能与：
     - future step distance
     - current round shape
     - previous round streak
     - draft variant
     - prompt-local difficulty
     联动

### 5.3 Why the negative result still matters

这轮虽然没有找到更快的 controller，但它把两件事说得更清楚了：

1. 不能再只依靠“看 target calls 更少了没有”来判断 controller 是否更好
   - 因为 paired-cycle high-repeat compare 已经显示：
     - target calls 更少
     - 依然完全可能更慢

2. 下一轮 acceptance / quality 建模不能只做一个简单 residual bias
   - 如果要继续沿这条路推进，更值得做的是：
     - richer context
     - streak-aware state
     - 或更显式的 expected-cost controller

---

## 6. Current Recommendation

基于这一轮结果，我不建议现在就把 `proposal_cost_model_observed_quality_weight` 推成新的默认主线配置。

更合理的状态是：

- 保留这个能力
- 保留更稳的 benchmark 统计
- 但不要把它误认为已经证明有效的主线改进

当前最务实的下一步是：

1. 继续用更高 repeat 的 compare / joint-search 框架
2. 如果要继续加 quality signal，优先尝试：
   - richer round-state context
   - streak-aware context
   - future-step-distance-aware correction
3. 在策略实验里，把 paired-cycle delta 当作主读数之一，而不是只看 summary mean
