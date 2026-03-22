# Learned Round Controller 2026-03-23

## Goal

在现有 HF-native SmolLM2 speculative 路线上，引入一个更数据驱动的
round-level controller，替代纯手工 heuristic / scalar expected-cost 规则。

这次实现的第一版目标是：

- 离线训练
- 运行时轻量推理
- 每一步只做一个二分类决策：
  - 在已观察到 `k` 个 draft proposal gap 之后
  - 是停在 `k`
  - 还是继续到 `k + 1`
- 同时支持：
  - `linear`
  - `mlp`

## Implementation Summary

### 1. Runtime integration

在 `src/specdec/decoder.py` 中新增了 `learned_binary` round-selection mode。

当前行为是：

- `SpeculativeDecoder` 初始化时加载 learned-controller artifact
- 仍然复用 round-level acceptance calibration
- 每当 draft 已观察到一个新的 logit gap，就构造当前 round prefix feature
- artifact 输出 continue probability
- runtime 根据 artifact threshold 决定：
  - `selected_total_length = observed_count`
  - 或 `selected_total_length = observed_count + 1`

### 2. Training / artifact pipeline

新增了 `src/specdec/learned_controller.py` 中的完整训练链路：

- `build_learned_round_controller_examples(...)`
- `fit_learned_round_controller(...)`
- `LearnedRoundControllerArtifact.save/load(...)`

并在 `src/specdec/benchmarking.py` / `src/specdec/cli.py` 中补上了训练入口：

- benchmarking wrapper:
  - `fit_transformers_learned_round_controller_config(...)`
- CLI command:
  - `fit-learned-round-controller-config`

### 3. Trace visibility

为了后续分析 learned controller 的 runtime 行为，又新增了 trace 字段：

- `ProposalStep.cost_model_continue_probability`
- `RoundTrace.draft_token_cost_model_continue_probabilities`

这样后面可以直接分析：

- controller 在每个 observed step 上的置信度
- 置信度与实际 accepted count / wall-clock 的关系

## Important Engineering Fixes

### 1. Round-state feature alignment

最初 learned feature 里有一个 `after_correction` 状态位，但这和当前 repo
真实使用的 round-state label 体系不一致。

本次已经对齐到真实状态集合：

- `start`
- `after_full_accept`
- `after_zero_accept`
- `after_low_accept`
- `after_partial_accept`
- `after_single_step`

### 2. Infinite gap sanitization

真实 greedy trace 中，某些 proposal step 的 top1-top2 logit gap 会变成 `inf`。

如果直接把 `inf` 喂进 learned feature，会出现一个隐蔽问题：

- 即使 weight 为 `0`
- `0 * inf` 也会产生 `nan`
- 最后 controller probability 会被污染

这次已经在 `learned_controller.py` 里加入 gap sanitization：

- `nan -> 0.0`
- `inf -> clamp to +12.0`
- `-inf -> clamp to -12.0`
- 普通 gap 也会做绝对值上限裁剪

这是这条路线里一个非常关键的数据工程修复。

## Tests

本轮新增并通过的覆盖包括：

- `tests/test_learned_controller.py`
  - feature building
  - example extraction
  - fit / save / load round-trip
- `tests/test_decoder_greedy.py`
  - learned controller can continue
  - learned controller can stop
- `tests/test_config_loader.py`
  - learned artifact path loading
  - missing artifact path validation

本轮完整验证结果：

- `python -m pytest -q`
  - `153 passed`
- `python -m ruff check src/specdec tests`
  - passed

## Real-Model Training Run

### Training data

使用 prompt bank：

- `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`

配置基线：

- draft:
  - `HuggingFaceTB/SmolLM2-135M`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- runtime:
  - HF native
  - draft static cache + `cudagraphs`
- decode:
  - `gamma = 2`
  - `max_new_tokens = 64`

采样得到：

- prompt count:
  - `10`
- generation count:
  - `10`
- learned examples:
  - `288`

### Linear result

- artifact:
  - `outputs/analysis/learned_round_controller_20260323/learned_round_controller_artifact_20260323_050904_806318.json`
- validation accuracy:
  - `0.555556`
- validation policy gain:
  - `0.29625 ms`
- threshold:
  - `0.9`

### MLP result

- artifact:
  - `outputs/analysis/learned_round_controller_20260323/learned_round_controller_artifact_20260323_050959_342154.json`
- validation accuracy:
  - `0.569444`
- validation policy gain:
  - `0.395 ms`
- threshold:
  - `0.8`

本轮选择 MLP 作为实际 compare 的 learned controller。

## Real-Model Compare Result

compare artifact:

- `outputs/analysis/learned_round_controller_20260323/benchmark_proposal_policy_compare_20260323_051027_674633.json`

summary artifact:

- `outputs/analysis/learned_round_controller_20260323/learned_round_controller_real_model_summary.json`

### Heuristic baseline

- wall time:
  - `1.790151 s`
- tokens/s:
  - `35.7541`
- target calls:
  - `29`
- draft calls:
  - `41`
- acceptance rate:
  - `0.9024`

### Learned binary controller

- wall time:
  - `1.747761 s`
- tokens/s:
  - `36.6287`
- target calls:
  - `33`
- draft calls:
  - `37`
- acceptance rate:
  - `0.8649`

### Interpretation

这次 learned controller 给出的信号是：

- 相比 heuristic
  - wall-clock 有小幅改善
  - `1.7902 s -> 1.7478 s`
  - 大约快了 `0.0424 s`
  - tokens/s 提升约 `2.45%`
- 但是它不是通过“进一步压低 target verify”获得收益
  - 反而 `target_model_calls` 从 `29` 上升到 `33`
- 它的收益主要来自：
  - 更少的 draft continuation
  - `draft_model_calls` 从 `41` 降到 `37`

这说明 learned controller 当前学到的更像是：

- “什么时候继续 speculate 不划算”

而不是：

- “怎样用更少 target verify 换来更大的总收益”

### Against target-only

learned controller 仍然没有超过 target-only：

- speedup vs target-only:
  - `0.9726x`

所以这条路线现在的结论是：

- 相比 heuristic，已经出现小幅正收益
- 但距离真正超过 target-only 还有差距

## Current Takeaways

### Solved

- learned controller 已经从“概念”变成 repo 内真实可运行能力
- 训练、落盘、加载、runtime 决策、trace 记录都已打通
- 小型神经网络方案已经验证可行
- 在真实模型上，MLP artifact 略优于 linear artifact

### Not solved

- learned controller 还没有把 speculative 推到快过 target-only
- 当前 learned signal 主要在减少 draft continuation，而不是优化 target verify schedule
- 目前特征仍然比较轻：
  - 只看当前 observed prefix gap / round state / budget
  - 还没有直接建模 acceptance quality calibration residual 和 future verify schedule 的联合影响

## Recommended Next Steps

1. 让 controller 从“binary stop-or-continue one more step”升级成真正的
   round-level expected total cost selector，而不是只做 `k` vs `k + 1`。
2. 把 acceptance / quality 信号更直接并入 feature：
   - 当前 observed cumulative acceptance estimate
   - calibrated next-step acceptance estimate
   - observed-vs-prior quality residual
3. 不只训练 controller 本身，而是和：
   - `future_token_value_ms`
   - verify cost schedule
   一起做联合搜索。
4. 用多 prompt compare runner 做更稳的真实模型比较，而不是只看单 prompt。
