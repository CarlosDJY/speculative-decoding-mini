# Speculative Decoding Technical Notes

## Objective
这份笔记用于固定当前项目中对 Speculative Decoding Mini 实现的技术基线，避免后续在 acceptance rule、纠偏采样或工程边界上产生歧义。

## Terminology
- `draft model` / `assistant model`
  - 更小、更快，用来先提议一小段候选 token。
- `target model` / `verifier model`
  - 更大、更贵，用来一次性验证 draft 的候选，并保证最终输出分布仍与纯 target 解码一致。
- `gamma`
  - 每轮由 draft 预先提议的候选 token 数。

## Standard Per-Round Flow
给定当前已经确认的前缀 `prefix`，一轮标准 speculative decoding 包含以下步骤：

1. `draft` 从 `prefix` 开始，连续生成 `gamma` 个候选 token：
   - 候选序列记作 `y_1, y_2, ..., y_gamma`
   - 同时记录每一步 draft 对该候选 token 的概率 `q_i = q(y_i | prefix, y_<i>)`
   - 为了支持拒绝后的纠偏采样，实践中最好能保留每一步的完整 draft 分布 `q_i(.)`

2. `target` 对 `prefix + y_1 + ... + y_gamma` 做一次验证：
   - 取出各位置上对候选 token 的概率 `p_i = p(y_i | prefix, y_<i>)`
   - 最稳妥的标准实现会额外拿到第 `gamma + 1` 个位置的 target 分布，以便在“全部接受”时继续额外采样一个 token

3. 依次校验每个候选 token：
   - 对第 `i` 个候选，接受概率为 `a_i = min(1, p_i / q_i)`
   - 采样 `u ~ Uniform(0, 1)`
   - 如果 `u <= a_i`，则接受 `y_i`
   - 如果 `u > a_i`，则在第 `i` 位发生拒绝

4. 若第 `i` 位被拒绝：
   - 保留此前已接受的 `y_1 ... y_{i-1}`
   - 当前位从纠偏分布 `r_i(token) ∝ max(0, p_i(token) - q_i(token))` 中采样一个新 token
   - 丢弃第 `i` 位之后的所有 draft 候选
   - 本轮结束，从新前缀进入下一轮

5. 若 `gamma` 个候选全部被接受：
   - 还要再从 target 在第 `gamma + 1` 个位置的分布采样一个新 token
   - 这一步不能省略，否则就偏离了标准 speculative decoding 的闭环

## Easy-To-Miss Correctness Details
- 接受率看的是概率 `p / q`，不是 logits 比值。
- 拒绝后的重采样来自 `max(0, p - q)` 的归一化分布，而不是直接从 `p` 采样。
- 校验顺序必须按 token 顺序推进，不能把 `gamma` 个位置当成彼此独立。
- 若采样器会把某些 token 截断成 0 概率，例如 top-k / top-p，则 `q(token)=0` 的 support 问题会让 acceptance 与 correction 都更难处理。
- 如果要支持 sampling，draft 与 target 的接受率计算必须建立在同一“处理后的最终分布”上，例如温度缩放之后的概率。

## Recommended Scope For Mini V1

### Prioritize
- `batch_size = 1`
- 固定 `gamma`
- 同 tokenizer / 同 vocab 的 draft 与 target
- `greedy`
- `multinomial + temperature`
- `max_new_tokens` 与 `eos` 停止条件
- 统计指标：
  - 每轮接受 token 数
  - 总接受率
  - target forward 次数
  - 每次 target forward 平均产出 token 数

### Defer
- `top-k` / `top-p` / `min-p`
- batching 与多 prompt
- 动态 `gamma`
- beam search
- 多级 draft
- 复杂 cache 回滚
- 量化和内核级优化

## Interface Design Implications
为了让实现保持清晰，建议把系统拆成四层：

1. `ModelAdapter`
   - 统一暴露“给定 prefix，返回下一步 logits / probs 或多步验证结果”的接口

2. `Sampler`
   - 将 logits 转成分布并执行 greedy 或 multinomial
   - 明确暴露最终用于 acceptance 的概率值

3. `SpeculativeDecoder`
   - 编排 propose、verify、accept/reject、all-accept extra token 逻辑

4. `Metrics / Trace`
   - 记录每轮候选、接受位置、拒绝原因、额外 token、累计加速统计

## Validation Strategy
建议把“算法正确”与“工程加速”拆开验证：

- 第一层：`greedy` 下输出应与纯 target greedy 完全一致
- 第二层：toy 分布或固定 seed 的小规模采样实验，验证 acceptance / correction 分支能运行并给出合理统计
- 第三层：若接入真实模型，再对比 target-only 与 speculative decoding 的 forward 次数和 wall-clock

## Decisions Requiring User Confirmation
1. 初版是先做 toy / mock logits 验证版，还是直接接 PyTorch / Transformers 真实模型？
2. 采样范围是只做 `greedy`，还是同时做 `greedy + multinomial`？
3. cache 策略是先做“拒绝后重算前缀”的简化版，还是一开始就引入更复杂的 cache 管理？
4. `gamma` 初版是否固定？
5. 验收标准是先看 greedy 一致性，还是同时要求一层采样分布近似验证？

## Sources
- Original paper: https://arxiv.org/abs/2302.01318
- Hugging Face assisted decoding docs: https://huggingface.co/docs/transformers/en/assisted_decoding
