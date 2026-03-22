# Self-Speculative / Early-Exit Notes

## Why This Note Exists

当前主线已经比较清楚地证明了一件事：

- 在 HF-native + SmolLM2 这条维护主线上，`target verify` 已经压下去不少；
- 但 wall-clock 仍然常常输给 `target-only`；
- 主要原因不是高层 Python 包装，而是：
  - draft single-token decode 仍然贵；
  - target cached-batched verify 也不便宜；
  - 两边叠加后，总 forward 成本依然偏高。

所以我们需要记录一种更激进但值得研究的方向：

- 不再用“两个独立模型”做 draft/target；
- 而是尝试让同一个 target 模型在“浅层提前退出”时扮演 draft，
  然后再用完整层数做 verify。

这类思路通常可以统称为：

- `self-speculative decoding`
- `early-exit speculative decoding`

## 核心想法

标准 speculative decoding 是：

1. 小 draft 先提议若干 token
2. 大 target 一次 verify 这一串 token
3. accept / reject / correct

self-speculative / early-exit 的想法是：

1. 同一个模型先只跑前面一部分层
2. 用浅层 hidden state 预测 draft token
3. 再用完整模型验证这些 token

这样做的潜在好处是：

- 不需要额外维护第二个独立模型
- 不需要担心 tokenizer / vocab / architecture mismatch
- 两条路径共享大量参数与 cache 结构
- 如果 runtime 设计得好，浅层路径和完整路径之间可能共享更多中间结果

## 对我们当前项目的吸引力

这条方向和我们当前的几个痛点非常对口：

1. 现在 draft 虽然已经是小模型，但 single-token decode 仍然贵。
2. 两模型方案会多占显存，也会带来双 session 管理复杂度。
3. 我们一直在坚持 HF-native 路线，self-speculative 比引入一个全新 serving runtime
   更符合“自己把机制做清楚”的目标。

## 对当前代码库意味着什么

如果我们以后真的做这条路，最自然的切入点不是直接改 `SpeculativeDecoder` 算法外壳，
而是先补一个新的 adapter / session 能力层。

### 可能的实现分层

1. `ModelSession` 层支持“按层深取 logits”
2. 支持“浅层 draft logits”和“完整 target logits”
3. 只在这些能力稳定后，再把 decoder 接成 self-speculative 主流程

### 可能新增的概念

- `draft_exit_layer`
  - 比如在第 `k` 层退出，用于草拟 proposal
- `target_full_layers`
  - 完整层数，用于最终 verify
- `shared_prefix_cache`
  - 如果实现得足够深入，浅层和完整层可能共享一部分 prefix cache

## 现实难点

这条路很有潜力，但它并不“便宜”。

### 1. Hugging Face 默认接口并不直接为 early-exit 设计

我们当前主要依赖：

- `AutoModelForCausalLM`
- `past_key_values`
- `StaticCache` / dynamic cache

这些接口天然是为“完整前向”设计的，不是为“跑到第 k 层停下来，再继续往后跑”设计的。

也就是说，如果要做得干净，可能需要：

- 更深地接触模型内部 decoder block 调用；
- 甚至自己维护更细粒度的 layer-wise cache。

### 2. verify correctness 会更难证明

双模型 speculative 至少还有一个清晰边界：

- draft 给 proposal
- target 给真分布

如果改成 self-speculative，我们需要非常小心地区分：

- 浅层 draft 近似分布
- 完整层真分布

并且要确认：

- 浅层路径只是 proposal 近似
- 完整 verify 仍然严格遵守 speculative decoding 的 correctness 要求

### 3. runtime 复杂度会上升

这一方向真正想赢 wall-clock，往往依赖：

- layer-wise 共享
- 更细的 cache 复用
- 避免重复跑前缀层

如果最终实现仍然是：

- 先跑前 `k` 层一次
- 再从头到尾完整跑一遍

那收益可能会被吃掉。

## 一个更现实的渐进式落地顺序

如果以后要做，我建议按下面顺序推进。

### Step 1: 先做 capability probe

目标不是先写 decoder，而是回答两个底层问题：

1. 在当前 HF-native stack 上，能不能稳定拿到某个中间层的 logits 或 hidden states？
2. 从第 `k` 层继续往后跑的路径，能不能和 full forward 对齐？

### Step 2: 先做“单 token” early-exit spike

先不要上多 token speculative。

只验证：

- 浅层 draft token
- 完整层 verify 同一个位置
- greedy correctness 是否能稳定对齐

### Step 3: 再做 batched verify

只有在上一步稳定后，才值得继续挑战：

- prefix cache + multi-token verify
- round-level speculative loop

## 这条方向和“层裁剪”的关系

本轮我们已经先把 `max_decoder_layers` 做成了 draft runtime shaping 的一个工程化入口。

它不是 self-speculative 本身，但它非常有价值，因为它先回答了一个更基础的问题：

- 如果把 draft 变得“更浅”，端到端行为、代码结构、配置面、测试面会怎样变化？

所以可以把“层裁剪版独立 draft 模型”看作是：

- self-speculative / early-exit 之前的一步工程预演。

## 当前结论

当前这个方向：

- 很值得记录；
- 很可能是长期更有潜力的路线；
- 但还不适合立刻插入主线 decoder 里强做。

更合理的节奏是：

1. 先继续把当前双模型 HF-native 路线压到更清楚的性能边界
2. 再单独开 early-exit capability probe
3. 证明中间层路径和继续计算路径都可控之后，再决定是否进入 self-speculative 实现

## 下次真的要做时，第一批问题

1. 当前维护主线模型上，是否容易拿到 layer-wise hidden states？
2. 能否只跑前 `k` 层并稳定得到 draft logits？
3. 能否在不破坏 correctness 的前提下，从第 `k` 层继续跑完剩余层？
4. layer-wise cache 的内存开销和实现复杂度是否可接受？
5. 这条路是否真的比“继续优化双模型 runtime”更有性价比？
