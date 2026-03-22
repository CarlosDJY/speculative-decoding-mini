# 当前优化空间梳理（2026-03-22）

## 1. 目的

这份文档的目标不是重复前面几份 retrospective，而是基于它们已经沉淀出来的结论，
专门回答一个更现实的问题：

> 在当前维护主线不变的前提下，我们到底还有哪些优化空间？

这里的“当前维护主线”指的是：

- draft:
  - `HuggingFaceTB/SmolLM2-135M`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- runtime:
  - `transformers + torch`
- draft runtime:
  - `static cache + cudagraphs`
- target runtime:
  - `dynamic cache + cached_batched`
- decoding mode:
  - `greedy`

我们已经知道几件重要的事：

1. correctness 边界已经比较清楚。
2. target-only 基线已经切到 `exact_full_forward`。
3. wrapper 税不是主要矛盾。
4. 当前主要瓶颈是：
   - draft single-token decode forward
   - target cached-batched verify
5. 一些看起来显然的路线已经被证伪或至少被大幅降级：
   - bitsandbytes draft quantization on current Windows HF stack
   - thin-vs-generic cudagraphs wrapper 继续深抠
   - 简单低接受轮 cooldown 作为默认策略
   - ONNX draft 直接作为主线替代

所以接下来最重要的，不是再重复“我们之前做过什么”，而是：

- 哪些方向现在还值得做；
- 为什么值得做；
- 风险在哪里；
- 推荐的推进顺序是什么。

---

## 2. 当前优化空间的总地图

我会把剩余优化空间分成三层：

### 第一层：高优先级、仍然在当前 HF-native 主线内

这些方向的共同特点是：

- 不需要换 runtime 大框架；
- correctness 风险可控；
- 和当前 profiling 结论高度一致；
- 很可能是“下一步最该先做”的工作。

这一层包括：

1. draft runtime shaping 真正跑实：
   - 尤其是 `max_decoder_layers` sweep
2. round-level / gamma 决策从启发式升级为数据驱动
3. 联合搜索：
   - draft runtime shaping + gating / gamma
4. target verify 再向内部拆一层，确认还有没有剩余的“隐藏税”

### 第二层：中风险实验，可能有效，但需要更谨慎的工程验证

这些方向不是没道理，但：

- 需要更多实验才能确认；
- 或者可能引入新的维护复杂度。

这一层包括：

1. 更激进的“减少 draft single-token 调用次数”的 proposal policy
2. 针对 deterministic greedy 路径的更轻目标信息流
3. 针对 static cache proposal path 的更强 session/rollback 机制

### 第三层：研究级方向

这些方向潜力可能更大，但已经开始触碰“当前主线是否该继续坚持这套结构”的问题。

这一层包括：

1. self-speculative / early-exit
2. MTP / multi-token proposal head
3. 更 decode-native 的 runtime/backend
4. 模型结构级的 draft 替代路线

---

## 3. 最高优先级方向一：把 `max_decoder_layers` 真正做成主实验线

### 3.1 为什么这是当前最值得先做的

这是我现在最推荐的第一优先级。

原因非常直接：

1. 当前 profiling 已经明确表明：
   - draft forward 内部主要成本在 decoder layers
2. 我们已经把 `max_decoder_layers` 做成了正式工程入口：
   - config 支持
   - adapter 支持
   - benchmark plumbing 支持
3. 这条路线仍然保持在 HF-native 主线内部
4. 它不像 bitsandbytes 那样强依赖外部量化 runtime
5. 它不像 ONNX 那样会立刻把“draft 速度”和“draft 质量”一起复杂化

换句话说，这条路线的好处是：

- 它几乎是当前“最接近瓶颈本体”的便宜实验。

### 3.2 它解决的其实不是“模型变小”这么简单

更准确地说，`max_decoder_layers` 是在测试下面这个问题：

> 如果我们主动牺牲一部分 draft 质量，能不能换来更大的 draft 单次成本下降，并最终让总账变好？

这比“量化后是不是更快”要更干净，因为：

- 降的是 decoder compute 本体；
- 不太依赖额外 backend 魔法；
- 可解释性更强。

### 3.3 为什么之前没立刻把它做完

并不是因为这条路线不重要，而是因为前面那段时间我们优先在做两件事：

1. 先确认瓶颈到底是不是 draft decoder-layer compute
2. 先确认 round gating / quantization / ONNX 这些更直觉的方向是否更快收敛

现在这些边界已经清楚了，`max_decoder_layers` 就顺理成章变成了更核心的下一步。

### 3.4 推荐怎么做

第一轮不要搞太复杂，直接做 interleaved benchmark sweep，例如：

- base
- `layers_16`
- `layers_12`
- `layers_8`
- `layers_6`

每个变体记录：

- wall-clock
- draft calls
- target calls
- acceptance rate
- tokens per target call
- exact correctness

### 3.5 成功标准

这条线不是只看“draft 变快了没有”，而是看：

- wall-clock 是否改善
- acceptance 是否还能维持在可接受范围
- target verify 是否没有被重新抬得太高

如果某个层数点能明显降低 draft decoder-layer 时间，同时 acceptance 只温和下降，
它就很可能比当前量化路线更值得继续。

---

## 4. 最高优先级方向二：把 gating / gamma 变成“成本模型驱动”，而不是继续手工猜

### 4.1 为什么这个方向重要

我们已经多次看到同一个现象：

- 少做一些 draft 工作，未必赢；
- 因为 target verify 可能重新膨胀。

这意味着我们现在不是缺 heuristic，而是缺：

- 一个足够简单但足够有用的成本判断框架。

### 4.2 当前已有的条件已经够了

我们手里已经有：

- benchmark 数据
- profile breakdown
- round trace
- draft / target decoder-layer 时间
- per-round acceptance 信息

这已经足够支持一个简单的第一版成本模型，不需要先上复杂机器学习。

### 4.3 这条线最该解决什么问题

这条线最适合先解决两个决策问题：

1. 下一轮应不应该继续 full speculative，还是直接 single-step？
2. 当前 round 的 `gamma` 应该是 1、2、还是更大？

### 4.4 为什么我不建议继续单纯手工扫 threshold

因为目前资料已经表明：

- `proposal_logit_gap_threshold = 1.0`
  基本已经是当前 `gamma = 2` 维护路径上的最好点
- 再硬推 threshold，收益已经接近耗尽

所以继续做“人工改一个 threshold 再 benchmark”当然还能做，
但性价比会越来越差。

更合理的是把问题改写成：

> 当前 round 再多 speculate 一步，预期省下的 target verify 值不值多付出去的 draft decoder-layer 时间？

### 4.5 推荐的最小落地

先做非常简单的线性成本模型即可，例如：

- `C_target_verify`
- `C_draft_single_append`
- `C_draft_batched_append`
- `C_rejection_recovery`

然后用 round trace 里的结构化特征去估算：

- 继续 speculate 一步的 expected delta

### 4.6 这条线的最大好处

它能把两个方向统一起来：

- gating
- adaptive gamma

也就是说，后面我们不需要分别发明很多 heuristic，
而是可以把它们看成同一个决策器的不同输出。

---

## 5. 最高优先级方向三：联合搜索，而不是单点优化

### 5.1 为什么必须联合看

当前阶段已经很清楚，性能不是单点决定的，而是一个耦合系统：

- draft 单次成本
- draft 质量
- acceptance
- target verify 频率

所以任何单变量优化都可能误导。

### 5.2 最典型的联合实验

我最推荐的一组联合实验是：

1. `max_decoder_layers` sweep
2. 在每个 layer 变体上再跑：
   - `proposal_logit_gap_threshold off`
   - `proposal_logit_gap_threshold = 1.0`
3. 再看是否需要：
   - adaptive gamma
   - round single-step fallback

### 5.3 为什么这比单独做 layer sweep 更好

因为层裁剪很可能会带来一个新的平衡点：

- draft 变便宜了；
- 但 draft 质量也可能变差；
- 于是“最优 threshold / gamma”不一定还是当前 base 上那个点。

如果不做联合搜索，就很容易把一个本来有希望的变体错判成没用。

### 5.4 推荐的推进顺序

最现实的顺序是：

1. 先做 layer-only sweep
2. 选出 2 个最有希望的 layer 变体
3. 只在这 2 个变体上做小规模 heuristic / gamma 联合搜索

这样控制实验量，同时保留系统性。

---

## 6. 高优先级方向四：target verify 再向内部拆一层

### 6.1 为什么还值得继续看 target 侧

虽然这段时间的重点更偏 draft，但 target 侧并没有“彻底结束”。

原因是：

- 当前 target cached-batched verify 仍然不是便宜操作；
- 而且它是 speculative 总账的另一大项。

### 6.2 这里不是要回到旧路线

我要强调，这里并不是建议回到那些已经被压过的方向，比如：

- 再把 target 整体切到 static cache + compile
- 再无休止地重试已经被证明不占优的 target runtime 组合

更合理的是做一件更细的事情：

- 把 dynamic target forward 本体内部耗时再拆一层

例如继续区分：

- attention vs MLP
- logits/head 路径
- dynamic cache 相关 bookkeeping

### 6.3 为什么这一步现在有意义

因为现在 draft 侧已经被挖得比较深了，target 侧反而成了“相对没那么细”的一边。

如果之后我们真的想做成本模型或者更 aggressive 的 round controller，
我们需要知道：

- 每少一次 target verify，到底值多少钱；
- 这个钱是不是稳定；
- 是 attention 成本主导，还是别的部分还有税。

### 6.4 我对这条线的判断

这条线更偏“量化认知”，不一定马上直接带来加速，
但它能显著提高后续决策质量。

所以我会把它放在高优先级，但排在 layer sweep 和成本模型之后。

---

## 7. 中风险方向一：进一步减少 draft single-token 调用次数

### 7.1 为什么这条线仍然没结束

前面我们已经沿这条线拿到过真实收益：

- deferred final proposal append
- batched greedy catch-up
- rejection replay batched 化

这说明：

- “少做一些 draft single-token append” 这条总方向是对的。

### 7.2 为什么现在属于中风险而不是最高优先级

因为低垂果子已经摘掉不少了。

后面再往前走，往往会更快碰到两个限制：

1. proposal 的 sequential dependency  
   也就是说，标准 draft propose 本来就是一步依赖一步的
2. correctness / 语义复杂度  
   调用形状一旦改太多，维护难度会上升

### 7.3 还有哪些可看的点

仍然可以继续看几类局部机会：

1. 是否还有多余的 proposal append 在某些 round 形状下可裁掉
2. 是否能把更多 catch-up / replay 统一成 batched path
3. 是否能在 deterministic greedy 路径上进一步减少“为了得到同一个结论而走的多余 forward”

### 7.4 我的判断

这条线仍然值得继续做，但更适合在：

- layer sweep
- 成本模型

之后，再针对最值得的子点精确出手。

---

## 8. 中风险方向二：deterministic greedy 路径上的“更轻目标信息流”

### 8.1 这个方向的直觉

当前 deterministic greedy verify 并不需要完整采样分布，
它主要需要的是：

- 每个 verify 位置的 greedy token id
- 某些 commit / rewind 场景下的 current logits

这意味着理论上有一个问题可以问：

> 我们是不是还在为了 greedy verify 物化了比真正需要更多的信息？

### 8.2 为什么我把它放中风险

因为从已有 profiling 看：

- `materialize_logits` 不是主要大头

这说明它未必是高收益方向。

但它仍然不是完全没价值，因为：

- target cached-batched verify 是大头；
- 在这个大头里，哪怕不是主项，也可能存在可以继续抠掉的小块。

### 8.3 可能的具体路线

例如可以实验性地探索：

1. target cached-batched append 的返回结构是否可以在 greedy-only 模式下裁剪
2. 是否可以只保留：
   - final logits row
   - 需要 rewind 的关键 row
   - greedy ids
3. 是否可以减少 Python list/unbind 级别的返回物组织

### 8.4 风险

这条线的风险在于：

- 很容易做出“代码更复杂，但只省了极少时间”的结果

所以它不该排到前面，但也不是完全不值得记录。

---

## 9. 中风险方向三：proposal session / rollback 机制再设计

### 9.1 为什么会想到这条线

虽然 profiling 已经表明：

- `hf.session.fork`
  不是当前主瓶颈

但 proposal session 的生命周期设计仍然影响：

- 实现复杂度
- 状态管理复杂度
- 某些路径下的额外调用形状

### 9.2 它为什么没进高优先级

因为已有数据已经说明：

- fork / deepcopy 不是主要矛盾

所以如果继续在这里花很多时间，风险很大：

- 很可能会做出一个更复杂但收益不大的方案。

### 9.3 什么时候才值得做

只有在下面两种情况下它才重新变得值得：

1. layer sweep 或成本模型把 draft forward 本体继续压低以后  
   这时 fork 税可能相对上升
2. 我们决定做更激进的 proposal policy / early-exit / self-speculative  
   那时 session 机制本身可能需要升级

所以目前这条线更适合“记录为候选”，不适合优先投入。

---

## 10. 研究级方向一：self-speculative / early-exit

### 10.1 为什么这是研究级而不是工程级

这条路线潜力很大，因为它有机会同时改变几件事：

- draft 成本
- target / draft 的 tokenizer 和架构耦合
- 双模型同时驻留的成本

但它之所以是研究级，是因为它已经不是在“优化当前实现”，而是在：

- 改变 speculative 的系统形态

### 10.2 它的潜在优势

如果能把 target 的前若干层当成 draft，
或者做可控的 early-exit，那么理论上可能获得：

- 更少的模型切换成本
- 更少的额外显存压力
- 更自然的 tokenizer / family 一致性

### 10.3 它当前为什么不该先做

因为在当前阶段，我们还没把更便宜、更低风险的方向试透。

如果现在就跳到 self-speculative，很容易出现：

- 研究难度一下子上升；
- 但还不确定是不是必须走到这一步。

所以这条线非常值得单独保留，但不建议先于：

- layer sweep
- 成本模型

执行。

---

## 11. 研究级方向二：MTP / multi-token proposal

### 11.1 这是一个真正可能跨越 ceiling 的方向

当前维护主线的一个根本限制是：

- proposal 还是单 token sequential decode

只要这一点不变，draft 侧就很难真正摆脱 single-token decode runtime ceiling。

所以如果想要更大级别的突破，一个非常自然的方向就是：

- multi-token prediction
- multi-token proposal head
- Medusa-like / next-token-head-like 路线

### 11.2 为什么它很有吸引力

因为它不是在“把同一个单步 decode 再省 2ms”，
而是在减少：

- sequential dependency 的深度

这类方向理论上更有机会带来结构性收益。

### 11.3 为什么现在还不适合立刻做

因为它已经不再是“用当前模型、当前 adapter 轻改一下”的事情了。

它会带来：

- 新模型要求
- 新 verify 形状
- 新 correctness 讨论

所以这条线更适合被记录成“如果 HF-native 主线继续逼近 ceiling，就该认真立项的下一阶段方向”。

---

## 12. 研究级方向三：更 decode-native 的 runtime / backend

### 12.1 为什么这条线始终存在

前面越来越多的证据都指向：

- 当前 HF-native 路线下，compiled draft single-token decode 很像已经逼近这个栈的可用上限。

这并不代表项目写得不好，而是说明：

- 这条栈本身可能就不够为“极致 decode latency”优化。

### 12.2 为什么现在还不该马上切

因为用户已经明确表达过偏好：

- 先把 HF-native 主线尽量做透；
- 尽量自己理解这些细节，而不是过早把问题外包给专门 runtime。

所以这条路线更像是：

- 如果前面几条高优先级路线都跑完，仍然没有 wall-clock 胜利，
  那么就该认真接受“需要更低层 runtime”的现实。

### 12.3 我对 pipeline / overlap 的判断

这也顺便回答一个常见直觉：

- 能不能做流水线？

在单 GPU、单样本、标准 speculative dependency 链上，
pipeline 的天然空间其实没有看起来那么大，因为：

- target verify 依赖 draft proposal 结果
- correction / extra token 又会反过来影响下一轮状态

所以真正有意义的 overlap 往往不是“简单并行两个大 forward”，
而更可能来自：

- 更底层 runtime 调度
- 更好的 kernel 形状
- 或者多 token proposal 结构

也就是说，pipeline 不是完全没可能，
但在当前这条实现里，它不该排在前面。

---

## 13. 我当前最推荐的推进顺序

如果接下来要继续做，我建议按下面这个顺序推进。

### Step 1：做 draft `max_decoder_layers` interleaved sweep

这是当前最值得先做的，因为：

- 它最贴近当前主瓶颈
- 工程入口已经准备好了
- 风险和复杂度都相对低

### Step 2：在 layer sweep 结果上建立简单成本模型

先别学复杂模型，只要能回答：

- 多 speculate 一步值不值
- `gamma=1/2/3` 哪个更划算

就够了。

### Step 3：做“layer sweep + threshold/gamma”的联合搜索

不要只盯单变量最优。

### Step 4：target verify 再拆一层内部成本

让后续决策更稳。

### Step 5：如果仍然赢不了，再认真评估研究级方向

优先顺序建议是：

1. self-speculative / early-exit
2. MTP / multi-token proposal
3. 更 decode-native runtime/backend

---

## 14. 一句话结论

如果把当前优化空间压缩成一句话，那么就是：

在当前 HF-native 主线上，最值得先继续做的不是再抠 wrapper、也不是继续迷信量化或局部后端切换，而是围绕“draft decoder-layer compute 仍然很贵”这个核心事实，优先推进 draft layer 裁剪、成本模型驱动的 gating / gamma，以及它们的联合搜索；如果这些低风险路线都跑完仍然没有稳定 wall-clock 胜利，再把 self-speculative、MTP 或更 decode-native runtime 当作下一阶段研究方向。
