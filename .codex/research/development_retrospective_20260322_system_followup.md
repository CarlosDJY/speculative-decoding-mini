# Speculative Decoding Mini 开发复盘（四）
## 从 Runtime 深挖走向系统性实验收口

## 1. 这份文档的定位

这是一份新的续写型复盘文档，承接前面三份材料：

- `development_retrospective_20260321.md`
- `development_retrospective_20260321_performance_followup.md`
- `development_retrospective_20260322_runtime_deep_dive.md`

如果说前三份文档主要解决的是下面这些问题：

1. 这个项目最初是怎么从零搭起来的。
2. 为什么我们先做 toy correctness，再接真实 Hugging Face 模型。
3. 为什么 Qwen 路线在当时的 `transformers` 语义下不适合继续推进 cached batched verify。
4. 为什么后来切到 SmolLM2，并把 `greedy + cached_batched` 路径恢复到 exact correctness。
5. 为什么 wall-clock 仍然慢于 target-only，以及我们如何一步步把热点击穿到 draft decode / target verify。

那么这第四份文档的重点就是更靠后的这一段：

1. 在 runtime 深挖以后，我们又具体做了哪些系统性实验。
2. 这些实验分别是怎么设计的，为什么值得做。
3. 哪些问题已经解决，哪些只是被澄清，哪些依然没有解决。
4. 为什么有些路线虽然“能跑”，最后仍然不适合作为维护主线。
5. 当前这条维护主线最真实的状态是什么。

这份文档会尽量避免把内容写成简单 changelog，而是更强调：

- 我们当时在解决什么问题；
- 为什么这样设计实验；
- 从结果里到底能学到什么；
- 它如何影响后续工程决策。

---

## 2. 写这份文档时，项目已经处在什么状态

进入这份文档对应的阶段时，项目已经不再是“算法可能是对的，也可能只是偶然跑通”的状态了，而是已经有了一条相对明确的维护主线。

### 2.1 当前维护主线

当前维护主线是：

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

### 2.2 当前 correctness 基线

到这个阶段时，我们已经明确建立了两个很重要的 correctness 决策：

1. 当 `decode.target_verify_mode = cached_batched` 时，`target-only` 基线不再使用旧的 incremental cached 参考，而是统一走：
   - `exact_full_forward`
2. greedy 模式不再沿用 exact-sampling rejection 语义，而是单独做成 deterministic verify/correct 路径：
   - accept iff `draft_token == argmax(target_logits)`
   - reject 时直接发 `argmax(target_logits)`

这两个决策的意义非常大，因为它们解决了后续一切 benchmark 的前提问题：

- 我们到底在和谁比；
- 我们比的是不是同一个 reference；
- speculative 路径和 target-only 路径是不是在做同一件事。

### 2.3 当前最大的未解问题

虽然 correctness 已经恢复，target calls 也已经被明显压下去，但最核心的性能问题并没有真正解决：

- speculative 仍然没有稳定、显著地快过 target-only。

而且通过前一阶段的 runtime deep dive，我们已经知道：

- 主要矛盾不再是高层 Python wrapper；
- 也不是 trace / metrics / sampling 这种外围 bookkeeping；
- 主要成本已经收敛到了：
  - draft 单 token decode 的真实 forward 成本；
  - target cached-batched verify 的真实 forward 成本。

这意味着，这一阶段的工作不再是“补 correctness”，而是更典型的系统工程问题：

- 如何用更可信的实验方法继续缩小不确定性；
- 如何判断某个优化是代码问题，还是 runtime/backend ceiling；
- 如何在不丢失维护性的前提下继续挖性能。

---

## 3. 这一阶段的总目标

这一阶段我们实际上围绕三个总目标在推进。

### 3.1 目标一：把“猜测式优化”尽量变成“证据驱动优化”

也就是说，不再满足于：

- “我感觉这里可能慢”
- “这个优化看起来应该有用”

而是尽量要求每条判断后面都能挂上 artifact：

- benchmark JSON
- profile JSON
- trace summary
- runtime probe

### 3.2 目标二：继续坚持 HF-native 主线

用户已经多次明确表达过偏好：

- 尽量不要太早把核心问题外包给 vLLM / SGLang 这类现成 serving runtime；
- 更希望先在 `transformers + torch` 这条路径上，把算法、cache 语义、runtime 行为都搞明白。

所以这一阶段虽然会做实验性 spike，但总体原则依然是：

- 主线保持 HF-native；
- spike 可以做；
- 但 spike 不自动进入主线。

### 3.3 目标三：把“值得维护”和“仅仅能跑”区分开

这个目标非常工程化，但也非常重要。

很多优化路线的问题不是“完全不可行”，而是：

- 能跑；
- 甚至局部指标也不错；
- 但引入的维护面、环境脆弱性、正确性风险不成比例。

所以这阶段最有价值的一类结论，往往不是“成功加速了”，而是：

- 这条路虽然能做，但暂时不值得放进主线。

---

## 4. 第一组工作：继续收敛测量方法，避免被 benchmark 噪声误导

在进入 round gating、量化、ONNX 这些更具体的实验前，我们其实先处理了一件很容易被忽略、但非常关键的事：

- 如何让 benchmark 更可信。

### 4.1 为什么这一步重要

到了这一阶段之后，很多候选优化的收益已经不是数量级上的，而是更小的边际变化。

这种时候如果 benchmark 方法学不够稳，就很容易出现两种坏情况：

1. 把随机波动看成优化收益。
2. 因为噪声太大，错过真正有价值的改动。

所以这段时间我们专门强调：

- interleaved compare
- 同一进程内多路比较
- 把“公平性”本身当成工程任务处理

### 4.2 我们具体做了什么

这部分工作延续了上一份 runtime deep dive 文档里的方法：

- 做三路 interleaved benchmark runner
- 把 target-only、base speculative、变体 speculative 在更接近同温层的运行条件下交错执行
- 尽量减少：
  - 首次 warmup 偏差
  - GPU 波动
  - 单次 run 偶然快/慢带来的误判

### 4.3 学到的东西

这一步最重要的学习不是某一个具体数字，而是一个方法论：

- 越往后做性能优化，越不能只看单次 benchmark。

后面我们之所以能更有把握地判断：

- 某个 threshold 看起来“偶尔能赢”但其实不稳；
- 某个量化方案的局部 microbenchmark 虽然不错，但 end-to-end 仍然不值得；

很大程度上靠的就是这一步建立起来的测量纪律。

---

## 5. 第二组工作：继续深挖 draft runtime，确认 wrapper 不是主矛盾

这部分和上一份 runtime deep dive 文档紧密相连，但这里要重新总结它的价值，因为它直接决定了后面我们为什么转向“减少调用次数”，而不是继续抠 wrapper。

### 5.1 当时要回答的问题

在更早的 profiling 里，我们已经看到：

- `hf.session.append_token`
- `hf.session.append_tokens`

是非常重的热区。

但这还不够，因为 `append_token` 慢，可能有两种完全不同的解释：

1. 我们自己的 session wrapper 写得不够好。
2. 真正慢的是模型 forward 本体。

如果不把这两者拆开，后面就很容易优化错方向。

### 5.2 我们是怎么做的

我们做了几层逐级深入的分析：

1. phase-level breakdown  
   把 `append_token` / `append_tokens` 内部分成：
   - `prepare`
   - `cache_position`
   - `forward`
   - `materialize_logits`
   - `commit`

2. forward 内部继续拆  
   把 `forward_causal_lm(...)` 里面和模型调用有关的部分单独量出来。

3. thin-vs-generic probe  
   专门比较在 compiled `cudagraphs` 路径里：
   - generic wrapper
   - thin single-token specialization

4. loop-free runtime probe  
   在尽量剥离 decoder 主循环的情况下，直接测固定 prefix 下的一次 decode primitive。

### 5.3 得到的关键结论

关键 artifact 包括：

- `outputs/analyses/draft_cudagraphs_thin_vs_generic_probe_20260322_072218.json`

最终结论非常清楚：

1. wrapper 本身不是主要瓶颈。
2. `prepare/cache_position/commit` 这些外围开销都很小。
3. 真正的大头在模型 forward 本体。
4. 在当前这条维护主线上，thin-vs-generic 的差距几乎为零：
   - generic direct:
     - `~25.40 ms`
   - thin direct:
     - `~25.37 ms`
   - delta:
     - `~0.03 ms`

### 5.4 这一步为什么重要

这一步最大的价值不是“优化成功了多少”，而是成功排除了一个非常容易继续浪费时间的方向：

- 继续死磕 wrapper 层，已经很难带来实质性 end-to-end 改善。

也正因为这个结论足够清楚，后面我们的思路才开始系统性转向：

- 少想“单次 append_token 还能不能再快一点”；
- 多想“哪些 append_token 根本不该发生，或者能不能改成 batched”。

---

## 6. 第三组工作：round-level speculate-or-not gating

当 draft 单 token decode 已经被证明很贵之后，一个很自然的想法出现了：

- 能不能不是每一轮都照常 speculate；
- 能不能在某些“不划算”的轮次里，保守一点。

这一类工作后来发展成了 round-level gating。

### 6.1 设计原则：先保 correctness，再谈是否划算

这里我们非常克制，没有直接在 decoder 主循环里硬塞一个“临时 target-only 直出路径”，而是沿用了已经维护中的 verified round machinery。

也就是说，我们的保守模式不是：

- 随便新开一条 ad-hoc target 路径

而是：

- 正常 speculative round
- 或者 conservative `single_step` verified round

这样做的原因很简单：

- 当前 SmolLM2 `cached_batched` greedy 路径里的 target session handoff 本来就比较 delicately balanced；
- 如果再引入一条新的“一步直出”特殊路径，correctness 风险会显著上升。

这是一个很典型的工程决策：

- 复用已有正确语义，比额外发明一个更“聪明”的捷径更重要。

### 6.2 第一类 gating：after-correction single-step

最早保留下来的保守策略是：

- `round_single_step_after_correction`

它的直觉是：

- 如果上一轮刚发生 correction，说明 draft/target 在那个局部点上已经发生分歧；
- 那么下一轮先保守一点，也许比继续拉满 speculate 更合适。

这个策略在维护主线上是 correctness-safe 的，但它并没有带来我们希望的性能结果：

- 它能跑；
- 也能保持 exact correctness；
- 但 wall-clock 并没有优于当前 baseline speculative。

所以它最终被保留为一个安全开关，但没有成为默认主线策略。

### 6.3 第二类 gating：基于 low-accept 的 cooldown

后面我们又进一步想：

- 纯粹只看“刚发生 correction”这个信号，是不是太稀疏了；
- 有没有更常见但仍然安全的信号，能表示“最近 speculate 性价比不好”。

于是有了：

- `round_single_step_after_low_accept_rounds`
- `round_single_step_low_accept_max_accepted_tokens`

### 6.4 这个想法为什么看起来合理

因为从维护主线的 round trace 里我们看到：

- `outputs/analysis/round_trace_summary_latest.json`

在那个样本上，25 个 speculative rounds 的 accepted histogram 是：

- `accepted_count = 2`:
  - `17` 轮
- `accepted_count = 1`:
  - `6` 轮
- `accepted_count = 0`:
  - `2` 轮

这说明：

1. “纯 zero-accept” 其实很少。
2. “低 accept（比如只 accept 0 或 1 个 token）”要常见得多。

所以如果我们只在 zero-accept 后进入 cooldown，信号可能太稀疏。
如果允许“低 accept”也触发，理论上更有机会减少不划算的 speculate 轮次。

### 6.5 结果如何

关键 artifact：

- `outputs/analysis/low_accept_compare_20260322_084815.json`

主要结果是：

- base speculative:
  - wall-clock:
    - `~1.912 s`
  - `target_model_calls = 26`
  - `draft_model_calls = 49`
  - `acceptance_rate ≈ 0.8163`

- `low_accept_1x1`:
  - wall-clock:
    - `~2.283 s`
  - `target_model_calls = 32`
  - `draft_model_calls = 53`
  - `acceptance_rate ≈ 0.7925`

- `low_accept_2x1`:
  - wall-clock:
    - `~2.157 s`
  - `target_model_calls = 26`
  - `draft_model_calls = 49`
  - `acceptance_rate ≈ 0.8163`

### 6.6 这说明了什么

这个实验非常有教育意义，因为它说明了一件很容易被忽略的事：

- “更保守”并不自动等于“更快”。

为什么？

因为 speculative decoding 是一个双边账本：

1. 你少做了一些 draft work。
2. 但你可能同时把 target verify 频率重新抬高了。

如果 target 侧成本重新膨胀得更快，那么总账反而更差。

所以 low-accept cooldown 最后的结论是：

- correctness-safe：
  - 是
- 工程上值得保留：
  - 是，作为安全开关和值得记录的思路
- 当前主线默认策略：
  - 否，因为在真实维护路径上净收益为负

### 6.7 第三类 gating：基于 logit-gap 的 round-level single-step

我们还尝试过更激进的方向：

- `round_single_step_logit_gap_threshold`

它的意图是：

- 如果 draft 当前 top1-top2 logit gap 太小，说明它并不“自信”；
- 那么这一轮就直接更保守一点，不再做完整 speculate。

但在当前维护的 HF `cached_batched` real-model 路径上，这条线没有进入主线，原因有两个：

1. 它在那个路径上并没有证明 correctness-safe。
2. 即便在某些局部读数上看起来像是能省 draft calls，整体 wall-clock 也并不理想。

因此当前代码里对它的态度是：

- 明确保留为受限实验想法；
- 不允许在维护主线中默默启用。

这是一个非常成熟的工程判断：

- 不是所有“理论上有道理”的 heuristic 都应该进主线；
- 尤其是当它踩在 correctness 敏感区域时。

---

## 7. 第四组工作：draft runtime shaping

既然主要瓶颈之一是 draft decode forward 本体，那么除了调 round policy，我们还需要尝试改变 draft 本身的 runtime 形状。

### 7.1 两条直接思路

这一阶段我们主要把两类能力做成了正式工程入口：

1. `max_decoder_layers`
2. `quantization`

### 7.2 为什么先把它们做成配置层入口

这是一个很典型的软件工程取向。

与其每做一次实验都在 adapter 里临时改代码，不如先把下面这些入口正规化：

- 配置字段
- 加载校验
- benchmark payload 留痕
- 测试覆盖

这样后面无论是自己继续试，还是你之后回看、复现实验，都会顺很多。

### 7.3 `max_decoder_layers`

`max_decoder_layers` 的想法比较直接：

- 不改 tokenizer；
- 不改 decoder 主流程；
- 只在加载 draft 模型时，把 decoder layers 裁短。

在当前 Windows + HF-native 栈里，这条路之所以重要，是因为：

- 它不依赖额外 runtime；
- 不依赖外部量化库；
- 语义也比较清楚；
- 是一个很干净的“更便宜 draft”实验杠杆。

虽然这份文档对应阶段的重点不在层裁剪 benchmark 本身，但它的工程化意义很明确：

- 我们已经把“裁短 draft”从一个手工 hack，变成了可配置、可测试、可 benchmark 的正式功能。

### 7.4 `quantization`

`quantization` 的引入则更谨慎一些。

原因是我们很早就意识到：

- 量化并不是一个单纯的“开关”；
- 它既涉及模型加载，也涉及 backend、kernel、设备放置和 compile 路径。

因此我们在配置层做了两件很重要的事：

1. 先把量化模式限制在清楚可表述的选择集里：
   - `bitsandbytes_8bit`
   - `bitsandbytes_4bit`
2. 明确禁止当前维护主线里不可信的组合：
   - `compile_enabled = true` 不能和非空 `quantization` 同时启用

这件事背后的思想很重要：

- 配置系统不只是“帮用户输入参数”，
- 它也应该负责阻止已知不可靠的组合。

---

## 8. 第五组工作：bitsandbytes 量化实验

这部分工作是这一阶段最典型的“看起来很合理，但最后被证伪”的路线之一。

### 8.1 为什么我们会试这条路

表面上看，这个思路非常自然：

- 当前 draft 是瓶颈之一；
- 当前 draft 用的是全精度 HF 路径；
- 那是不是找一个更轻、量化后的 draft，就可能明显更快？

这个直觉本身没有错，所以它值得被认真验证，而不是直接凭经验否掉。

### 8.2 我们具体怎么做的

这次实验不是停留在“纸上讨论”，而是做了完整的工程落地：

1. 在活跃的 `specdec` conda 环境中安装 `bitsandbytes`。
2. 先做加载可用性探测：
   - `outputs/analysis/quantization_probe_latest.json`
3. 再做真实模型 benchmark 对比：
   - `outputs/analysis/quantization_compare_20260322_085258.json`
4. 同时把不可信的配置组合通过 config guard 直接封死。

### 8.3 可用性层面发生了什么

结果其实有一点出人意料：

- `bitsandbytes_8bit` 在这台 native Windows 机器上并不是完全不能用；
- 它在几种配置里都能成功加载：
  - static cache + compile config
  - static cache + eager config
  - dynamic cache + eager config

这说明：

- “能不能装上” 不是这条路的主要问题；
- 真正的问题在于它是否真的能带来稳定、可信的 runtime 收益。

### 8.4 为什么我们要加 `quantization + compile` guard

虽然量化模型可以加载，但 `quantization + compile` 这条组合在当前维护路径上不可信。

原因包括：

- 会出现 repeated `skipping cudagraphs due to multiple devices`
- 会出现空 CUDA graph warnings
- 也就意味着：
  - 你表面上像是打开了 compile fast path，
  - 实际上并没有进入一个值得信任的 compiled runtime 状态。

所以我们做了非常明确的工程收口：

- `HFModelConfig` 直接拒绝：
  - `compile_enabled=true` 且 `quantization != null`

这不是“限制功能”，而是在保护 benchmark 语义：

- 防止项目以后落到一个“看起来开了优化，实际是伪快路径”的状态里。

### 8.5 benchmark 结果

关键 artifact：

- `outputs/analysis/quantization_compare_20260322_085258.json`

主要读数：

- baseline full-precision draft:
  - speculative wall-clock:
    - `~1.903 s`

- `bitsandbytes_8bit + static eager`:
  - speculative wall-clock:
    - `~7.971 s`

- `bitsandbytes_8bit + dynamic eager`:
  - speculative wall-clock:
    - `~8.012 s`

### 8.6 结论

这条路线的结论非常明确：

- 在当前 native Windows + HF-native + maintained SmolLM2 路线下，
  draft-side `bitsandbytes` 量化是明显 net-negative 的。

更重要的是，这个实验逼出了一个很关键的认知：

- “参数更少 / 精度更低” 不等于 “end-to-end 更快”。

真正决定结果的，不只是 bit-width，还包括：

- kernel 是否适配；
- runtime/backend 是否合适；
- compile 路线是否可信；
- 为量化引入的额外包装成本是否反而更大。

换句话说，这次实验的教学价值其实很高：

- 它让我们更不容易再被“量化应该天然更快”的直觉误导。

---

## 9. 第六组工作：ONNX draft spike

如果说 bitsandbytes 量化实验是在现有 HF 加载路径里继续压，那么 ONNX spike 就是在保持 decoder 核心不变的前提下，试着换一条 draft 执行后端。

### 9.1 为什么值得试 ONNX

当时我们已经知道：

- draft 单 token decode 很贵；
- HF-native compiled 路线已经被挖得比较深；
- 单靠 wrapper 层继续抠，收益很有限。

所以一个合理的问题就是：

- 在不改 decoder 核心算法的前提下，能不能给 draft 换一个更适合执行的后端？

ONNX spike 的价值就在这里：

- 它不是直接放弃 HF-native 主线；
- 它是一个受控实验：
  - 只替换 draft 后端；
  - target 仍然留在维护中的 HF SmolLM2-1.7B 路线上；
  - speculative decoder 主逻辑保持不变。

### 9.2 我们具体做了什么

这次 spike 做得相当完整：

1. 在 `specdec` conda 环境中安装：
   - `onnxruntime-gpu==1.22.0`
2. 用干净环境验证 provider：
   - `python -s`
   - 或 `PYTHONNOUSERSITE=1`
3. 下载并检查：
   - `onnx-community/SmolLM2-135M-ONNX`
4. 新增实验性适配器：
   - `src/specdec/adapters/onnx.py`
5. 增加 CLI spike 入口：
   - `python -m specdec.cli onnx-draft-spike ...`
6. 增加单元测试：
   - `tests/test_onnx_adapter.py`
7. 把依赖定义也正规化：
   - `pyproject.toml`
   - `environment.yml`

### 9.3 环境层面的一个重要坑

这次 spike 里再次暴露了一个我们在更早阶段就遇到过的问题：

- user-site contamination

也就是说，在这台机器上如果不用：

- `python -s`
- 或 `PYTHONNOUSERSITE=1`

你很可能根本不是在用当前 conda 环境里的那套 `onnxruntime`。

这看起来像是“小环境问题”，但其实很关键，因为如果这里不处理干净：

- 你后面看到的 provider 行为、性能、兼容性都不可信。

### 9.4 ONNX 模型结构是否适配现有 decoder

这是这次 spike 最早要验证的核心问题之一。

结论是：

- `onnx-community/SmolLM2-135M-ONNX` 提供的图，尤其是 `model_int8.onnx`，
  接口形状与我们现有的 `ModelSession` 抽象是兼容的。

具体来说，它能接受：

- prompt 输入
- attention mask / position ids
- 显式 past key values

所以它可以被包装进现有 adapter/session 抽象，而不需要重写 speculative decoder 核心逻辑。

这一步非常重要，因为它回答了一个架构级问题：

- ONNX spike 不是另起炉灶；
- 它是可以复用当前 decoder 基础设施的。

### 9.5 ONNX 图筛查结果

我们在 CPU 上先做了轻量筛查：

- `model_int8.onnx`
  - `start_session ≈ 41.7 ms`
  - `append_token ≈ 24.7 ms`
- `model_uint8.onnx`
  - `start_session ≈ 37.2 ms`
  - `append_token ≈ 23.4 ms`
- `model_bnb4.onnx`
  - `start_session ≈ 23.5 ms`
  - `append_token ≈ 22.6 ms`

这组结果说明：

- 从 microbenchmark 角度看，量化后的 ONNX draft 图并不慢；
- 甚至在某些局部上，看起来是有希望优于当前 HF BF16 draft 的。

### 9.6 与 HF draft 的局部对比

在维护 prompt 上，`model_int8.onnx` 的 draft microbenchmark 读数是：

- ONNX `model_int8.onnx` + CPU:
  - `start_session ≈ 38.0 ms`
  - `append_token ≈ 24.8 ms`
- HF draft `HuggingFaceTB/SmolLM2-135M` + BF16 GPU:
  - `start_session ≈ 340.3 ms`
  - `append_token ≈ 29.2 ms`

从这个局部读数来看，ONNX draft 其实相当诱人，尤其是：

- startup 很便宜；
- append_token 也不差。

### 9.7 为什么 end-to-end 还是输了

关键结果如下。

对于 `model_int8.onnx` draft：

- target-only:
  - wall-clock:
    - `~1.731 s`
- speculative:
  - wall-clock:
    - `~2.404 s`
  - `target_model_calls = 29`
  - `draft_model_calls = 78`
  - `acceptance_rate ≈ 0.6727`

对于 `model_bnb4.onnx` draft：

- target-only:
  - wall-clock:
    - `~1.620 s`
- speculative:
  - wall-clock:
    - `~2.762 s`
  - `target_model_calls = 31`
  - `draft_model_calls = 81`
  - `acceptance_rate ≈ 0.5833`

而且这两条 ONNX 路径都保持了 greedy 下的 exact correctness。

所以这里最值得学的点是：

- 它们不是因为“结果错了”而失败；
- 它们是因为“虽然局部更快，但整体质量下降导致 acceptance 下降，从而 end-to-end 总账更差”而失败。

### 9.8 这次 spike 的真正收获

ONNX spike 的收获至少有四层：

1. 证明了现有 decoder 核心可以兼容 ONNX draft adapter。
2. 证明了局部更快的 draft primitive 确实可以构造出来。
3. 证明了更快的 primitive 本身并不足以保证 end-to-end 更快。
4. 进一步强化了一个关键认识：
   - speculative decoding 的收益同时取决于：
     - draft 便不便宜
     - draft 质量好不好
     - acceptance 会不会掉
     - target verify 会不会被重新抬高

所以这次 spike 最终没有进入维护主线，不是因为它“没价值”，而是因为：

- 作为工程主线，它还没有形成完整的净收益闭环。

---

## 10. 这一阶段到底解决了哪些问题

这一节非常重要，因为很多工作虽然没有直接带来 headline speedup，但它们仍然实实在在地解决了问题。

### 10.1 解决了“哪些 round-level gating 是安全的”

我们现在已经相当清楚：

- `round_single_step_after_correction`
  - correctness-safe
  - 但不是当前默认最优性能点
- `round_single_step_after_low_accept_rounds`
  - correctness-safe
  - 但在当前真实维护路径上净收益为负
- `round_single_step_logit_gap_threshold`
  - 在当前 HF `cached_batched` real-model path 上不够 correctness-safe
  - 因而被显式挡在维护主线外

这类“安全边界被画清楚”的结果，本身就非常值钱。

### 10.2 解决了“量化是不是一条现成捷径”的误区

现在我们已经有足够强的证据说：

- 在当前 native Windows HF-native 维护路径上，
  bitsandbytes 量化不是一条现成可用的低风险捷径。

同时我们也把工程约束补齐了：

- `quantization + compile` 被明确禁止

这能防止后续再把时间浪费在一个已知不可信的组合上。

### 10.3 解决了“ONNX 是否能接入现有架构”的不确定性

在做这次 spike 前，这个问题本来是开着的：

- ONNX 图能不能接上现有 `ModelSession` 抽象？
- 会不会为了 ONNX 把 speculative decoder 核心也一起重写？

现在可以明确回答：

- 可以接；
- 不需要重写核心 decoder；
- 但它暂时不是主线，因为收益闭环还没成立。

### 10.4 解决了“主线应该继续保持什么样的工程边界”

这一阶段其实进一步巩固了当前主线的边界：

- 继续 HF-native
- 继续 correctness-first
- spike 可以大胆做
- 但只有：
  - correctness 清楚
  - benchmark 可信
  - 维护收益成立
  
  的路线才配进入主线

这让项目的工程风格变得更成熟了。

---

## 11. 哪些问题只是被澄清了，但还没有真正解决

这一类问题很值得单独拿出来，因为很多性能工程的进展并不是“修掉 bug”，而是把问题边界变得更清楚。

### 11.1 speculative 仍未稳定、显著地赢过 target-only

这仍然是当前最核心的未解问题。

我们现在知道很多“不是原因”的事情：

- 不是 wrapper 税；
- 不是 benchmark 参考核选错了；
- 不是简单的 round gating 没试；
- 不是量化一定能直接救场；
- 不是随便换个 ONNX draft 就自然更快。

但这并不等于我们已经解决了“为什么 end-to-end 还是不赢”。

目前更真实的说法是：

- 我们已经把问题从模糊的“为什么慢”压缩成了几个具体、可信的候选瓶颈。

### 11.2 runtime/backend ceiling 越来越明显，但还没有彻底盖棺定论

当前很多证据都指向同一个方向：

- 在这条 HF-native 路线下，draft compiled single-token decode 已经非常接近当前 stack 的 ceiling。

但是我们还不能把这句话说成绝对真理，因为：

- 还存在一些没完全穷尽的 runtime 变体；
- 也还存在一些更底层但维护成本更高的优化方向没有继续深挖。

所以现在更准确的表述是：

- “很像 ceiling”，
- 而不是：
  - “已经被数学证明不可能更快”。

### 11.3 “更快 draft primitive” 和 “更好 acceptance” 之间的矛盾被看清了，但还没有平衡好

ONNX spike 把这个问题暴露得非常直观：

- 局部 draft primitive 更快；
- 但 acceptance 下来了；
- 最后 end-to-end 反而更差。

这说明我们后面如果继续找 draft 替代路径，必须同时盯两张表：

1. primitive latency
2. acceptance / total work

这个矛盾现在已经很清楚，但还没有找到真正好的平衡点。

---

## 12. 哪些问题还没解决，为什么没解决

### 12.1 还没解决：稳定的 wall-clock 优势

这是当前最大未解问题。

原因不是一个单点 bug，而是结构性原因叠加：

- draft forward 本体仍然贵；
- target cached-batched verify 也并不便宜；
- 任何减少 target work 的办法，都可能被 draft 侧额外开销吃回去；
- 任何让 draft 更便宜的办法，又可能影响 draft 质量和 acceptance。

这类问题本来就比“修一个逻辑 bug”困难得多。

### 12.2 还没解决：一个明显更强的新 runtime 主线

虽然我们试了量化、ONNX、各种 gating 和 runtime 形状探索，但到目前为止还没有一条替代路径可以诚实地说：

- 它既更快，
- 又同样可维护，
- 又同样 correctness 边界清晰，
- 还值得取代当前主线。

这也是为什么维护主线目前仍然保持：

- HF-native SmolLM2
- draft static cache + cudagraphs
- target dynamic cached_batched

### 12.3 还没解决：低成本又高质量的 draft 替代物

这个问题在 speculative decoding 里其实非常核心。

从这阶段的实验看：

- 更小、更便宜，不一定够好；
- 更快的后端，不一定保持 acceptance；
- 量化图，不一定保留足够 draft 质量。

所以“理想 draft”这件事，本身还没有被解决。

---

## 13. 这一阶段最重要的方法论收获

除了代码和 benchmark 结果，这一阶段其实还沉淀下来了几条很重要的方法论。

### 13.1 优化不是不停加技巧，而是不断缩小不确定性

这一阶段最有价值的工作，很多都不是直接“加速成功”，而是：

- 排掉一个很可能浪费时间的方向；
- 证明一个直觉不成立；
- 或者把一个实验路线的适用边界写清楚。

这会让后续探索更干净。

### 13.2 correctness-safe 的保守策略，也可能是性能负收益

low-accept cooldown 是这件事最典型的例子。

它说明：

- “更保守”不是免费午餐；
- 性能是双边账本；
- 你省下的某一侧工作，可能会被另一侧迅速吃回去。

### 13.3 runtime 选择比表面模型形态更重要

bitsandbytes 量化和 ONNX spike 共同指向了这个结论：

- 不要把“bit-width 更低”
- 或者“文件看起来更轻”

误当成：

- “end-to-end 一定更快”

真正决定效果的，是模型质量、kernel 路径、backend 语义、设备放置、host/device 传输和 compile 行为的共同作用。

### 13.4 工程上要敢于把“能跑”的路线排除出主线

这一阶段已经多次证明：

- “能跑”
- “局部 microbenchmark 看起来不错”
- “做起来挺酷”

都不等于：

- 值得长期维护

这是成熟工程中非常关键的判断能力。

---

## 14. 当前阶段最诚实的总结

如果尽量诚实地总结当前状态，我会这样说：

这个项目现在已经形成了一条相当成熟的研究型工程主线：

- correctness 边界比较清楚；
- benchmark 方法学比较清楚；
- draft / target 的主要 runtime 瓶颈比较清楚；
- 哪些 heuristic 安全、哪些不安全，边界也越来越清楚；
- 失败路线并没有被浪费，而是被沉淀成了工程知识。

但与此同时，我们也必须承认：

- speculative 还没有在这条维护主线上稳定、显著地赢下 target-only。

所以当前最真实的状态不是“已经完成性能目标”，而是：

- 我们已经把问题压缩到了足够具体、足够可信、足够值得继续研究的形态。

这其实是一个很好的阶段性状态，因为它说明：

- 后续继续优化时，我们不再是在黑箱里乱撞。

---

## 15. 如果你之后要系统学习，建议这样读

如果你想把这一整段开发过程真正吃透，我建议按下面这个顺序看。

### 15.1 先看三份旧复盘

1. `development_retrospective_20260321.md`
2. `development_retrospective_20260321_performance_followup.md`
3. `development_retrospective_20260322_runtime_deep_dive.md`

这样你会先明白：

- 项目是怎么从零搭起来的；
- correctness 是怎么逐步恢复的；
- runtime 热点是怎么一步步定位出来的。

### 15.2 再看当前这份文档

当前这份文档的作用，不是替代前三份，而是承接它们，回答：

- 当热点已经被定位到比较深之后，我们又做了哪些系统性实验；
- 这些实验如何改变了工程判断。

### 15.3 然后回看这些研究笔记

- `performance_profiling_notes.md`
- `findings.md`
- `kv_cache_notes.md`
- `self_speculative_early_exit_notes.md`
- `data_driven_cost_model_notes.md`

其中最值得重点看的：

- `performance_profiling_notes.md`
  - 它更像原始实验日志
- `findings.md`
  - 它更像压缩后的研究结论仓库

### 15.4 最后结合 artifact 看

这阶段最值得对照看的 artifact 包括：

- `outputs/analysis/round_trace_summary_latest.json`
- `outputs/analysis/low_accept_compare_20260322_084815.json`
- `outputs/analysis/quantization_probe_latest.json`
- `outputs/analysis/quantization_compare_20260322_085258.json`
- `outputs/analyses/draft_cudagraphs_thin_vs_generic_probe_20260322_072218.json`
- `outputs/analyses/logit_gap_threshold_sweep_interleaved_20260322_072506.json`
- `outputs/benchmarks/round_gating_sanity_20260322_075149.json`
- `outputs/benchmarks/round_gating_sanity_postfix_20260322_075448.json`

如果你是学习导向，建议每看一个 artifact 都问自己三个问题：

1. 这个实验试图回答什么问题？
2. 它为什么足以支持那个结论？
3. 这个结论后来改变了哪一个工程决策？

---

## 16. 一句话结论

如果把这第四份续篇压缩成一句话，那么就是：

在把 HF-native 维护主线推进到较深 runtime 层之后，我们继续用 round gating、draft runtime shaping、bitsandbytes 量化和 ONNX draft spike 这些系统性实验去缩小不确定性；结果证明，当前真正困难的不是“还没想到更多花哨技巧”，而是如何在 draft 成本、target verify 成本、draft 质量和维护复杂度之间找到一个真正能赢下 end-to-end wall-clock 的平衡点，而这个平衡点到目前为止还没有被找到。
