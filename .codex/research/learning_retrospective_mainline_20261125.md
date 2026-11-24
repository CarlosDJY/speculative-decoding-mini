# Speculative Decoding Mini 学习向复盘：从"跑通"到"真正加速"

日期：2026-11-25
范围：2026-03-21 项目开始 → 2026-11-24 CUDA Graph 主线落地（commit `e0dcb76`，分支 `cuda-graph-decode`）

## 0. 这份文档怎么读

这不是完整的开发流水账。完整过程在 `.codex/research/` 下的各篇复盘和 `findings.md` 里。

这里只保留两类内容：

- **有效的主线**：最终留在代码里、并且确实改变了结果的工作。
- **少量副线**：结果是负的，但能解释"为什么不行"的实验。

controller / learned selector / loss 调参那一大段（3/22 晚 – 3/24）基本删掉了，只在第 6 节用一段话说明为什么它学不到太多东西。

建议阅读顺序：

1. 第 1 节的成本模型，后面所有内容都建立在它上面；
2. 第 2–4 节三条主线：正确性、减少多余 forward、runtime；
3. 第 5 节评测方法；
4. 第 6 节副线和第 7 节总结。

---

## 1. 先懂这一条：speculative 能不能赢，取决于成本比

### 1.1 一个够用的成本模型

记号：

- `c_d`：draft 走一步（单 token decode）的耗时
- `c_t`：target 走一步的耗时。target 一次验证 γ+1 个 token，耗时和走一步几乎一样，因为这时 target 也是"调度受限"而不是"算力受限"（见 4.1）
- `c = c_d / c_t`：成本比
- `α`：每个 draft token 被接受的概率（理想化，假设各位置独立）

一轮 speculative 的耗时约为 `γ·c_d + c_t`，期望产出 `E = (1 − α^(γ+1)) / (1 − α)` 个 token。所以理想加速比为：

```
speedup ≈ E / (γ·c + 1)
```

用本项目的数字代进去，α 取 0.8：

| 场景 | c | γ=2 时 E=2.44 | γ=4 时 E=3.36 |
|---|---|---|---|
| draft 普通执行，29.7 ms / 19.8 ms | **1.50** | 2.44 / 4.0 = **0.61×** | 3.36 / 7.0 = **0.48×** |
| draft 和 target 都用 CUDA Graph，3.7 ms / 9.4 ms | **0.39** | 2.44 / 1.79 = **1.36×** | 3.36 / 2.57 = **1.31×** |

c > 1 时，即使 α = 1（全部接受），γ=2 也只能得到 3 / (2·1.5 + 1) = 0.75×。**在这种成本结构下，任何接受率、任何 γ、任何 controller 都赢不了。**

实测的最终结果是 γ=4 时 1.21×，比理想值低，差在 bf16 平局修补、prefill、fork 和 Python 开销上，见 4.6。

### 1.2 这条教训的分量

3/22 的 profiling 笔记里，这两个数字其实已经并排写出过：

> steady-state compiled draft single-token append: about 24 - 25 ms
> target-only exact/full-forward next-token logits: about 16 - 17.5 ms
> （`performance_profiling_notes.md` 第 1491–1496 行）

但当时的解读是"draft 固定成本高，已经到 runtime 上限"，没有把两者相除，也就没意识到 c ≈ 1.5 时这个方向**理论上不可能加速**。之后两天的 controller 工作，都是在一个上限 < 1 的空间里调参。

> **可迁移的习惯**：做任何"用小模型给大模型打草稿"的方案之前，先测 `c_d` 和 `c_t`，算出理想加速比的上限。上限 < 1，就先去降 c，而不是调策略。

---

## 2. 主线一：正确性（greedy 必须与 target-only 逐 token 一致）

### 2.1 Session 抽象：fork / append / rewind

第一版没有 KV cache，每步都对完整前缀做 forward：speculative 31.3 s，target-only 17.9 s。

引入 `ModelSession` 抽象后，变成 13.1 s 对 4.2 s（0.32×）。这个抽象一直沿用到最后：

- `fork()`：复制一份 session，给 draft 往前试探用；
- `append_token` / `append_tokens`：追加 1 个或多个 token；
- `rewind(prefix_length)`：拒绝后回退到被接受的前缀。

学到的点：**speculative decoding 的本质是对 KV cache 做"分支 → 验证 → 回退"。** 这三种操作的语义和代价直接决定了实现形态。后面每次换 cache 实现（Dynamic → Static → CUDA Graph 工作区），都要重新回答"fork 多贵、能不能 rewind"。

### 2.2 先 probe cache 语义，再写 decoder

Qwen3.5 在 transformers 5.3 下的 cache 没有 `crop()`，不能先批量验证再回退。cache 对齐 probe 显示：多 token 追加的 argmax 匹配率为 0，最大误差 12.16。最后换成了 SmolLM2，它的多 token 追加和完整 forward 完全对齐。

当时做的 `probe-cache-config` 工具是这条线上最值得复用的东西。它对比四件事：

1. 只算前缀 vs 完整 forward 中同一位置的 logits；
2. 单 token cached append vs 完整 forward；
3. 多 token cached append vs 完整 forward；
4. 每个位置的 argmax 是否一致。

今晚接入 CUDA Graph 后，也是先用这个 probe 在真实权重上确认"误差和普通执行同量级、argmax 全对"，才去跑 benchmark。

> **可迁移的习惯**：换任何 cache / kernel / runtime 之前，先跑一个"与无 cache 完整 forward 对比"的 probe。

### 2.3 一次典型的误诊：kernel 不一致 vs 算法规则错

SmolLM2 批量验证接入后，target 调用从 64 降到 38，但输出和 target-only 不一致。

- **第一次诊断**：基线 kernel 不一样（target-only 用逐 token 追加，speculative 用批量验证）。于是把基线换成 `exact_full_forward`。**结果仍然不一致**，说明诊断不完整。
- **真正的原因**：在第 44 个 token、第 11 轮定位到。greedy 模式仍沿用了采样版的拒绝修正规则：从残差分布 `max(0, p − q)` 里取 argmax。实现里的 p、q 是由 logits 得到的分布而不是 one-hot，这时 `argmax(max(0,p−q))` 可以不等于 `argmax(p)`。correction 给出 6330，target-only 给出 5972。
- **修法**：greedy 单独走确定性的验证和修正。draft token 等于 target 的 argmax 才接受，拒绝时直接输出 target 的 argmax。

学到的点：

- 采样版 speculative 的修正规则保证的是**分布**一致；greedy 要的是**确定性的 argmax 一致**。这是两套不同的正确性定义，不能共用一条代码路径。
- 定位不一致时，要找到**第一个分叉的 token**，把那一轮的 accept/reject 细节打出来，而不是凭现象猜根因。

### 2.4 bf16 下"逐 token 一致"的真实代价

修好规则之后，还剩一类不一致：bf16 下不同 kernel（逐 token 追加、批量追加、完整 forward）算出的 logits 有微小差异。当 top1 和 top2 几乎相等时，argmax 会翻转。

项目为此加了两层修补：

1. 每轮提交后从完整前缀重建 target session（后来改成延迟 target token 的方式，见 3.2）；
2. `refresh_live_target_extra_logits`：当 top1–top2 的 logit 差 ≤ 0.125 时，重新算两次前缀来裁决。在 10 个 prompt 的测试集上，正确性从 6/10 提到 8/10。

这些修补都有真实成本。今晚两边都用 CUDA Graph 时，平局修补一度占 speculative 总耗时的 **35%**（819 ms 里占 288 ms）。做了分桶 prefill 后降到 140 ms。

学到的点：

- "与基线 bit-exact" 在 bf16 下不是免费的。要么接受分布级的正确性，要么为逐 token 一致付出额外的 forward。
- **基线本身也有 kernel 选择**。今晚的数据里，`incremental_cached` 基线和 `exact_full_forward` 基线自己就不一致，而 speculative 与后者一致。所以报告正确性时，要同时对照多个参考 kernel（现在的 `correctness.by_reference_kernel` 就是这么做的）。

---

## 3. 主线二：先数 forward 次数，再谈优化

这一阶段的方法是：先加 profiling，把墙钟拆成每个函数的调用次数和耗时，再逐项砍掉"实现税"。下面四项都是有效且留在主线里的。

| 优化 | 改了什么 | 结果 |
|---|---|---|
| 拒绝后不再重放 draft | rewind proposal session，复用它已有的 cache，只追加 correction token | draft 调用 93 → 80；拒绝恢复耗时 905 → 355 ms |
| 延迟 target token | 最后一个已提交的 target token 不在本轮单独追加，下一轮并入批量验证 | target 调用 32 → 17；`start_session` 重建基本退出热点 |
| 全部接受后的批量补齐 | 最后一个 proposal token 延迟追加；全部接受后的 catch-up 改为一次批量追加 | draft 调用 74 → 49；`append_token` 66 → 24 次 |
| `logits_to_keep` | 批量验证时只算需要的那几行 logits | target 一次 forward 29.6 → 23.5 ms |

学到的点：

- 第一份 profile 就显示 95% 的时间在 `forward_causal_lm` 里。**speculative 慢的直接原因是 forward 次数更多**，不是 sampling、trace 这些 Python 外围。
- 每次 forward 都要问一句"这次算的东西之前是不是已经算过？"。rewind 复用、延迟追加、批量补齐，本质都是在消除重复计算。
- 但这些优化只能消除浪费，**改变不了 c**（见第 1 节）。这是为什么做完它们之后仍然没赢。

---

## 4. 主线三：runtime，真正的瓶颈

### 4.1 诊断：小 batch decode 受 CPU 调度限制

今晚用随机权重、SmolLM2 的真实结构参数做了三个探针。权重数值不影响耗时，所以不需要下载模型。

**探针 1：耗时随层数线性增长**

逐层裁剪后线性拟合：

| 模型 | 固定开销 | 每层开销 | 完整一步 |
|---|---|---|---|
| 135M（30 层，宽 576） | 0.92 ms | 0.97 ms | 29.7 ms |
| 1.7B（24 层，宽 2048） | 0.78 ms | 0.79 ms | 19.8 ms |

模型宽 3.5 倍、参数多 12 倍，每层耗时却几乎一样。**耗时由层数决定，与参数量无关。**

**探针 2：耗时花在发 kernel 上，不在 GPU 计算上**

在 forward 返回、还没等 GPU 算完时就计时，已经占了总时间的 93–99%。也就是说，时间主要花在 CPU 把 kernel 一个个发给 GPU 上。

**探针 3：batch 从 1 加到 16，耗时不变**

draft 30.1 ms 对 29.7 ms。说明 GPU 算力远没用满。

结论：在 Windows + HF eager 下，batch=1 的 decode **受 CPU 调度限制（launch-bound）**。135M 更深（30 层对 24 层），所以反而更慢。

> **可迁移的诊断套路**：
> 1. 改变层数，做线性拟合，分出固定开销和每层开销；
> 2. 对比"只发 kernel 的时间"和"等 GPU 算完的时间"；
> 3. 改变 batch，看耗时会不会涨。
>
> 三项一起看，就能判断是调度受限、显存带宽受限还是算力受限。

### 4.2 为什么原来的 `torch.compile(backend="cudagraphs")` 没起作用

项目一直认为 cudagraphs 是"最好的编译后端"：draft 从约 45 ms 降到约 25 ms。剩下的 25 ms 被当成上限。

但真正的 CUDA Graph 应该把调度开销几乎全部消掉。今晚手动录制一次 draft decode，重放只要 **3.5 ms**。所以 25 ms 说明 graph 基本没生效。用 Dynamo 计数器查出两个原因：

1. **`cudagraph_recorded_non_static_inputs = 670`**：StaticCache 的 KV 张量被当成"非静态输入"，每次都要搬运；
2. **graph break**：`@profiled` 装饰器里的 `ContextVar.get` 打断了图。

其实当时手里就有一个矛盾的读数没被拿来对照：shadow eager 估算出的 draft decoder 层耗时，平均每次只有约 1.3 ms（`performance_profiling_notes.md` 第 2972–2975 行），远小于 25 ms 的总耗时。

> **教训**：
> - "开了某个优化"不等于"优化生效了"。看 Dynamo 计数器（`torch._dynamo.utils.counters`）和 `TORCH_LOGS=graph_breaks,recompiles,perf_hints`。
> - 更重要的是，**把实测值和理论下限放在一起看**。手动录一次 graph 只要几十行代码，它给出的下限能立刻判断"25 ms 是不是真的上限"。

### 4.3 一个默认值吃掉的性能：`max_cache_len`

配置里没写 `max_cache_len`，StaticCache 默认取 `max_position_embeddings = 8192`。每一步 decode 都要对 8192 个位置做 attention，其中绝大部分被 mask 掉。

| draft 单步 | max_cache_len=8192 | max_cache_len=512 |
|---|---|---|
| 普通执行（static） | 36.9 ms | 27.7 ms |
| `torch.compile` cudagraphs | 29.4 ms | 11.2 ms |
| 手动 CUDA Graph | 20.9 ms | **3.7 ms** |

target 在 8192 下每次 fork 还要分配约 1.6 GB 显存。项目从开始到 3/24，`max_cache_len` 只作为配置字段出现在清单里，从未讨论过取值。

> **教训**：static / 预分配类的结构，容量就是计算量。默认值要按实际用量（prompt + max_new_tokens + γ + 余量）来设。

### 4.4 修法：固定地址工作区 + 前缀交换

CUDA Graph 的硬约束是：**录制时用到的张量地址，重放时必须完全一样。** 而 speculative decoding 一直在 fork 出新 session，每个 session 都有自己的 cache。

最终设计（`src/specdec/adapters/hf.py` 中的 `_CudaGraphDecodeRunner`）：

- 每个模型一块固定地址的 KV 工作区，形状为 `[层数, 2, batch, kv 头数, max_cache_len, head_dim]`。StaticCache 每一层的 keys / values 都是它的视图。
- 按 token 数分别懒录制 graph，所有 graph 都绑定这块工作区。
- 每个 session 持有自己的状态（有效长度，以及不在工作区时的备份 buffer）。**只有活跃 session 切换时才交换，而且只拷贝有效前缀。** 实测交换开销约 0.05–0.08 ms。
- **rewind 变得几乎免费**：有效长度之后的位置会被 static cache 的 causal mask 屏蔽，回退只要把写入位置往回挪。
- 录制时的预热写入落在 cache 尾部，事后用备份恢复，不污染当前 session。

3/22 其实做过一个手写 runner，结果 speculative 5.65 s，比 compile 路径还慢，于是被撤掉了。它的状态表按 `past_key_values` 对象做 key（`performance_profiling_notes.md` 第 1392–1460 行）。

**推测（未验证）**：每轮 fork 都会产生新的 cache 对象，导致它每轮重新录制；再加上 8192 的 cache 长度，这两点很可能是它当时失败的原因。今晚的设计恰好绕开了这两点。

> **教训**：一个想法第一次失败，要分清"想法不行"还是"实现方式不行"。当时的结论"手写 graph 也解决不了上限"，其实是把实现问题当成了方向问题。

### 4.5 分桶 prefill：用末尾补齐把变长输入塞进固定 graph

prefill 和平局修补里的重新 prefill 长度不固定，原本只能走普通执行，每次约 28 ms。

做法：把长度补齐到最小能装下的桶（16/32/64/128/256），用该桶的 graph 执行。这在数学上是精确的，原因有两点：

- causal attention 下，真实 token 看不到它后面补的 token；
- 补齐位置写入的 KV 在有效长度之后，会被 mask 掉，之后也会被覆盖。

效果：每次 `start_session` 从 28 ms 降到约 9 ms；平局修补从 288 ms 降到 140 ms。另外加了容量保护：起始位置加桶长度超出 cache 容量时，退回普通执行。

### 4.6 最终数字（真实 SmolLM2-135M → 1.7B，64 个新 token，单 prompt）

两边都用 CUDA Graph，target-only 也在同一个 graph session 上计时：

| γ | 耗时 | 加速比 | target 调用次数 | 接受率 |
|---|---|---|---|---|
| target-only | 0.618 s | 1.00× | 64 | – |
| 2 | 0.593 s | 1.04× | 38 | 0.82 |
| 3 | 0.583 s | 1.06× | 33 | 0.73 |
| **4** | **0.510 s** | **1.21×** | 23 | 0.77 |
| 5 | 0.564 s | 1.10× | 23 | 0.62 |
| 6 | 0.624 s | 0.99× | 25 | 0.57 |

所有 γ 下，输出都与 `exact_full_forward` 逐 token 一致。γ 再大，接受率掉得太快，draft 的成本就把收益吃掉了。这正是第 1 节公式里 E 和 γ·c 的此消彼长。

---

## 5. 主线四：评测方法学

这条线没有直接让代码变快，但多次阻止了错误结论。

### 5.1 测量本身就是工程

| 问题 | 后果 | 后来的做法 |
|---|---|---|
| target-only 和 speculative 分开加载模型、分开测 | allocator、kernel 预热、GPU 温度都不同 | 单进程共享模型，交错执行各 scenario |
| 两个测试意外并行跑在同一张 GPU 上 | 数字被污染 | 明确标注为废弃 artifact，不再引用 |
| 通过 CLI 可执行文件计时 | 手写 runner 的耗时明显失真 | 进程内直接调用 benchmark 函数 |
| 只看均值 | 一次异常就能造出"1.05× 胜利" | 记录 median、MAD、paired delta |
| 只测单个 prompt | 10 个 prompt 上的 1.12× 在 24 个 prompt 上消失 | 用 prompt-set 对比（今晚的结果仍是单 prompt，见第 7 节） |

### 5.2 基线要和被测对象用同一种 runtime

今晚的一个反例：只给 draft 接上 CUDA Graph 时，测得 **1.76×**。但当时 target-only 还在用普通执行的 `exact_full_forward`，每步对完整前缀做 forward。

公平对比之后：

| 配置 | target-only | speculative | 加速比 |
|---|---|---|---|
| 两边 target 都用普通执行（incremental） | 1.942 s | 1.150 s | 1.69× |
| 两边 target 都用 CUDA Graph | **0.635 s** | 0.761 s | **0.83×**（分桶前） |

target-only 单独用上 CUDA Graph 就快了 3 倍，**这一项比 speculative 本身的收益还大**。

> **教训**：
> - 加速比的分母必须是"同等努力优化过的基线"。
> - 所以加了 `decode.target_only_reference_kernel` 选项：计时用哪个基线可以显式选择，正确性则始终同时对照两个参考 kernel。

---

## 6. 少量副线：有学习价值的负结果

### 6.1 裁层：draft 变便宜了，但接受率塌了

直接截断 draft 的 decoder 层，不做蒸馏：

| draft | 接受率 | speculative | target-only |
|---|---|---|---|
| 完整 30 层 | 0.816 | 1.730 s | 1.536 s |
| 前 24 层 | 0.28 | 2.547 s | |
| 前 8 层 | 0.016 | 2.227 s | |

学到的点：c 和 α 是耦合的。降低 draft 成本的手段，必须同时保住接受率。直接截层会破坏模型的输出分布；要走这条路，需要蒸馏或 early-exit 训练（`self_speculative_early_exit_notes.md` 里有规划，没有实施）。

### 6.2 量化和 ONNX 为什么没用

- bitsandbytes 8bit：speculative 约 7.97 s，比原来慢得多。compile 和量化同时开时还会出现 `skipping cudagraphs due to multiple devices`。
- ONNX int8（CPU）：单步 24.8 ms，HF bf16 GPU 是 29.2 ms。端到端 2.40 s，target-only 1.73 s（接受率 0.67）。

学到的点：结合 4.1 的诊断就很好理解。**瓶颈是 kernel 调度次数，不是计算量或权重大小。** 量化减少的是计算量和显存带宽，对调度受限的场景帮助很小；它引入的额外反量化 kernel 还可能让情况更糟（这是推测，没有逐 kernel 验证）。**先判断瓶颈类型，再选优化手段。**

### 6.3 平台边界：Windows 上的 inductor

`torch.compile(backend="inductor")` 在原生 Windows 上报 `TritonMissing`，因为没有对应的 triton wheel，官方 Triton 只支持 Linux。这是确定的平台边界，确认之后就不该再投入。

手动 CUDA Graph 不依赖 Triton，所以在 Windows 上也能用。这也是最后选它的原因之一。

### 6.4 为什么 controller 调参这一段基本删掉

3/22 晚到 3/24 试过：cost-model controller、calibration、quality 信号、guardrail、learned binary / total-length、runtime-aligned / wall-clock-aligned 目标、cost-sensitive / hybrid loss、round-start gate。

修完正确性、扩到 24 个 prompt 之后，**没有任何一个变体快过 target-only**。最好的是 1.964 s 对 1.649 s。

原因就是第 1 节：c > 1 时，speculative 的理论上限低于 1。controller 只能决定"每轮推测几个 token"，改变不了成本结构。所以这些实验的结论大多是这类成本结构下的特例，换了 runtime 之后需要重新校准，迁移价值不大。

唯一值得记住的一条，是一个通用的数据问题：去掉 round-start gate 之前，训练标签是 `{1:1328, 2:3}`，几乎全部是"停止"。模型因此学成恒输出"停止"，验证准确率 1.0、实际收益为 0。

> **学到的点**：先看标签分布，再看准确率。

---

## 7. 总结

### 7.1 按重要性排序的六条教训

1. **先算成本比 c，再做算法**。c 决定加速上限，策略只能在上限以内优化。
2. **用理论下限检验"上限"**。25 ms 一直被当成上限，手动录一次 graph 就能看出它不是。
3. **先判断瓶颈类型**（调度 / 带宽 / 算力），再选手段。否则会去做量化这种不对症的优化。
4. **配置默认值会悄悄吃掉性能**（`max_cache_len`）。
5. **基线要同等优化，正确性要对照多个参考 kernel。** 加速比和正确性两个结论都依赖基线选择。
6. **找第一个分叉点，而不是猜根因**。正确性问题的两次误诊，都是靠逐轮追踪才纠正的。

### 7.2 现在的状态和局限

- 主线：手动 CUDA Graph（draft + target）+ session 前缀交换 + 分桶 prefill。在单 prompt 上，γ=4 时 1.21×，输出逐 token 一致。
- 局限：
  - 只测了单 prompt、64 个 token，还需要在 24 个 prompt 的测试集上复测；
  - 测试用的是 transformers 4.57，项目原来用 5.3；
  - controller 的参数（例如 `draft_append_ms ≈ 27`、`target_verify_ms ≈ 18–26`）都是按旧成本校准的，已经失效；
  - 平局修补仍占约 23% 的耗时。

### 7.3 如果继续，优先级建议

1. 在 prompt-set 上复测新主线，确认 1.2× 不是单 prompt 的偶然结果；
2. 重新评估平局修补：接受分布级正确性，还是继续为 bf16 逐 token 一致付费；
3. 换一对 c 更小的模型：draft 要浅（层数少），而不只是参数少；target 要大到真正吃满 GPU 算力；
4. 最后才是按新成本重新校准 controller。

---

## 附录：关键文件和 artifact

| 内容 | 位置 |
|---|---|
| CUDA Graph runner、session 交换、分桶 prefill | `src/specdec/adapters/hf.py`（`_CudaGraphDecodeRunner`、`_GraphKVState`） |
| 配置项 `cuda_graph_decode` / `cuda_graph_max_tokens` / `cuda_graph_prefill_buckets` | `src/specdec/config.py` |
| 基线选择 `target_only_reference_kernel` | `src/specdec/config.py`、`src/specdec/autoregressive.py` |
| 回归测试 | `tests/test_cuda_graph_decode.py` |
| 示例配置 | `configs/smollm2_pair_cuda_graph_draft.example.yaml` |
| 正确性主线原始记录 | `.codex/research/development_retrospective_20260321.md`、`.codex/logs/kv_cache_progress.md` |
| 减少 forward 的原始记录 | `.codex/research/development_retrospective_20260321_performance_followup.md` |
| runtime 深挖原始记录 | `.codex/research/performance_profiling_notes.md`（cudagraphs 第 1158–1297 行，手写 runner 第 1392–1460 行，draft/target 对比第 1491–1496 行） |
| bf16 平局修补 | `.codex/research/prompt_set_mismatch_root_cause_20260323.md`、`.codex/research/live_target_extra_refresh_followup_20260323.md` |
| 今晚的 benchmark | `outputs/benchmarks/benchmark_20261124_*.json`、`benchmark_gamma_sweep_20261124_235352_555367.json`（`outputs/` 在 .gitignore 中，不入库） |
