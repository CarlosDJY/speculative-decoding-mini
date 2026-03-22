# Speculative Decoding Mini 开发复盘

## 1. 文档目的

这份文档的目标不是简单列一个改动清单，而是尽量完整地回答下面几个问题：

1. 这个项目一开始想解决什么问题。
2. 我们按什么工程原则推进。
3. 每一阶段具体做了什么，为什么这么做。
4. 过程中遇到了哪些问题。
5. 哪些问题已经解决，怎么解决的。
6. 哪些问题还没有解决，为什么还没解决。
7. 如果之后重新阅读这个项目，应该按什么顺序学习。

如果你后面要继续扩展这个仓库，这份文档可以作为“从零复盘整条开发链路”的入口。

---

## 2. 项目目标与开发约束

### 2.1 核心目标

我们要做的不是一个一次性脚本，而是一个“可维护、可测试、可扩展”的 Speculative Decoding Mini 实现。这里的“Mini”不是说随便写，而是指：

- 先把标准 speculative decoding 的核心算法闭环跑通。
- 先追求 correctness 和工程可读性。
- 再逐步接入真实模型、KV cache、benchmark 和后续性能优化。

### 2.2 用户明确提出的约束

用户在一开始就给了几条非常重要的工程要求：

- 优先考虑软件工程质量，后续开发要顺滑。
- 计划和过程记录要放到 `.codex/` 目录里。
- Python 环境必须使用 `conda` 创建。
- 必须使用 CUDA 版 PyTorch，不使用 CPU-only 版本。
- 后续真实模型方向会优先考虑 Qwen。
- 可以使用 subagent，但不是必须。

这些要求直接决定了我们后续的实现方式。比如：

- 我们没有直接写成一个巨型 notebook 或一次性脚本。
- 我们把规划、发现、进度、KV cache 试验记录都沉淀到了 `.codex/`。
- 我们没有把 `torch` 当作普通 pip 依赖交给 `pip install -e .` 自动解决，而是专门把 CUDA PyTorch 当作环境建设的一部分来处理。

### 2.3 开发上的总体策略

整个项目遵循了一个很清楚的节奏：

1. 先做算法最小正确实现。
2. 再做工程骨架和测试。
3. 再接入真实 Hugging Face 模型。
4. 再做 benchmark。
5. 再做 KV cache。
6. 再处理“cache 语义”和“benchmark 参考面”带来的复杂问题。
7. 最后把 greedy 路径做成 deterministic 版本，恢复 exact correctness。

这个顺序不是偶然的。它的好处是：每一步都尽量只增加一层复杂度，出问题时更容易定位。

---

## 3. 当前项目的状态快照

截至目前，仓库已经具备下面这些能力：

- 一个可运行的 speculative decoding 核心实现。
- 一个 `toy` 后端用于算法正确性验证。
- 一个 Hugging Face 后端用于真实模型实验。
- 一个配置驱动的 CLI。
- 一个 benchmark 模块。
- 一个 cache probe 工具，用于检查“带 cache 的追加 forward”和“full forward”是否对齐。
- 一条可工作的 SmolLM2 `cached_batched + deterministic greedy` 验证路径。

当前关键文件如下：

- `src/specdec/decoder.py`
- `src/specdec/autoregressive.py`
- `src/specdec/adapters/base.py`
- `src/specdec/adapters/toy.py`
- `src/specdec/adapters/hf.py`
- `src/specdec/sampling.py`
- `src/specdec/benchmarking.py`
- `src/specdec/probing.py`
- `src/specdec/cli.py`
- `configs/qwen_pair.example.yaml`
- `configs/smollm2_pair.example.yaml`

当前最新、最重要的一条 benchmark 产物是：

- `outputs/benchmarks/benchmark_20260321_174354.json`

它对应的结论是：

- target-only 基线已经切到 `exact_full_forward`。
- SmolLM2 的 speculative 路径已经恢复和 target-only 的 exact correctness。
- `speculative_target_calls` 从 `64` 压到了 `32`。
- 但是 wall-clock 仍然慢于 target-only。

这意味着：我们已经把“正确性问题”和“target 调用压不下去的问题”拆开并分别推进了，但“最终性能没有更快”这个大问题还没有真正解决。

---

## 4. 第一阶段：规划、研究与工程骨架搭建

### 4.1 我们做了什么

在正式写代码前，我们先做了几件看起来“慢”，但实际上很关键的事：

- 读取 `planning-with-files` 的工作方式。
- 在项目里创建 `.codex/plans`、`.codex/research`、`.codex/logs`。
- 创建并持续更新下面这些文件：
  - `.codex/plans/task_plan.md`
  - `.codex/research/findings.md`
  - `.codex/logs/progress.md`
  - `.codex/research/speculative_decoding_tech_notes.md`
  - `.codex/research/implementation_decisions.md`

### 4.2 为什么这么做

这是为了避免一个常见问题：上下文只存在对话里，随着开发轮次增多，很快就会丢失。

把计划、发现和进度写进 `.codex/` 有几个好处：

- 每次回来都能快速恢复上下文。
- 后面遇到“为什么之前这么设计”的问题时，有可追溯记录。
- 当某个假设被证伪时，可以明确地记录“旧结论为什么不再成立”。

### 4.3 这个阶段的结果

这个阶段的结果不是代码，而是“开发的轨道”：

- 我们明确了项目不是做演示脚本，而是做长期可维护实现。
- 我们明确了最小支持范围：
  - `batch_size = 1`
  - 固定 `gamma`
  - 同 tokenizer / 同 vocab 假设
  - 支持 `greedy`
  - 支持 `multinomial + temperature`
- 我们明确了工程骨架应该按模块划分，而不是把逻辑揉在一个文件里。

---

## 5. 第二阶段：最小算法实现与模块边界设计

### 5.1 模块划分

项目最终采用了下面这套结构：

- `adapters`
- `sampling`
- `decoder`
- `metrics`
- `autoregressive`
- `cli`

这个划分的核心考虑是：把“模型怎么跑”和“算法怎么决策”分开。

### 5.2 具体是怎么做的

#### `sampling.py`

这里统一管理采样行为。最关键的设计是：

- `greedy` 和 `multinomial` 都先转成“最终采样分布”。
- 不直接在 decoder 里写死 `argmax` 或 `multinomial`。

这样做的好处是：

- acceptance / correction 都能围绕“分布”来写。
- 算法逻辑更统一。

#### `decoder.py`

这里实现 speculative decoding 主流程。主循环包含几个标准步骤：

1. draft propose `gamma` 个 token。
2. target verify。
3. 每个 proposal 逐步判断 accept / reject。
4. reject 时走 correction。
5. 如果本轮全 accept，则再让 target 额外发一个 token。

#### `autoregressive.py`

这里实现 target-only 基线，用来和 speculative 路径对比。

这个文件在后续非常重要，因为很多 benchmark 的“参考面到底对不对”，最后都要回到这里。

#### `adapters`

这里定义统一的模型接口。

我们先做了两个 adapter：

- `BigramModelAdapter`
- `HFModelAdapter`

第一个用于教学和单测，第二个用于真实模型。

### 5.3 为什么先做 toy adapter

这是整个项目里非常对的一步。

如果一开始就直接上真实大模型，你会遇到：

- tokenizer 问题
- device / dtype 问题
- cache 语义问题
- 模型家族差异
- 下载、环境、内存占用问题

这样算法本身的 bug 和工程环境问题会混在一起，几乎无法定位。

用 `BigramModelAdapter` 的好处是：

- 你能精准控制分布。
- 你知道 target 应该输出什么。
- 你可以验证 acceptance / correction 的核心逻辑。

### 5.4 这一阶段解决了什么

已解决：

- speculative decoding 的最小算法闭环。
- 统一采样接口。
- toy 环境下的 correctness 验证路径。
- tokenizer mismatch guard。

未解决：

- 真实模型推理效率。
- KV cache。
- real-model benchmark 的真实性能问题。

这些没解决不是因为忽略，而是因为当时故意不提前进入复杂区。

---

## 6. 第三阶段：环境建设与真实模型接入

### 6.1 环境是怎么搭的

用户明确要求使用 `conda` 和 CUDA PyTorch，所以我们没有走默认 pip-only 路线，而是：

1. 创建 `specdec` conda 环境。
2. 安装 CUDA 版 PyTorch。
3. 安装项目依赖。
4. 验证 GPU 可见。

环境相关文件包括：

- `environment.yml`
- `scripts/create_env.ps1`

### 6.2 遇到的第一个环境问题：user-site 污染

问题现象：

- 在新 conda 环境里安装/运行时，触发了 `numpy dist-info` 相关错误。

根因：

- 新环境被用户级 `site-packages` 污染。

解决方式：

- 设置 `PYTHONNOUSERSITE=1`。

这个问题已经解决，而且它是一个典型例子：不是项目代码错，而是环境隔离不完整。

### 6.3 为什么没有一开始就用 vLLM 或 SGLang

用户在中途给过两个方向：

- `vLLM`
- `SGLang`

还给出了 GGUF、ModelScope 和 Qwen 的信息。

我们最后的判断是：

- 对于“自己实现 speculative decoding 算法核心”这件事，优先应该使用 `transformers` / `torch` 风格接口。
- 因为我们需要访问逐步分布、acceptance/correction 逻辑，而不仅仅是一个 serving API。
- `vLLM` 更适合后续 serving 和真实部署。
- 在 Windows 上原生跑 vLLM 也不是第一选择，WSL / Linux 更稳。

所以这里做了一个明确分层：

- 算法实验层：`transformers`
- 后续服务层：`vLLM`

这是一个很重要的工程决策，因为它避免了“为了部署方便，牺牲算法可控性”。

### 6.4 真实模型为什么先选 Qwen 0.8B + 2B

用户一开始提过：

- `0.8B + 4B`

后面又给了更现实的选择：

- `Qwen/Qwen3.5-0.8B-Base`
- `Qwen/Qwen3.5-2B-Base`
- 可选 `4B`

最终先选 `0.8B-Base + 2B-Base`，原因是：

- `Base` checkpoint 更适合 raw next-token decoding。
- 在 16GB GPU 上双模型同进程加载更稳。
- `4B` 可以保留成后续实验，而不应该成为第一条真实模型验证路径。

### 6.5 真实模型接入做了什么

为了把真实模型接进来，我们增加了：

- `HFModelAdapter`
- YAML 配置加载
- `run-config` CLI
- 示例配置 `configs/qwen_pair.example.yaml`

这样后续不需要每次手写很长的命令，而是用配置驱动。

### 6.6 这个阶段解决了什么

已解决：

- conda + CUDA PyTorch 环境落地。
- Hugging Face 真实模型接入。
- 配置驱动的 real-model 运行入口。
- 第一次真实 speculative run 成功跑通。

未解决：

- 真实模型性能还不理想。
- benchmark 还没有系统化。
- cache 还没加进去。

---

## 7. 第四阶段：第一版真实 benchmark 与“为什么没有加速”

### 7.1 我们做了什么

接入真实模型后，我们加了 benchmark 模块：

- `src/specdec/benchmarking.py`
- `benchmark-config` CLI

第一版 benchmark 产物是：

- `outputs/benchmarks/benchmark_20260321_045435.json`

### 7.2 结果是什么

在这版 benchmark 里：

- speculative 确实减少了 target 调用次数。
- 但 wall-clock 反而更慢。

这说明：

- “算法上减少 target 调用”不等于“系统层面更快”。

### 7.3 为什么会这样

当时的主要原因是：

- draft 端还是大量完整 forward。
- 没有 KV cache。
- target 端也没有真正压低验证成本。
- Qwen 当前路径缺少更激进的高性能 backend 加成。

### 7.4 这个阶段的学习点

这是一个很关键的工程学习点：

- 不要把“target calls 下降”直接等同于“速度变快”。
- benchmark 必须同时看：
  - wall time
  - throughput
  - target calls
  - draft calls
  - GPU memory

---

## 8. 第五阶段：Session 抽象与 KV cache 重构

### 8.1 为什么要重构

没有 KV cache 时，每一步都在重复算整个前缀，这在真实模型上代价很高。

所以我们引入了 session 抽象，把“模型运行状态”显式化。

### 8.2 具体怎么做的

我们新增了 `ModelSession` 抽象，大致包含：

- `prefix_token_ids`
- `current_logits`
- `fork()`
- `append_token()`
- `append_tokens()`
- `append_tokens_call_count()`
- 可选 `rewind()`

对应地：

- `BigramModelAdapter` 也有 session。
- `HFModelAdapter` 也有 session。

### 8.3 这一步带来了什么

这次重构之后：

- target-only 可以保留一个持续推进的 session。
- speculative 解码可以：
  - 保留 committed target session
  - 保留 committed draft session
  - fork draft session 做 lookahead

### 8.4 benchmark 结果

KV cache 版本 benchmark：

- `outputs/benchmarks/benchmark_20260321_052547.json`

结果显示：

- target-only 从 `17.863s` 降到 `4.231s`
- speculative 从 `31.284s` 降到 `13.120s`

这说明 KV cache 本身是有效的。

### 8.5 但为什么还不够

虽然两边都提速了，但 speculative 还是比 target-only 慢，而且：

- `target_model_calls` 仍然没有降下来

这说明问题不再是“没有 cache”，而是“target verify 方式没有发生本质变化”。

### 8.6 这个阶段解决了什么

已解决：

- session 化的基础设施。
- cache 驱动的 target-only 和 speculative 路径。
- KV cache 对 wall-clock 的显著改善。

未解决：

- speculative target verify 仍然逐 token 进行。
- 还没有做到“一轮一次 batched verify”。

---

## 9. 第六阶段：Qwen 路径为什么没法安全做 cached batched verify

### 9.1 我们为什么怀疑 Qwen 路径有问题

从工程直觉上讲，既然有 cache，就应该争取把 target verify 变成：

- 一轮 proposal，一次 target cached batched forward

但 Qwen 路径上，这件事不顺。

### 9.2 为了定位问题，我们做了 probe 工具

这里新增了：

- `src/specdec/probing.py`
- `probe-cache-config` CLI

probe 的核心思路是比较三种情况：

- prefix-only next-token logits
- single-token cached append
- multi-token cached append

并把它们和 full forward 对比。

### 9.3 probe 发现了什么

在 Qwen 路径上：

- `Qwen3_5DynamicCache` 没有 `crop()`
- single-token append 基本还能对齐
- multi-token cached append 和 full forward 明显对不上

这两个问题叠在一起意味着：

- 你没法安全地“先整段 verify，再裁回 rejection 点”
- 也没法确认 multi-token cached verify 的结果本身是可信的

### 9.4 结论

在 `transformers 5.3.0 + Qwen` 这条路径上，我们不能安全地恢复真正的 cached batched verify。

### 9.5 这个问题有没有解决

没有彻底解决。

原因不是“还没写”，而是当前模型家族和 backend 语义不满足需求。

这是一个非常重要的工程结论：

- 有些问题不是再多写一点代码就能解决。
- 如果底层 cache 行为和 full forward 不一致，上层逻辑再漂亮也没法保证 correctness。

---

## 10. 第七阶段：切换到 SmolLM2 做 attention-only probe 轨道

### 10.1 为什么要换模型组

当 Qwen 这条路径被 probe 证明不适合做 cached batched verify 后，我们需要一个更“干净”的模型族，优先验证：

- single-token append 是否对齐 full forward
- multi-token cached verify 是否对齐 full forward

用户先说过 Llama，后来改成：

- `HuggingFaceTB/SmolLM2-135M`
- `HuggingFaceTB/SmolLM2-1.7B`

这个选择非常合适，因为它更轻、更公开、更适合做 cache 语义实验。

### 10.2 我们做了什么

新增配置：

- `configs/smollm2_pair.example.yaml`

运行 probe 后发现：

- SmolLM2 draft 基本对齐
- SmolLM2 target multi-token cached verify 和 full forward 精确对齐

### 10.3 这一步解决了什么

已解决：

- 找到了一条更适合做 batched verify 的模型路径。

未解决：

- 虽然 probe 对齐，但整条 speculative 路径是否真的和 target-only 一致，还要继续验证。

---

## 11. 第八阶段：cached_batched verify 恢复成功，但 correctness 出现新问题

### 11.1 我们做了什么

在 SmolLM2 路径上，我们新增了：

- `decode.target_verify_mode`

支持两个值：

- `incremental`
- `cached_batched`

同时实现了：

- session rewind 支持
- Hugging Face `DynamicCache.crop(...)` 驱动的 rewind

### 11.2 benchmark 结果

这一步的 benchmark 产物是：

- `outputs/benchmarks/benchmark_20260321_064729.json`

结果第一次显示：

- `speculative.target_model_calls = 38`
- `target_only.target_model_calls = 64`

也就是说，target 调用终于真的下降了。

### 11.3 新问题：correctness 不一致

问题是，虽然 target calls 压下来了，但：

- `token_ids_match = false`
- `full_text_match = false`

这意味着我们在“更快”之前，先失去了“和参考面一致”。

### 11.4 当时的第一判断

最初我们判断问题是：

- speculative batched verify 路径更接近 full forward
- 但 target-only 基线还在走 repeated single-token cached append

所以两边 benchmark 的“参考 kernel”不同。

这个判断并不完全错，但它后来被证明还不够完整。

---

## 12. 第九阶段：把 target-only 基线切到 exact/full-forward

### 12.1 为什么要做这一步

如果 speculative 的 verify 已经越来越接近 full forward，那 target-only 也必须切到同样的参考内核，否则 benchmark 比较就不公平。

### 12.2 具体怎么做的

我们给 adapter 增加了一个显式接口：

- `full_forward_next_token_logits(...)`

然后在 `autoregressive.py` 里加入：

- `exact_full_forward` target-only 路径

并让：

- 当 `target_verify_mode = cached_batched` 时
- target-only 自动切到 exact/full-forward baseline

### 12.3 结果

这一步之后，benchmark 参考面是对了，但 correctness 还是不一致。

新的 benchmark 产物：

- `outputs/benchmarks/benchmark_20260321_170501.json`

### 12.4 这一步的重要意义

它最大的意义不是“修好了”，而是：

- 我们排除了一个旧根因

也就是说，现在不一致已经不能再归咎于：

- “target-only baseline 走错 kernel”

这是一次很重要的 debug 收缩。

---

## 13. 第十阶段：发现真正的问题在 greedy rejection/correction 语义

### 13.1 我们是怎么发现的

在 exact/full-forward baseline 下重新检查后，我们定位到：

- 第一次分叉发生在生成序列第 `44` 个 token
- speculative 第 `11` 轮
- 前两个 token accept
- 第三个 proposal reject
- speculative correction token 是 `6330`
- exact target-only token 是 `5972`

### 13.2 这意味着什么

这说明问题不再是 cache，而是 decoder 语义本身。

具体地说：

- 当前 decoder 的 rejection 分支仍然在走 exact-sampling 风格的 `max(0, p - q)` correction
- 但 greedy target-only 的决策规则是 `argmax(p)`

这两者在 greedy 下不是同一个东西。

### 13.3 这是一个很有价值的教训

一开始我们把 `greedy` 也放进“统一分布逻辑”里，这是一个看起来优雅的设计。

但后面事实证明：

- 在理论上统一，不代表在工程上最合适

对于 `greedy`，更自然的语义不是“沿用 sampling correction 分布”，而是：

- accept 如果 draft 提议等于 target argmax
- reject 就直接发 target argmax

---

## 14. 第十一阶段：为 greedy 单独做 deterministic verify/correct 路径

### 14.1 具体怎么做的

我们在 `decoder.py` 里为 `sampling.strategy = greedy` 单独做了 deterministic 逻辑：

- accept iff `draft_token == argmax(target_logits)`
- reject 时直接发 `argmax(target_logits)`
- 不再做 uniform 随机抽样

### 14.2 为什么还额外做了 target session refresh

除了 greedy correction 逻辑，我们还做了一个很关键的修正：

- 在 `cached_batched` 的 greedy 路径里
- 每轮实际提交 correction / extra token 后
- 从当前 full prefix 重新建立 target session

这是因为我们已经看到：

- 某些 repeated single-token append 会在跨轮累积时发生 drift

所以这一步的目的，是让“下一轮的 target session 起点”始终回到当前 committed prefix 的更可信状态。

### 14.3 结果

这一步之后，SmolLM2 的 correctness 恢复为 exact match：

- `token_ids_match = true`
- `generated_text_match = true`
- `full_text_match = true`

同时 benchmark 也进一步改善：

- `speculative_target_calls = 32`

对应 benchmark 产物：

- `outputs/benchmarks/benchmark_20260321_174354.json`

### 14.4 当前最终结果

这条路径上的当前状态可以总结为：

- correctness：已恢复
- target calls：已进一步下降
- wall-clock：仍慢于 target-only

这说明“算法正确性”和“实际吞吐”仍然是两个分开的课题。

---

## 15. 过程中遇到的主要问题总表

### 15.1 已解决的问题

#### 问题 1：conda 新环境被 user-site 污染

- 现象：安装 CUDA PyTorch 和依赖时出现奇怪冲突
- 根因：用户级 `site-packages` 混入
- 解决方式：`PYTHONNOUSERSITE=1`
- 状态：已解决

#### 问题 2：`conda run` 偶发锁冲突

- 现象：并行执行时临时文件/锁冲突
- 解决方式：后续直接调用环境内的 `python.exe` 和 `ruff.exe`
- 状态：已解决

#### 问题 3：PowerShell 中文输出乱码

- 现象：读写中文时输出混乱
- 解决方式：尽量整体重写关键文本文件，减少在乱码文本上增量修改
- 状态：基本绕过

#### 问题 4：PowerShell 不支持 `&&`

- 现象：命令串联失败
- 解决方式：拆成分步命令
- 状态：已解决

#### 问题 5：Qwen 路径上 target-only 与 speculative benchmark 参考面不一致

- 现象：cached batched verify 和 target-only 输出不一致
- 初始判断：target-only baseline kernel 不对
- 解决方式：把 target-only 切到 exact/full-forward baseline
- 状态：这个子问题已解决

#### 问题 6：SmolLM2 上 greedy correctness 仍不一致

- 现象：即使 baseline 已切正，仍然出现 token mismatch
- 根因：greedy 仍然沿用 exact-sampling correction 语义
- 解决方式：给 greedy 单独做 deterministic verify/correct 路径
- 状态：已解决

### 15.2 尚未解决的问题

#### 问题 1：speculative 仍然慢于 target-only

当前最新 benchmark：

- target-only：`1.669s`
- speculative：`4.777s`

为什么还没解决：

- 虽然 target calls 降了，但 draft calls 仍然不少。
- Python + Transformers 这条实现路径本身有额外调度和框架开销。
- 为了 correctness，我们在 greedy cached-batched 路径里加入了 target session refresh，这也有额外代价。
- 这套实现本质上还是 correctness-first，而不是极致性能实现。

#### 问题 2：Qwen 路径上仍然不能安全恢复真正的 batched verify

为什么还没解决：

- `Qwen3_5DynamicCache` 没有 `crop()`
- multi-token cached append 和 full forward 不对齐

这个问题更像是“底层模型/后端语义限制”，不是简单改应用层逻辑就能解决。

#### 问题 3：vLLM 还没有真正接到自定义 decoder 主路径里

为什么还没解决：

- 当前阶段的核心目标是算法正确性和行为可验证性
- vLLM 更适合后续 serving / deployment / large-scale benchmark
- 直接把当前自定义 decoder 迁到 vLLM，不是一个小改动

---

## 16. 为什么有些问题不能立刻解决

这个项目里有一类问题很值得单独说清楚：并不是所有“还没解决的问题”都等价于“还没来得及写”。

大致有三类原因：

### 16.1 底层语义不满足

比如 Qwen 的 cached append 语义问题。

如果底层行为和 full forward 不一致，上层 decoder 没法靠补丁弥补。

### 16.2 工程目标优先级不同

比如 wall-clock 没有先做到最好。

因为项目当前优先级是：

- correctness
- 可读性
- 可验证性

而不是：

- 一开始就做最极端性能优化

### 16.3 需要换工具链，不是小修小补

比如把算法主路径接到 vLLM。

这不是“再加几个 if”就能完成的事情，通常意味着：

- 新的后端抽象
- 新的 benchmark 方法
- 新的调试策略

---

## 17. 当前最推荐的学习路径

如果你之后想系统地理解这个项目，我建议按这个顺序读：

1. 先读 `README.md`
2. 再读 `src/specdec/sampling.py`
3. 再读 `src/specdec/autoregressive.py`
4. 再读 `src/specdec/decoder.py`
5. 再读 `src/specdec/adapters/base.py`
6. 再读 `src/specdec/adapters/toy.py`
7. 再读 `tests/test_decoder_greedy.py`
8. 再读 `src/specdec/adapters/hf.py`
9. 再读 `src/specdec/probing.py`
10. 最后读 `src/specdec/benchmarking.py`

这样读的好处是：

- 先理解算法
- 再理解抽象
- 再理解真实模型细节
- 最后理解 benchmark 和 probe

如果你更关心“项目是怎么演化到现在这个样子的”，建议读：

1. `.codex/logs/progress.md`
2. `.codex/logs/kv_cache_progress.md`
3. `.codex/research/kv_cache_notes.md`
4. 这份复盘文档

---

## 18. 当前最重要的结论

如果把整个过程压缩成几条最值得记住的结论，就是下面这些：

- 先做 toy backend，再接真实模型，是这类算法项目最稳的开发路线。
- speculative decoding 要区分“理论上减少 target 调用”和“系统层面真的更快”。
- KV cache 能显著加速，但不代表自动带来 batched verify 的 correctness。
- 不同模型族对 cache 语义的支持差异非常大，不能想当然。
- benchmark 一定要明确“参考面”，否则结果会被错误 baseline 污染。
- `greedy` 不一定适合直接复用 exact-sampling 的 rejection/correction 语义。
- 当前 SmolLM2 路径已经实现：
  - exact correctness
  - 50% target call reduction
  - 但还没有实现最终 wall-clock 优势

---

## 19. 当前项目最真实的状态评价

如果用一句尽量诚实的话概括当前状态：

这个项目已经完成了“从算法最小正确实现，到真实模型接入，到 cache 语义探测，到 greedy correctness 修复”的完整第一阶段；它已经是一个有工程骨架、有测试、有 benchmark、有明确问题边界的研究型原型，但还不是一个最终性能最优的生产级 speculative decoding 引擎。

这其实是一个很好的状态。因为现在我们已经知道：

- 哪些东西是对的
- 哪些 benchmark 可以信
- 哪些模型路径值得继续
- 哪些问题是 backend 限制
- 下一步应该往哪里推

这比“看起来跑起来了，但不知道哪里是真的、哪里是运气”要强很多。

---

## 20. 相关文件与产物索引

### 核心实现

- `src/specdec/decoder.py`
- `src/specdec/autoregressive.py`
- `src/specdec/adapters/base.py`
- `src/specdec/adapters/toy.py`
- `src/specdec/adapters/hf.py`
- `src/specdec/sampling.py`
- `src/specdec/benchmarking.py`
- `src/specdec/probing.py`
- `src/specdec/cli.py`

### 配置

- `configs/qwen_pair.example.yaml`
- `configs/smollm2_pair.example.yaml`

### 过程记录

- `.codex/plans/task_plan.md`
- `.codex/logs/progress.md`
- `.codex/logs/kv_cache_progress.md`
- `.codex/research/findings.md`
- `.codex/research/implementation_decisions.md`
- `.codex/research/kv_cache_notes.md`
- `.codex/research/speculative_decoding_tech_notes.md`

### 关键 benchmark 产物

- `outputs/benchmarks/benchmark_20260321_045435.json`
- `outputs/benchmarks/benchmark_20260321_052547.json`
- `outputs/benchmarks/benchmark_20260321_064729.json`
- `outputs/benchmarks/benchmark_20260321_170501.json`
- `outputs/benchmarks/benchmark_20260321_174354.json`

---

## 21. 一句话版后续建议

如果下一步继续推进，我最推荐的顺序是：

1. 先在当前 SmolLM2 正确路径上继续剖析 wall-clock 瓶颈。
2. 再决定是继续优化 `transformers` 路径，还是切向更适合 batched verify 的后端。
3. 对 Qwen 路径，则优先把它当作“需要不同 backend 才可能成立”的方向，而不是继续在当前 `transformers 5.3.0` 语义上硬抠。
