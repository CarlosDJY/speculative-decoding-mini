# Task Plan: Mini Speculative Decoding Implementation

## Goal
在这个仓库中构建一个工程化、可测试、可扩展的 Speculative Decoding Mini 实现，先以算法正确性和软件工程可维护性为主，再为后续接入真实 Hugging Face / Qwen 模型做好接口与环境基线。

## Current Phase
Phase 5

## Phases

### Phase 1: Requirements & Discovery
- [x] 理解用户目标与协作方式
- [x] 确认规划文件需放入 `.codex/` 并分类存放
- [x] 记录仓库现状与约束
- [x] 补充算法细节与开放问题
- **Status:** complete

### Phase 2: Algorithm & Interface Design
- [x] 明确 speculative decoding 的最小正确算法
- [x] 决定 Mini 版本建议优先支持与先省略的范围
- [x] 设计模块边界、数据结构与调试输出
- [x] 记录待用户确认的方案项
- **Status:** complete

### Phase 3: Project Scaffold
- [x] 创建 Python 包结构与基础配置
- [x] 定义 tokenizer / model 接口与 toy / HF 适配器
- [x] 搭建最小可运行 CLI / demo / 配置样例
- **Status:** complete

### Phase 4: Core Implementation
- [x] 实现 draft propose 流程
- [x] 实现 target verify 与 acceptance / correction 流程
- [x] 实现统计指标与调试结果结构
- [x] 编写最小测试
- **Status:** complete

### Phase 5: Verification & Delivery
- [x] 验证 conda + CUDA PyTorch 环境
- [x] 验证 toy demo 与单元测试
- [x] 交付当前实现、环境脚本与后续扩展基线
- **Status:** complete

## Key Questions
1. 下一阶段是优先接入真实 HF / Qwen 模型，还是先补配置加载与 benchmark 脚本？
2. 接入真实模型时，是否需要先实现最小 cache 路径，还是继续坚持 correctness-first 的无复杂回滚方案？
3. 是否要在下一轮把 YAML 配置真正接进 CLI，而不只是提供样例文件？
4. 是否需要增加 profile / benchmark 输出，以量化 target-only 与 speculative 的对比？

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| 规划文件放在 `.codex` 下分目录管理 | 用户明确要求 plan with files 阶段的文件分类放置于 `.codex/` |
| 工程可维护性优先 | 用户明确强调后续开发顺畅，因此实现要优先考虑模块边界、环境复现和测试结构 |
| Mini 实现优先以“算法正确性 + 教学可读性”为第一目标 | 这样可以先跑通 acceptance / correction 核心逻辑，降低过早陷入工程优化的风险 |
| 当前设计基线为单样本、固定 `gamma`、同 tokenizer 的 draft/target 结构 | 这是最接近标准 speculative decoding 且最适合 Mini 实现的最小闭环 |
| Python 环境使用 conda 独立环境 | 用户明确要求使用 conda 新建环境 |
| PyTorch 使用 CUDA 版，而不是 CPU 版 | 用户明确要求 GPU 推理路径 |
| 当前保留 `toy` 和 `HF` 两条接入路径 | 既能验证算法正确性，也能为后续 Qwen 模型接入保留接口 |
| 包结构采用 `adapters + sampling + decoder + metrics` | 这套结构对后续继续接 Qwen、加 benchmark、加 cache 都更平滑 |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| `git status` 失败：当前目录不是 Git 仓库 | 1 | 记录为环境现状；不影响继续构建本地项目骨架 |
| PowerShell 输出中文时出现编码显示异常 | 1 | 直接整体重写规划文件，避免在乱码文本上增量修改 |
| PowerShell 不支持将 `&&` 用作命令连接符 | 1 | 改为分步执行命令 |
| CUDA 版 PyTorch 安装时触发 `numpy dist-info` 相关错误 | 1 | 发现是 user-site 污染问题；通过 `PYTHONNOUSERSITE=1` 修复环境隔离 |
| `conda run` 在并行执行时偶发临时文件锁冲突 | 1 | 后续验证切换为直接调用环境内 `python.exe` / `ruff.exe` |
| 单次超长补丁触发 Windows 命令长度限制 | 1 | 改为分批落文件 |

## Notes
- 当前实现已经通过 toy 路径的核心测试，可作为后续真实模型接入的基线。
- 后续若接入 `qwen3.5-0.8b` / `qwen3.5-4b`，建议优先沿用当前 `HFModelAdapter` 与 tokenizer signature 校验。
- 当前已经有环境定义文件、环境脚本、Qwen 配置样例、CLI 与单元测试。
## 2026-03-23 Action-Selector Follow-up
- New goal:
  convert the learned `learned_total_length` path from per-candidate utility
  regression into a true decision-level action selector over discrete actions.
- Working action set:
  - `target_only`
  - `single_step`
  - `speculative_len_k` for valid speculative lengths
- Constraints:
  - preserve existing heuristic and non-learned controller behavior
  - minimize artifact and runtime surface-area changes
  - keep the current grouped-by-decision training example pipeline if possible
- Planned execution:
  1. audit artifact, dataset, and runtime coupling
  2. implement selector training and inference
  3. update tests
  4. validate and document results

### Status update

- The decision-level action-selector refactor is now implemented and validated.
- Delivered:
  - grouped action-selector training for learned total-length control
  - backward-compatible runtime support for both
    `candidate_utility_ms` and `candidate_action_logit`
  - CLI / benchmarking plumbing for `total_length_training_style`
  - targeted regression coverage
- Remaining follow-up:
  - fit a real-model selector artifact
  - run a maintained smoke / compare on the new path

### Follow-up completion

- A real-model selector artifact has now been trained on the maintained SmolLM2
  line.
- A held-out 24-prompt smoke compare has also been completed.
- Current result:
  - the selector is ahead of the old learned regressor
  - it also slightly edges out the maintained `best_total_quality` controller on
    the smoke run
  - but it still does not beat `target_only`
