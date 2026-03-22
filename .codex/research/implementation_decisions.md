# Implementation Decisions

## Confirmed By User
- 开发优先级以软件工程可维护性为先。
- 接受默认的第一阶段算法方案：
  - `batch_size = 1`
  - 固定 `gamma`
  - 同 tokenizer / 同 vocab 前提
  - 同时支持 `greedy` 和 `multinomial + temperature`
  - 先采用“拒绝后重算前缀”的简化 cache 策略
- 第一阶段允许先使用 toy / mock logits 完成正确性验证。
- 后续真实模型方向优先预留给：
  - `qwen3.5-0.8b` 作为 draft model
  - `qwen3.5-4b` 作为 target model
- Python 环境必须使用 conda 创建。
- PyTorch 必须安装 CUDA 版本，不使用 CPU-only 版本。

## Engineering Implications
- 代码结构必须支持“toy backend”和“Hugging Face backend”并存。
- 配置系统必须能表达 draft/target 双模型、采样策略、dtype、device 与 generation 参数。
- 测试体系要先验证算法正确性，再验证真实模型接入。
- 环境脚本和 README 需要明确区分：
  - 如何创建 conda 环境
  - 如何安装 CUDA 版 PyTorch
  - 如何运行 toy demo
  - 如何切换到真实模型
