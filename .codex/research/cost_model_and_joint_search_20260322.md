# 简单成本模型与联合搜索（2026-03-22）

## 1. 目的

在拿到：

- draft layer sweep
- target verify deeper breakdown

这两组数据之后，这一轮的目标是把下面两件事合在一起做：

1. 给出一个足够简单、但足够有解释力的成本模型。
2. 用这个模型指导一个小规模联合搜索：
   - layer variant
   - `gamma`
   - `proposal_logit_gap_threshold`

这里不追求做复杂统计学习，只追求：

- 能解释现象；
- 能指导后续实验；
- 能筛掉明显不值得继续投的组合。

---

## 2. 第一版简单成本模型

### 2.1 Draft 单步成本

为了估算 draft proposal 的真实代价，补了一组 steady-state runtime probe。

Artifacts:

- `outputs/analysis/draft_decode_runtime/base/decode_runtime_probe_20260322_191841.json`
- `outputs/analysis/draft_decode_runtime/layers_12/decode_runtime_probe_20260322_191857.json`
- `outputs/analysis/draft_decode_runtime/layers_8/decode_runtime_probe_20260322_191909.json`

关键读数使用：

- `session_append_token_from_fork`

结果：

- base:
  - `27.39 ms`
- layers_12:
  - `12.00 ms`
- layers_8:
  - `8.14 ms`

### 2.2 Target verify 成本

来自上一轮 target steady-state probe：

- token_count = 1
  - `18.45 ms`
- token_count = 2
  - `23.99 ms`
- token_count = 3
  - `23.56 ms`
- token_count = 4
  - `22.61 ms`

### 2.3 这个模型最核心的读法

这组数字最有用的地方，不是绝对精确，而是相对关系非常清楚。

当前维护主线上：

- base draft 的一次 realistic single-token proposal append
  - `~27.4 ms`
- target 的一次 2-4 token batched verify
  - `~22.6 - 24.0 ms`

也就是说：

- 在 base draft 上，多做一次 proposal single-step，已经和“做一次 batched target verify”是同一量级，甚至更贵。

这对后面的 heuristic 判断非常关键。

### 2.4 这意味着什么

它直接解释了为什么：

- `proposal_logit_gap_threshold = 1.0`
  会有效

因为这个 heuristic 做的事情，本质上是：

- 用少量额外 target 调用，
- 换掉一部分非常贵的 draft single-token proposal append。

而从单位成本上看，这个交换在 base draft 上确实有机会划算。

### 2.5 为什么裁层没有自动成功

因为 layer 裁剪虽然把 draft 单步成本压下来了：

- `27.4 ms -> 12.0 ms -> 8.1 ms`

但与此同时也把 draft 质量打坏了。

一旦 acceptance 过低，就会发生两件事：

1. target calls 暴涨
2. speculative round 的 lookahead 深度失去意义

于是“更便宜的 draft single-step”并不足以弥补“更糟糕的 round 结构”。

---

## 3. 联合搜索设计

### 3.1 搜索空间

本轮联合搜索只选最有信息量的一小块空间：

- layer variants:
  - `base`
  - `layers_12`
  - `layers_8`
- gamma:
  - `1`
  - `2`
  - `3`
- `proposal_logit_gap_threshold`:
  - `off`
  - `1.0`

说明：

- `gamma = 1` 时，threshold 没有实际意义，所以不重复测 on/off 两次

### 3.2 Artifact

总汇总：

- `outputs/analysis/combined_search/combined_layer_gamma_threshold_search_20260322.json`

每个组合还各自保留了单独 benchmark artifact。

### 3.3 测量方式

- direct Python benchmark entrypoint
- warmup:
  - `1`
- measured repeats:
  - `2`

这里重复数不高，所以它更适合作为方向判断，而不是最后定版 benchmark。

---

## 4. 联合搜索结果

## 4.1 Base draft

- `base`, `gamma=1`, `threshold=off`
  - wall:
    - `1.596 s`
  - target calls:
    - `36`
  - draft calls:
    - `35`
  - acceptance:
    - `0.8286`
  - speedup vs target-only:
    - `0.9280x`

- `base`, `gamma=2`, `threshold=off`
  - wall:
    - `1.777 s`
  - target calls:
    - `26`
  - draft calls:
    - `49`
  - acceptance:
    - `0.8163`
  - speedup:
    - `0.8821x`

- `base`, `gamma=2`, `threshold=1.0`
  - wall:
    - `1.614 s`
  - target calls:
    - `29`
  - draft calls:
    - `41`
  - acceptance:
    - `0.9024`
  - speedup:
    - `0.9612x`

- `base`, `gamma=3`, `threshold=off`
  - wall:
    - `1.939 s`
  - target calls:
    - `21`
  - draft calls:
    - `60`
  - acceptance:
    - `0.7333`
  - speedup:
    - `0.7942x`

- `base`, `gamma=3`, `threshold=1.0`
  - wall:
    - `1.695 s`
  - target calls:
    - `28`
  - draft calls:
    - `45`
  - acceptance:
    - `0.8444`
  - speedup:
    - `0.9444x`

### 4.2 layers_12

- `layers_12`, `gamma=1`
  - wall:
    - `1.693 s`
  - target calls:
    - `59`
  - draft calls:
    - `58`
  - acceptance:
    - `0.1034`
  - speedup:
    - `0.9137x`

- `layers_12`, `gamma=2`, `threshold=off`
  - wall:
    - `2.297 s`
  - target calls:
    - `58`
  - draft calls:
    - `113`
  - acceptance:
    - `0.0619`
  - speedup:
    - `0.6615x`

- `layers_12`, `gamma=2`, `threshold=1.0`
  - wall:
    - `2.023 s`
  - target calls:
    - `58`
  - draft calls:
    - `90`
  - acceptance:
    - `0.0778`
  - speedup:
    - `0.7859x`

- `layers_12`, `gamma=3`, `threshold=off`
  - wall:
    - `2.894 s`
  - target calls:
    - `58`
  - draft calls:
    - `169`
  - acceptance:
    - `0.0414`
  - speedup:
    - `0.5515x`

- `layers_12`, `gamma=3`, `threshold=1.0`
  - wall:
    - `2.401 s`
  - target calls:
    - `58`
  - draft calls:
    - `117`
  - acceptance:
    - `0.0598`
  - speedup:
    - `0.6811x`

### 4.3 layers_8

- `layers_8`, `gamma=1`
  - wall:
    - `1.640 s`
  - target calls:
    - `63`
  - draft calls:
    - `62`
  - acceptance:
    - `0.0323`
  - speedup:
    - `0.9166x`

- `layers_8`, `gamma=2`, `threshold=off`
  - wall:
    - `2.073 s`
  - target calls:
    - `63`
  - draft calls:
    - `123`
  - acceptance:
    - `0.0163`
  - speedup:
    - `0.7339x`

- `layers_8`, `gamma=2`, `threshold=1.0`
  - wall:
    - `1.881 s`
  - target calls:
    - `63`
  - draft calls:
    - `96`
  - acceptance:
    - `0.0208`
  - speedup:
    - `0.8035x`

- `layers_8`, `gamma=3`, `threshold=off`
  - wall:
    - `2.553 s`
  - target calls:
    - `63`
  - draft calls:
    - `183`
  - acceptance:
    - `0.0109`
  - speedup:
    - `0.5986x`

- `layers_8`, `gamma=3`, `threshold=1.0`
  - wall:
    - `2.009 s`
  - target calls:
    - `63`
  - draft calls:
    - `113`
  - acceptance:
    - `0.0177`
  - speedup:
    - `0.8202x`

---

## 5. 结果解释

### 5.1 当前最好点仍然是：base + gamma=2 + threshold=1.0

在这次测试网格里，最好的组合是：

- `base`
- `gamma = 2`
- `proposal_logit_gap_threshold = 1.0`

它的读数是：

- wall:
  - `1.614 s`
- target calls:
  - `29`
- draft calls:
  - `41`
- acceptance:
  - `0.9024`
- speedup vs target-only:
  - `0.9612x`

这和前面的直觉是一致的：

- base draft 质量足够高；
- threshold `1.0` 可以减少一部分很贵的 draft proposal steps；
- 但 target verify 没有重新膨胀到太夸张的程度。

### 5.2 裁层后，`gamma > 1` 明显不值得

无论 `layers_12` 还是 `layers_8`，一旦 `gamma` 提到 2 或 3：

- acceptance 都会进一步塌；
- draft calls 会快速上升；
- target calls 却几乎降不下去。

这说明在低质量 draft 上：

- 长 lookahead 不再是一种“省 target”的工具，
- 而更像是一种“额外堆 draft 开销”的方式。

### 5.3 裁层后，`gamma = 1` 反而成为“最不坏”的选择

这点其实很有意思，也和简单成本模型是吻合的。

对于 `layers_12` / `layers_8`：

- 单次 draft step 便宜很多；
- 但 acceptance 太差；
- 所以 speculative 的 lookahead 几乎没有兑现成 saved target verifies。

在这种情况下：

- `gamma = 1`
  虽然谈不上赢，
  但至少不会继续额外支付那些几乎没有回报的 proposal steps。

换句话说：

- 当 draft 质量坏到一定程度时，
  最优策略会自然收缩到接近 conservative decoding。

### 5.4 这也解释了为什么 layer sweep 单独看会“前半段更差，后半段略回升”

例如：

- `20/16` 层比 `12/8` 层更慢

联合搜索后更容易理解这个现象：

- `20/16` 还处在一个“两头都不占”的区域：
  - draft 已经明显变差；
  - 但 single-step 成本还没便宜到足够多

而 `12/8` 进一步把 single-step 成本压下去了，
所以哪怕 acceptance 更差，wall-clock 仍会出现一部分回升。

但这种回升依然不够让它赢过 base。

---

## 6. 当前最有价值的工程结论

### 6.1 第一结论：当前不应该优先走“明显裁层的 draft 主线”

至少对这组 SmolLM2 pair 和这条 prompt 来说：

- `24` 层以及更低，
  都没有形成值得进入主线的组合。

### 6.2 第二结论：如果以后还要继续试 layer shaping，应优先试更温和的裁层

因为当前测试表明：

- `24` 已经开始严重伤害 acceptance

这意味着如果后面还想继续沿 layer shaping 挖，
更合理的下一轮点可能是：

- `28`
- `26`

而不是继续更激进地往下裁。

### 6.3 第三结论：`threshold = 1.0` 的价值本质上来自“替换贵 draft step”

不是因为它神奇地提升了模型质量，
而是因为它做了一个在 base draft 上很划算的成本交换。

### 6.4 第四结论：当前最好的主线候选仍然是未裁层 base draft

并且它的最优 tested point 仍然是：

- `gamma = 2`
- `proposal_logit_gap_threshold = 1.0`

---

## 7. 下一步建议

基于这轮结果，后续最合理的方向是：

1. 如果继续做 layer shaping：
   - 试更温和的 `26/28` 层
2. 如果继续做策略优化：
   - 在 base draft 上继续做成本模型驱动的 gating / gamma 决策
3. 如果想进一步解释 target 侧：
   - 把 target verify 的 steady-state cost 直接并入 round-level cost model

如果只选一个当前最值得继续的方向，我会选：

- 保持 base draft，不裁层；
- 继续围绕：
  - `gamma`
  - `proposal_logit_gap_threshold`
  - 成本模型驱动的 round controller
  
  往前推。
