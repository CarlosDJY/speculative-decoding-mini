# Draft Layer Sweep And Target Verify Read-Back（2026-03-22）

## 1. 目的

这轮先做两件事：

1. 验证 draft `max_decoder_layers` 是否能在当前维护主线上带来真实收益。
2. 把 target cached-batched verify 再往里拆一层，先拿到数据结论，作为后续分析输入。

这里不追求一次性把所有解释都讲完，重点是：

- 拿到可靠数据；
- 看清大方向；
- 为后面的成本模型和联合搜索做准备。

---

## 2. 实验环境

使用当前维护主线：

- config:
  - `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
- draft:
  - `HuggingFaceTB/SmolLM2-135M`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- draft runtime:
  - `static cache + cudagraphs`
- target runtime:
  - `dynamic cache + cached_batched`
- sampling:
  - `greedy`

测量方式：

- 使用 direct Python entrypoint，而不是外层 console benchmark wrapper
- `PYTHONNOUSERSITE=1`
- `HF_HUB_DISABLE_PROGRESS_BARS=1`

---

## 3. Draft Layer Sweep

### 3.1 运行配置

- layer sweep:
  - `base`
  - `24`
  - `20`
  - `16`
  - `12`
  - `8`
- warmup:
  - `1`
- measured repeats:
  - `3`

### 3.2 Artifact

- `outputs/analysis/layer_sweeps/benchmark_draft_layer_sweep_20260322_191526_550705.json`

### 3.3 结果摘要

- target-only:
  - wall time:
    - `1.536 s`
  - throughput:
    - `41.76 tok/s`

- base draft:
  - wall time:
    - `1.730 s`
  - target calls:
    - `26`
  - draft calls:
    - `49`
  - acceptance:
    - `0.8163`
  - speedup vs target-only:
    - `0.8877x`

- layers_24:
  - wall time:
    - `2.547 s`
  - target calls:
    - `42`
  - draft calls:
    - `82`
  - acceptance:
    - `0.2805`
  - speedup:
    - `0.6028x`

- layers_20:
  - wall time:
    - `2.683 s`
  - target calls:
    - `52`
  - draft calls:
    - `101`
  - acceptance:
    - `0.1287`
  - speedup:
    - `0.5724x`

- layers_16:
  - wall time:
    - `2.617 s`
  - target calls:
    - `58`
  - draft calls:
    - `113`
  - acceptance:
    - `0.0619`
  - speedup:
    - `0.5868x`

- layers_12:
  - wall time:
    - `2.355 s`
  - target calls:
    - `58`
  - draft calls:
    - `113`
  - acceptance:
    - `0.0619`
  - speedup:
    - `0.6521x`

- layers_8:
  - wall time:
    - `2.227 s`
  - target calls:
    - `63`
  - draft calls:
    - `123`
  - acceptance:
    - `0.0163`
  - speedup:
    - `0.6896x`

- correctness:
  - all tested layer variants remained exact against target-only in greedy mode

### 3.4 第一结论

当前维护 prompt 上，直接裁层并没有带来 end-to-end 收益。

更准确地说：

1. 裁层确实有机会降低 draft 单次 forward 成本。
2. 但它在这组 SmolLM2 pair 上对 acceptance 的破坏非常剧烈。
3. acceptance 一旦塌掉，target calls 很快重新涨回接近 target-only。
4. 最终总账反而更差。

### 3.5 一个值得注意的细节

层数越低，不是单调更差。

例如：

- `layers_20` / `layers_16`
  比 `layers_12` / `layers_8` 更慢

这不是因为 `12/8` 更“好”，而更像是因为：

- 极端裁层虽然把 acceptance 打得更低，
- 但 draft 单次成本也进一步压下来了，
- 所以 wall-clock 出现了局部回升。

但这种回升仍然远没有接近 `base`。

也就是说，目前观察到的是：

- “极端裁层能部分抵消自己的质量损失”
- 而不是：
  - “极端裁层已经值得成为主线”

---

## 4. Target Verify 再拆一层

这部分只要求先得到数据结论，不深究实现细节。

### 4.1 Wrapper / Module Breakdown

Artifact:

- `outputs/analysis/target_verify_breakdown/target_verify_forward_breakdown_probe_20260322_191205.json`

probe 参数：

- prefix:
  - `64`
- chunk:
  - `3`
- warmup:
  - `1`
- measured:
  - `4`

### 4.2 Wrapper 层结果

单次 wrapper 读数里，最重的项是：

- `hf.forward_causal_lm.model_call`
  - `60.2 ms`
- `hf.forward_causal_lm`
  - `60.3 ms`
- `hf.session.append_tokens.forward`
  - `60.3 ms`
- `hf.session.append_tokens`
  - `60.6 ms`

而这些项之外，其余部分都很小：

- tensor alloc:
  - `~0.19 ms`
- `materialize_logits.unbind_rows`:
  - `~0.03 ms`
- `slice_detach`:
  - `~0.01 ms`
- `commit/cache_position`:
  - 都接近 `0 ms`

### 4.3 Module group 结果

在 measured iterations 聚合下：

- `decoder_layers_total`
  - `88.862 ms`
- `lm_head`
  - `1.179 ms`
- `norm`
  - `0.685 ms`
- `embed_tokens`
  - `0.251 ms`

### 4.4 Target steady-state runtime 读数

为了补足“单次 wrapper breakdown 里含有多少一次性波动”这个问题，又补了一组 steady-state runtime probe。

Artifacts:

- `outputs/analysis/target_decode_runtime/chunk_1/decode_runtime_probe_20260322_192002.json`
- `outputs/analysis/target_decode_runtime/chunk_2/decode_runtime_probe_20260322_192008.json`
- `outputs/analysis/target_decode_runtime/chunk_3/decode_runtime_probe_20260322_192015.json`
- `outputs/analysis/target_decode_runtime/chunk_4/decode_runtime_probe_20260322_192022.json`

关键读数：

- token_count = 1
  - `session_append_token_from_fork`
    - `18.45 ms`

- token_count = 2
  - `session_append_tokens_from_fork`
    - `23.99 ms`

- token_count = 3
  - `session_append_tokens_from_fork`
    - `23.56 ms`

- token_count = 4
  - `session_append_tokens_from_fork`
    - `22.61 ms`

### 4.5 第二结论

target verify 的结论可以压缩成两句：

1. target verify 绝大部分成本也在真实 model forward，本质上仍然是 decoder-layer compute。
2. batched target verify 的边际成本相对友好：
   - 从 `1 token` 到 `2-4 token`，总成本只从大约 `18.5 ms` 涨到 `22.6-24.0 ms`

这意味着：

- target verify 并不是“每多一个 token 就线性爆炸”的那种成本结构；
- batched verify 本身是值得保留的；
- 真正危险的是：
  - draft 质量一旦变差，
  - target verify 触发频率重新膨胀，
  - speculative 的优势就会很快被吃掉。

---

## 5. 当前阶段性结论

到这一步，至少可以比较明确地说：

1. 当前这组 SmolLM2 pair 上，明显裁短 draft layers 并不是一条能直接带来收益的主线。
2. target verify 不需要继续被当成“神秘黑箱”，因为它的数据结构已经很清楚：
   - 大头在 decoder layers
   - batched token_count 的边际成本相对平缓
3. 后续如果要继续做 layer shaping，方向更可能是：
   - 更温和的裁层
   - 或者把层裁剪和 gating / gamma 联合搜索
   - 而不是单独期待“裁层本身就能赢”
