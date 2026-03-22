# KV Cache Progress

## 2026-03-21

### Discovery
- Re-read the current speculative decoding flow and benchmark path.
- Inspected `HFModelAdapter`, `SpeculativeDecoder`, and `generate_autoregressive_result`.
- Confirmed the current implementation recomputes full prefixes on every real-model step.

### Runtime Probing
- Verified the installed `transformers` runtime is `5.3.0`.
- Probed Qwen cache behavior with `Qwen/Qwen3.5-0.8B-Base`.
- Confirmed `Qwen3_5DynamicCache` supports `deepcopy`.
- Confirmed `Qwen3_5DynamicCache` does not expose `crop()`.

### Current Decision
- Implement session-based KV cache support.
- Keep the committed target session live and advance it during verification.
- Use forked draft sessions for speculative lookahead.

### Notable Issue
- A subagent exploration attempt failed with `400 Bad Request`.
- This did not block progress because the required inspection was completed locally.

### Implementation
- Added a reusable session abstraction to the adapter layer.
- Implemented toy and Hugging Face session objects.
- Switched target-only generation to use a persistent session.
- Switched speculative decoding to:
  - keep a committed target session
  - use forked draft lookahead sessions
  - replay the accepted draft path only when a rejection branch must realign the committed draft session
- Added toy session tests.

### Verification
- `ruff check src/specdec tests` passed.
- `pytest tests` passed with `10 passed`.
- Real-model smoke run completed successfully with the Qwen pair.
- Exact output parity check against target-only generation passed:
  - `token_ids_match = true`
  - `full_text_match = true`
  - `generated_text_match = true`

### Benchmark
- Previous benchmark:
  - `outputs/benchmarks/benchmark_20260321_045435.json`
- New benchmark:
  - `outputs/benchmarks/benchmark_20260321_052547.json`
- Summary:
  - target-only: `17.863 s -> 4.231 s`
  - speculative: `31.284 s -> 13.120 s`
  - speculative vs current target-only speedup: `0.322x`
  - target call reduction: `0.0`

### SmolLM2 Probe Track
- Added `configs/smollm2_pair.example.yaml` for:
  - `HuggingFaceTB/SmolLM2-135M`
  - `HuggingFaceTB/SmolLM2-1.7B`
- Added reusable cache-alignment utilities and the CLI command:
  - `python -m specdec.cli probe-cache-config --config ...`
- Hardened `HFModelAdapter` so it no longer assumes every decoder-only model supports `logits_to_keep`.
- Verified the new probe path locally against Qwen and SmolLM2.
- Probe results:
  - Qwen target still fails multi-token cached verify alignment.
  - SmolLM2 draft keeps top-1 alignment across the tested chunk.
  - SmolLM2 target matches the full-forward reference exactly for the tested multi-token chunk.
- Local CLI smoke tests for `probe-cache-config` returned exit code `0` on both:
  - `configs/qwen_pair.example.yaml`
  - `configs/smollm2_pair.example.yaml`

### Environment Notes
- SmolLM2 downloads emitted the standard unauthenticated-HF warning because `HF_TOKEN` is still unset.
- Windows also emitted the expected Hugging Face symlink-cache warning because Developer Mode / elevated symlink support is not enabled.

### SmolLM2 Cached-Batched Verify
- Added `decode.target_verify_mode` with supported values:
  - `incremental`
  - `cached_batched`
- Added session rewind support to the adapter abstraction.
- Implemented `DynamicCache.crop(...)`-based rewind for Hugging Face sessions when available.
- Switched `configs/smollm2_pair.example.yaml` to `target_verify_mode: cached_batched`.
- Validation:
  - `ruff check src/specdec tests` passed.
  - `pytest tests` passed with `13 passed`.
- Benchmark:
  - `outputs/benchmarks/benchmark_20260321_064729.json`
  - `speculative.target_model_calls = 38`
  - `target_only.target_model_calls = 64`
  - `target_call_reduction_ratio = 0.40625`
- Correctness caveat discovered during validation:
  - SmolLM2 cached-batched speculative output does not exactly match the current cached target-only baseline.
  - Initial local debugging indicated the discrepancy was tied to kernel mismatch:
    - speculative target verify now follows the batched cached path
    - target-only still follows repeated single-token cached appends
    - those two paths diverge on SmolLM2 at later steps

### Exact Full-Forward Baseline Follow-up
- Added an exact/full-forward target-only baseline path and wired it into the
  autoregressive reference when `decode.target_verify_mode = cached_batched`.
- Added `ModelAdapter.full_forward_next_token_logits(...)` and the HF override so
  the exact baseline no longer relies on the incremental session kernel.
- Validation:
  - `ruff check src/specdec tests` passed.
  - `pytest tests` passed with `16 passed`.
- Single-run correctness check against the new exact baseline:
  - `target_only_reference_kernel = exact_full_forward`
  - `target_only_calls = 64`
  - `speculative_target_calls = 38`
  - `token_ids_match = false`
  - `generated_text_match = false`
  - `full_text_match = false`
- First concrete divergence:
  - generated token index `44`
  - speculative round `11`
  - accepted proposal prefix: `[314, 253]`
  - rejected proposal position: the third drafted token
  - correction token: `6330`
  - exact target-only greedy token: `5972`
- Updated conclusion:
  - the old kernel-mismatch explanation is resolved for the target-only baseline
  - the remaining mismatch is semantic, not cache-alignment-related
  - the current decoder still follows the exact-sampling correction rule
  - under `strategy = greedy`, that means rejection emits `argmax(max(0, p - q))`,
    which can differ from greedy target-only `argmax(p)`
- New benchmark:
  - `outputs/benchmarks/benchmark_20260321_170501.json`
  - target-only wall time: `1.704 s`
  - speculative wall time: `5.804 s`
  - target call reduction: `0.40625`
  - speedup vs exact target-only baseline: `0.2935x`

### Greedy Deterministic Path
- Split `strategy = greedy` onto a deterministic verify/correct branch in the decoder.
- Greedy verification now:
  - accepts only when the proposed draft token equals the target argmax
  - rejects by emitting the target argmax directly
  - does not use uniform draws on rejection decisions
- For `target_verify_mode = cached_batched` under greedy, the committed target session
  is refreshed from the current full prefix after each emitted correction/extra token.
- Validation:
  - `ruff check src/specdec tests` passed.
  - `pytest tests` passed with `16 passed`.
- SmolLM2 correctness recheck:
  - `target_only_reference_kernel = exact_full_forward`
  - `target_only_calls = 64`
  - `speculative_target_calls = 32`
  - `token_ids_match = true`
  - `generated_text_match = true`
  - `full_text_match = true`
- New benchmark:
  - `outputs/benchmarks/benchmark_20260321_174354.json`
  - target-only wall time: `1.669 s`
  - speculative wall time: `4.777 s`
  - target-only throughput: `38.452 tok/s`
  - speculative throughput: `13.403 tok/s`
  - speculative target calls: `32`
  - speculative draft calls: `93`
  - acceptance rate: `0.765625`
  - tokens per target call: `2.0`
  - target call reduction: `0.5`
  - speedup vs exact target-only baseline: `0.3493x`
