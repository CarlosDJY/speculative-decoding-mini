# KV Cache Notes

## Runtime Findings
- Environment: `specdec` conda env
- Transformers version: `5.3.0`
- Qwen model pair under active development:
  - draft: `Qwen/Qwen3.5-0.8B-Base`
  - target: `Qwen/Qwen3.5-2B-Base`

## API Findings
- `Qwen3_5ForCausalLM.forward(...)` accepts:
  - `past_key_values`
  - `use_cache`
  - `cache_position`
  - `logits_to_keep`
- `logits_to_keep=1` reduces the returned logits length to the final position only.
- The returned cache type is `Qwen3_5DynamicCache`.

## Cache Behavior
- `Qwen3_5DynamicCache` can be duplicated with `copy.deepcopy(...)`.
- `Qwen3_5DynamicCache` does not provide `crop()`.
- Because rollback is unavailable, the implementation should not rely on:
  - "verify full proposal chunk, then crop cache back to rejection point"
- A direct runtime probe showed another important limitation:
  - single-token append with `past_key_values` stays close to the full-prefix forward
  - multi-token append with existing `past_key_values` diverges materially from the full-prefix forward on this Qwen path
- Practical implication:
  - the custom speculative verifier cannot safely batch the target-side proposal verification into one cached multi-token forward on this setup
  - correctness is preserved by verifying token-by-token against the live committed target session

## Engineering Implication
- The target path should verify proposals incrementally on the committed session.
- The draft path should use forked lookahead sessions/checkpoints.
- The adapter layer is the right place to hide HF-specific cache details and keep the decoder logic model-agnostic.

## Benchmark Outcome
- New KV-cache benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_052547.json`
- Compared with the previous no-KV-cache baseline `outputs/benchmarks/benchmark_20260321_045435.json`:
  - target-only improved from `17.863 s` to `4.231 s`
  - target-only throughput improved from `3.583 tok/s` to `15.141 tok/s`
  - speculative improved from `31.284 s` to `13.120 s`
  - speculative throughput improved from `2.046 tok/s` to `4.879 tok/s`
- But the speculative path is still slower than target-only in the new implementation because:
  - `target_model_calls` stayed at `64`
  - `target_call_reduction_ratio` is `0.0`
  - draft lookahead added `139` draft forwards on top of the unchanged target-side stepwise verification

## SmolLM2 Probe Outcome
- Added a public cache-probing pair:
  - draft: `HuggingFaceTB/SmolLM2-135M`
  - target: `HuggingFaceTB/SmolLM2-1.7B`
- New config:
  - `configs/smollm2_pair.example.yaml`
- New probe entrypoint:
  - `python -m specdec.cli probe-cache-config --config configs/smollm2_pair.example.yaml`
- Local metadata check confirmed both Hugging Face repos are public and ungated.
- Local downloads completed successfully into the HF cache:
  - `SmolLM2-135M`: about `0.254 GB`
  - `SmolLM2-1.7B`: about `3.191 GB`
- Probe comparison against full forward:
  - Qwen target (`Qwen/Qwen3.5-2B-Base`, prefix=4, chunk=2):
    - `single_append_argmax_match = true`
    - `multi_append_argmax_match_ratio = 0.0`
    - `multi_append_max_abs_diff = 12.15625`
  - SmolLM2 draft (`HuggingFaceTB/SmolLM2-135M`, prefix=8, chunk=4):
    - `single_append_argmax_match = true`
    - `multi_append_argmax_match_ratio = 1.0`
    - `multi_append_max_abs_diff = 0.5`
  - SmolLM2 target (`HuggingFaceTB/SmolLM2-1.7B`, prefix=8, chunk=4):
    - `single_append_argmax_match = true`
    - `multi_append_argmax_match_ratio = 1.0`
    - `multi_append_max_abs_diff = 0.0`
- Engineering conclusion:
  - `SmolLM2-1.7B` is a much better candidate than the current Qwen target for restoring a cached batched verification path in the custom speculative decoder.

## SmolLM2 Cached-Batched Verify Benchmark
- Implemented a new decode option:
  - `decode.target_verify_mode: cached_batched`
- This mode is now enabled in:
  - `configs/smollm2_pair.example.yaml`
- Benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_064729.json`
- Benchmark summary on the SmolLM2 pair:
  - target-only:
    - wall time: `1.860 s`
    - throughput: `35.567 tok/s`
    - target calls: `64`
  - speculative:
    - wall time: `5.546 s`
    - throughput: `11.562 tok/s`
    - target calls: `38`
    - draft calls: `117`
    - acceptance rate: `0.6`
    - tokens per target call: `1.684`
  - comparison:
    - target call reduction: `40.625%`
    - speedup vs current target-only baseline: `0.335x`
- Important caveat:
  - This new cached-batched speculative path does reduce target calls as intended.
  - But it does **not** currently reproduce the existing cached target-only output exactly on SmolLM2.
  - Local validation showed:
    - `token_ids_match = false`
    - `full_text_match = false`
- Initial root-cause hypothesis from local debugging:
  - SmolLM2 batched cached verify aligns with the full-forward reference.
  - The existing target-only baseline uses repeated single-token cached appends.
  - On SmolLM2, that repeated single-token cache path drifts enough over time to change a greedy argmax at later steps.
  - Therefore the new speculative verifier and the current target-only baseline are no longer measuring the exact same decoding kernel.

## Exact Full-Forward Baseline Recheck
- Updated the target-only reference path so `decode.target_verify_mode: cached_batched`
  now selects an exact/full-forward baseline instead of the session-based incremental cache path.
- Added an explicit adapter hook for exact full-forward next-token logits:
  - `ModelAdapter.full_forward_next_token_logits(...)`
  - `HFModelAdapter.full_forward_next_token_logits(...)`
- New benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_170501.json`
- Benchmark summary with the exact/full-forward target-only baseline:
  - target-only:
    - reference kernel: `exact_full_forward`
    - wall time: `1.704 s`
    - throughput: `37.606 tok/s`
    - target calls: `64`
  - speculative:
    - wall time: `5.804 s`
    - throughput: `11.041 tok/s`
    - target calls: `38`
    - draft calls: `117`
    - acceptance rate: `0.6`
    - tokens per target call: `1.684`
  - comparison:
    - target call reduction: `40.625%`
    - speedup vs exact target-only baseline: `0.294x`
- Correctness recheck against the new exact baseline still showed:
  - `token_ids_match = false`
  - `generated_text_match = false`
  - `full_text_match = false`
- Updated root-cause conclusion:
  - the old kernel-mismatch explanation is no longer sufficient after switching the baseline
  - the current speculative decoder still uses the exact-sampling rejection path
  - on rejection, it emits `argmax(max(0, p - q))` under `strategy: greedy`
  - target-only greedy emits `argmax(p)`
  - these are not the same decision rule, so pathwise equality with greedy target-only is not guaranteed even when the target verify kernel is aligned
- Concrete local evidence:
  - first divergence was observed at generated token index `44`
  - in round `11`, the first two proposed tokens were accepted, the third proposal had `acceptance_probability = 0.0`, and the correction token became `6330`
  - the exact target-only greedy token at that position was `5972`

## Greedy Deterministic Verify/Correct
- Split `sampling.strategy: greedy` onto a dedicated deterministic target-verify path:
  - accept iff `draft_token == argmax(target_logits)`
  - reject by emitting `argmax(target_logits)` directly
  - do not draw uniform randomness on greedy rejection rounds
- For the `cached_batched` greedy path, refresh the committed target session from the
  full committed prefix after each emitted correction/extra token.
- Rationale:
  - this removes the old stochastic rejection branch from greedy decoding
  - and it prevents cross-round drift from repeated single-token cached appends on the
    SmolLM2 target session
- Validation:
  - `ruff check src/specdec tests` passed
  - `pytest tests` passed with `16 passed`
- Single-run correctness check on the SmolLM2 pair:
  - `token_ids_match = true`
  - `generated_text_match = true`
  - `full_text_match = true`
  - `speculative_target_calls = 32`
- New benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_174354.json`
- Benchmark summary:
  - target-only:
    - reference kernel: `exact_full_forward`
    - wall time: `1.669 s`
    - throughput: `38.452 tok/s`
    - target calls: `64`
  - speculative:
    - wall time: `4.777 s`
    - throughput: `13.403 tok/s`
    - target calls: `32`
    - draft calls: `93`
    - acceptance rate: `0.765625`
    - tokens per target call: `2.0`
  - comparison:
    - correctness: exact match restored
    - target call reduction: `50%`
    - speedup vs exact target-only baseline: `0.349x`
- Practical interpretation:
  - the custom speculative path is still slower in wall-clock on this stack
  - but it is now comparing against the intended exact/full-forward reference
  - and greedy correctness is restored while reducing target calls more aggressively

## HF StaticCache Spike
- Added HF-native runtime knobs so each model can independently choose:
  - `cache_implementation`
  - `max_cache_len`
  - `compile_enabled`
  - related compile config fields
- Added draft-only spike config:
  - `configs/smollm2_pair_static_draft.example.yaml`

### Important Caveat: StaticCache Is Not Rewindable Enough For This Decoder
- The first implementation attempt treated HF `StaticCache` as rewindable because the
  cache object exposes `crop()`.
- Real run-time validation showed that this is misleading for speculative decoding:
  - the underlying `StaticLayer` does not implement the crop path we need
  - calling speculative rewind against static cache fails with:
    - `AttributeError: 'StaticLayer' object has no attribute 'crop'`
- Engineering fix:
  - static-cache sessions are now marked as non-rewindable
  - target cached-batched verify therefore still needs the validated dynamic-cache path
  - the static spike is currently meaningful only on the draft side

### Current Outcome On SmolLM2
- Reliable benchmark artifacts:
  - dynamic reference:
    - `outputs/benchmarks/benchmark_20260321_220606.json`
  - static-draft spike:
    - `outputs/benchmarks/benchmark_20260321_220736.json`
- Reliable profile artifact:
  - `outputs/profiles/profile_20260321_220839.json`
- Result:
  - correctness stayed exact
  - speculative target calls stayed reduced
  - but wall-clock got worse:
    - dynamic speculative: `2.226 s`
    - static-draft speculative: `2.901 s`

### Current Interpretation
- `StaticCache` alone is not enough on the present HF eager stack.
- The remaining promising HF-native path would be:
  - make `torch.compile` actually work in this environment
  - or redesign the proposal/runtime path more aggressively than a pure cache swap
