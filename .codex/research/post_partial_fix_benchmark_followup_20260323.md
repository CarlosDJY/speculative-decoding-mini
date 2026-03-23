# Post-Partial-Fix Benchmark Follow-Up (2026-03-23)

## Goal

Re-evaluate the current prompt-set benchmark after landing the narrow live
extra-row refresh repair in:

- `src/specdec/decoder.py`
- commit `4dc03f7`

This follow-up is meant to answer a practical question:

- after the partial correctness repair, how do the current speculative variants
  perform now, both in correctness and in wall-clock, relative to target-only?

## Scope

I evaluated two lines separately because the shared-process compare runner
requires matching runtime/model settings across compared configs:

1. legacy old-mainline prompt-set compare
2. current maintained compiled/static prompt-set compare

Both runs used:

- prompt file:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`
- `warmup_runs = 1`
- `repeat_runs = 3`
- `local_files_only = true`
- primary target-only reference kernel:
  - `exact_full_forward`

## Artifacts

### Legacy old-mainline after partial fix

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_post_partial_fix_legacy/benchmark_proposal_policy_prompt_set_compare_20260323_105724_421256.json`

Compared variants:

- heuristic
- gain_vs_stop
- runtime_aligned

### Current maintained compiled/static line after partial fix

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_post_partial_fix_compiled_static/benchmark_proposal_policy_prompt_set_compare_20260323_110559_556943.json`

Compared variants:

- heuristic
- quality_aware_best_total

## Results

### Legacy old-mainline

- target-only:
  - wall time:
    - `1.748731 s`
  - throughput:
    - `36.7922 tok/s`
  - target calls:
    - `64`

- `gain_vs_stop`:
  - wall time:
    - `1.785269 s`
  - throughput:
    - `36.0555 tok/s`
  - target calls:
    - `45`
  - draft calls:
    - `39`
  - acceptance:
    - `0.7686`
  - exact correctness:
    - `8 / 10`
  - incremental-cached correctness:
    - `3 / 10`

- `runtime_aligned`:
  - wall time:
    - `1.887572 s`
  - throughput:
    - `34.1620 tok/s`
  - target calls:
    - `44`
  - draft calls:
    - `44`
  - acceptance:
    - `0.7349`
  - exact correctness:
    - `8 / 10`
  - incremental-cached correctness:
    - `3 / 10`

- heuristic:
  - wall time:
    - `2.011678 s`
  - throughput:
    - `32.0338 tok/s`
  - target calls:
    - `41`
  - draft calls:
    - `49`
  - acceptance:
    - `0.7001`
  - exact correctness:
    - `8 / 10`
  - incremental-cached correctness:
    - `4 / 10`

Ranking:

1. `gain_vs_stop`
2. `runtime_aligned`
3. `heuristic`

### Current maintained compiled/static line

- target-only:
  - wall time:
    - `1.742942 s`
  - throughput:
    - `36.8355 tok/s`
  - target calls:
    - `64`

- `quality_aware_best_total`:
  - wall time:
    - `2.005139 s`
  - throughput:
    - `32.1536 tok/s`
  - target calls:
    - `40`
  - draft calls:
    - `49`
  - acceptance:
    - `0.6841`
  - exact correctness:
    - `7 / 10`
  - incremental-cached correctness:
    - `3 / 10`

- heuristic:
  - wall time:
    - `2.051879 s`
  - throughput:
    - `31.4346 tok/s`
  - target calls:
    - `41`
  - draft calls:
    - `49`
  - acceptance:
    - `0.6951`
  - exact correctness:
    - `8 / 10`
  - incremental-cached correctness:
    - `4 / 10`

Ranking:

1. `quality_aware_best_total`
2. heuristic

## Main Takeaways

### 1. The partial fix improved exact prompt-set correctness on the old-mainline benchmark

The new post-fix legacy compare now shows:

- heuristic:
  - `8 / 10`
- `gain_vs_stop`:
  - `8 / 10`
- `runtime_aligned`:
  - `8 / 10`

That is materially better than the earlier `6 / 10` exact-baseline picture.

The repair is therefore real and visible in the normal prompt-set benchmark, not
only in the narrow follow-up probe script.

### 2. The fix did not flip the wall-clock outcome against target-only

The best post-fix result among the tested variants here is still:

- legacy `gain_vs_stop`
  - `1.785269 s`

But target-only is still faster:

- `1.748731 s`

So after the partial repair, the best tested speculative variant on this
prompt-set is now close to parity, but still slower than target-only.

### 3. The current maintained compiled/static line is still behind both target-only and the legacy winner

On the compiled/static mainline compare:

- best speculative:
  - `quality_aware_best_total`
  - `2.005139 s`
- target-only:
  - `1.742942 s`

So the maintained compiled/static line remains clearly slower than target-only on
this prompt-set, and also slower than the legacy `gain_vs_stop` result.

### 4. Exact correctness and wall-clock are not currently aligned across all variants

The compiled/static controller slightly beats compiled/static heuristic in
wall-clock:

- `2.051879 s -> 2.005139 s`

But it also drops exact correctness by one prompt:

- `8 / 10 -> 7 / 10`

So the current maintained controller is not yet the cleanest choice if the goal
is to measure performance only after the partial correctness repair.

### 5. Incremental-cached agreement is still much worse than exact-full-forward agreement

Across both compares, speculative variants still agree with
`incremental_cached` on only:

- `3 / 10`
- or `4 / 10`

This remains consistent with the broader repository conclusion:

- the exact/full-forward reference is the only unambiguous primary benchmark
  reference on this HF-native path
- incremental-cached behavior still exposes unresolved divergence

## Current Honest Status

After the narrow extra-row refresh repair:

- exact correctness improved meaningfully on the prompt-set benchmark
- wall-clock did not meaningfully improve
- the best tested speculative point is now close to target-only, but still slower
- the maintained compiled/static controller line remains slower and slightly less
  exact than the compiled/static heuristic baseline

## Suggested Next Interpretation

If we return to the main optimization thread, the most evidence-based framing is:

- correctness work:
  - remaining mismatch set is now smaller and more specific:
    - `prompt_3`
    - `prompt_10`
- performance work:
  - the current bottleneck is still not fully solved by the partial fix
  - we should continue to treat runtime structure and proposal economics as the
    main wall-clock limiter, not the already-fixed extra-row drift case
