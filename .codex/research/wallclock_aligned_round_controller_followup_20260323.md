# Wall-Clock Aligned Round Controller Follow-Up 2026-03-23

## Why This Iteration

We wanted to push the learned total-length controller in two concrete ways:

1. train it against a target that is closer to real wall-clock behavior, not
   just the older utility proxy
2. strengthen the acceptance / quality side of the feature set so the selector
   can decide round length without quietly giving the benefit back through extra
   target verify work

This note captures both the implementation and the first real-model read-back.

## What Changed

### 1. New target mode: `runtime_aligned`

The learned total-length path now supports three fitting targets:

- `utility_proxy`
- `gain_vs_stop`
- `runtime_aligned`

`runtime_aligned` keeps the existing emitted-token value proxy, but replaces the
cost side with more realistic observed runtime where we can measure it:

- future draft continuation cost uses per-step continuation append runtime from
  the collected round trace
- target verify cost uses the measured cached-batched verify runtime when the
  candidate length matches the realized full proposal length
- when a measured runtime is unavailable, we fall back to the configured cost
  schedule instead of failing open

This lets us keep the runtime interface stable while making the offline target
less detached from the maintained HF-native execution path.

### 2. Better feature coverage for acceptance / quality

The total-length feature builder now includes several more direct signals:

- observed acceptance residuals versus prior in probability space
- observed acceptance residuals versus prior in logit space
- future-only marginal acceptance mean
- future-only cumulative acceptance mean
- expected emitted-token gain versus stop
- verify-cost efficiency style features already aligned to the stop candidate

The practical goal is to help the selector see not just "how likely is the next
token", but also "how much useful acceptance remains in the tail relative to the
extra verify cost".

### 3. Real timing collection from the decoder

The decoder can now optionally collect controller-training timings during trace
generation:

- `draft_token_continuation_runtimes_ms`
- `target_verify_runtime_ms`

These timings are only gathered when explicitly requested for fitting, so the
normal benchmark and runtime paths do not pay the synchronization overhead by
default.

### 4. Offline fitting / CLI / config wiring

The new target mode is fully threaded through:

- `fit_learned_round_controller_total_length(...)`
- benchmarking’s learned-controller fitting entrypoint
- CLI option `--total-length-target-mode`

For `runtime_aligned`, benchmarking now enables timing collection
automatically.

## Correctness / Engineering Fixes

During this pass we also fixed an important accounting issue in the older
realized utility helper:

- future draft append cost is now counted from the current observed prefix,
  rather than implicitly from the start of the original round

That matters whenever `observed_count > 1`, and it would otherwise distort the
offline label even before we added runtime-aware timing.

## Tests Added

Focused coverage was added for:

- richer total-length feature encoding
- fallback runtime-aligned labels when only configured costs exist
- measured runtime-aligned labels when trace timings are present
- artifact training summary behavior for `runtime_aligned`

Validation run:

```text
pytest -q         -> 160 passed
ruff check ...    -> clean
```

## Real-Model Fitting Read-Back

### Setup

- draft: `HuggingFaceTB/SmolLM2-135M`
- target: `HuggingFaceTB/SmolLM2-1.7B`
- runtime: HF-native transformers
- verify path: `cached_batched`
- fitting prompts: `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`
- prompt count: `10`
- runs per prompt: `1`
- model type: `mlp`

Shared cost inputs:

- `proposal_cost_model_draft_append_ms = 27.39`
- `proposal_cost_model_future_token_value_ms = 42.0`
- `proposal_cost_model_target_verify_ms_by_proposal_length = [18.4525, 25.9525]`

### Gain-vs-Stop fit

Artifact:

- `outputs/analysis/round_controller_target_mode_gain_vs_stop_20260323/learned_round_controller_artifact_20260323_074112_439056.json`

Key metrics:

- example count: `572`
- validation selection accuracy: `0.577465`
- validation policy gain: `-0.673099 ms`
- validation regret: `4.178028 ms`
- timed target verify rounds collected: `0`

Interpretation:

- this target still learns something, but on this dataset it is not yet
  choosing candidates that improve the validation objective on average

### Runtime-Aligned fit

Artifact:

- `outputs/analysis/round_controller_target_mode_runtime_aligned_20260323/learned_round_controller_artifact_20260323_074154_281204.json`

Key metrics:

- example count: `572`
- validation selection accuracy: `0.661972`
- validation policy gain: `1.249841 ms`
- validation regret: `7.055987 ms`
- timed target verify rounds collected: `291`

Interpretation:

- relative to `gain_vs_stop`, the wall-clock-aligned target materially improved
  offline selection accuracy and turned validation policy gain from negative to
  positive
- regret is still high, which suggests the selector is still missing some
  structure and occasionally picks the wrong side hard

## Real-Model Proposal-Policy Compare

### Compare setup

- heuristic config:
  - `proposal_logit_gap_threshold = 1.0`
- round-controller config:
  - learned total-length controller using the new runtime-aligned artifact
- prompt:
  - `"Speculative decoding is"`
- interleaved measurement:
  - warmup `1`
  - repeat `5`

Output:

- `outputs/analysis/runtime_aligned_policy_compare_20260323/benchmark_proposal_policy_compare_20260323_074354_641885.json`

### Results

- target-only:
  - wall time: `1.656552 s`
  - tokens/s: `39.329998`
- heuristic:
  - wall time: `1.712834 s`
  - tokens/s: `37.425824`
  - target calls: `28`
  - draft calls: `40`
  - acceptance: `95.00%`
- runtime-aligned round controller:
  - wall time: `1.667994 s`
  - tokens/s: `38.450689`
  - target calls: `29`
  - draft calls: `40`
  - acceptance: `92.50%`

Controller vs heuristic:

- wall time saved: `0.044839 s`
- tokens/s ratio: `1.027384`
- target calls saved: `-1`
- draft calls added: `0`
- paired-cycle delta mean: `-0.044839 s`
- correctness: exact match against target-only on this compare run

### What this means

This is an interesting result:

- the runtime-aligned controller did **not** reduce target calls versus the
  heuristic on this prompt
- but it still slightly improved wall-clock

So the benefit here is not "fewer verify invocations" in a simplistic sense.
Instead, the learned selector appears to be trading off round shape and
acceptance behavior in a way that is a bit cheaper overall on this maintained
path, even though the raw target-call count is slightly worse.

That is exactly the kind of behavior the old proxy target could miss.

## Current Bottom Line

At this point we have evidence for three things:

1. the new `runtime_aligned` target is implemented cleanly and validated
2. it improves offline learned-selection quality on the maintained SmolLM2
   dataset relative to `gain_vs_stop`
3. it can translate into a small but real wall-clock improvement over the
   current heuristic in an interleaved real-model compare

## What Is Still Not Solved

- the controller is still slower than the target-only baseline on this prompt
- validation regret remains large, so the selector still misses obvious oracle
  wins
- the current compare benchmark is still single-prompt; it is good for
  high-signal A/B checking, but not yet a strong cross-prompt wall-clock claim

## Best Next Steps

1. Upgrade proposal-policy compare from single prompt to a prompt-set runner so
   the wall-clock claim is not anchored on one text.
2. Feed more direct runtime-sensitive features into the selector, especially
   candidate verify-cost schedule shape versus expected future-token value.
3. Consider moving from the current pointwise regression target to a direct
   pairwise / listwise ranking objective across candidate lengths within a
   decision, since the runtime controller is fundamentally a per-decision
   chooser.
