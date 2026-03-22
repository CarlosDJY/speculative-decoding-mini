# Performance Profiling Notes

## Goal

The current SmolLM2 speculative path is correctness-aligned with the exact/full-forward
target-only baseline, but it is still slower in wall-clock. The purpose of this note is
to record the first profiling pass that breaks the wall-clock into concrete internal
steps instead of relying on intuition.

## Tooling Added

- New module:
  - `src/specdec/profiling.py`
- New CLI command:
  - `python -m specdec.cli profile-config --config ...`
- Key idea:
  - profiling is opt-in
  - a decorator records call count, total wall time, and self wall time
  - nested timings are handled so parent functions exclude child time in `self_wall_time_sec`
  - CUDA synchronization is only forced on GPU-forward leaf calls such as
    `hf.forward_causal_lm(...)`, so the profile is much more meaningful than plain
    `perf_counter()` around asynchronous GPU launches

## Profile Run

- Config:
  - `configs/smollm2_pair.example.yaml`
- Mode:
  - `both`
- Warmup:
  - `1`
- Artifact:
  - `outputs/profiles/profile_20260321_180136.json`

## Important Reading Note

These profiling wall-clock numbers are diagnostic numbers, not replacement benchmark
numbers. They are expected to be a bit slower than the ordinary benchmark because the
profiler forces CUDA synchronization on leaf forward calls to obtain meaningful
step-level timings.

## Target-Only Findings

- Wall time:
  - `1.926 s`
- Target calls:
  - `64`
- Draft calls:
  - `0`
- Top steps:
  - `hf.forward_causal_lm`
    - `64` calls
    - `1840.752 ms`
    - `95.56%` of wall time
  - `hf.adapter.full_forward_next_token_logits`
    - `64` calls
    - `1872.587 ms` total
    - only `22.008 ms` self time
  - `sampling.sample_token`
    - `64` calls
    - `30.799 ms`
  - `sampling.distribution_from_logits`
    - `64` calls
    - `17.653 ms`

### Interpretation

- The target-only exact baseline is dominated almost entirely by repeated full forwards.
- CPU-side sampling overhead exists, but it is tiny relative to model forward time.
- There is no surprising Python bottleneck on the target-only path; the model forward is
  the wall-clock story.

## Speculative Findings

- Wall time:
  - `5.067 s`
- Target calls:
  - `32`
- Draft calls:
  - `93`
- Acceptance rate:
  - `0.765625`
- Top steps:
  - `hf.forward_causal_lm`
    - `125` calls
    - `4835.014 ms`
    - `95.42%` of wall time
  - `decoder.propose`
    - `16` calls
    - `2674.492 ms` total
    - `52.78%` of wall time
  - `hf.session.append_token`
    - `92` calls
    - `3874.800 ms` total
    - only `36.638 ms` self time
  - `decoder.advance_draft_after_rejection`
    - `7` calls
    - `905.141 ms` total
  - `hf.adapter.start_session`
    - `17` calls
    - `544.432 ms` total
  - `hf.session.append_tokens`
    - `16` calls
    - `488.612 ms` total
  - `hf.session.fork`
    - `16` calls
    - `75.383 ms` self time

### Interpretation

- The speculative path is still dominated by GPU forwards; this is not a case where a
  tiny Python helper is mysteriously eating the runtime.
- The biggest reason speculative is slower is simple:
  - `target-only` performs `64` forwards
  - `speculative` performs about `125` forwards in total across target and draft work
- Even though target calls were cut in half, the draft model adds enough extra forward
  work that total forward time still becomes much larger than the baseline.

## Concrete Bottleneck Breakdown

The first profiling pass suggests four major cost buckets:

1. Draft proposal forward cost
   - represented mainly by `decoder.propose` and nested `hf.session.append_token`
   - this is the largest speculative-only bucket

2. Draft replay after rejection
   - represented by `decoder.advance_draft_after_rejection`
   - every rejection causes additional draft-session advancement work

3. Target session rebuild cost
   - represented by `hf.adapter.start_session`
   - this comes from the current correctness-preserving greedy path that refreshes the
     committed target session from the full prefix after committed correction/extra tokens

4. Batched target verify cost
   - represented by `hf.session.append_tokens`
   - this is not free, but it is much smaller than the total draft-side cost

## What This Means

The current wall-clock gap is not mainly caused by:

- `sampling.distribution_from_logits`
- `sampling.sample_token`
- `rewind`
- small Python bookkeeping

The current wall-clock gap is mainly caused by:

- too many total forwards on the speculative path
- especially draft forwards and rejection-driven replay work
- plus some correctness-preserving target-session refresh overhead

## Next Optimization Directions

Based on this first profile, the most promising next directions are:

1. Reduce draft-side forward count
   - especially the replay cost after rejection

2. Reduce or amortize target-session rebuilds
   - if we can preserve correctness while avoiding frequent `start_session(...)`, that is
     one of the clearest remaining sources of overhead

3. Revisit the proposal strategy itself
   - better acceptance can reduce both rejection replay and wasted draft work

4. Consider a backend/runtime better suited to batched verify and prefix-cache reuse
   - especially if the long-term goal is real wall-clock speedup instead of just fewer
     target calls

## 2026-03-22 Addendum: Delayed Logit-Gap Activation

This addendum records a follow-up experiment after the probability-based early-stop
signal had already been replaced by the cheaper logit-gap signal.

### Change Under Test

- New decode control:
  - `proposal_logit_gap_start_step`
- Intended effect:
  - do not compute `top1 - top2` on the earliest proposal steps
  - keep the cheap `argmax` path until proposal depth reaches the configured start step

### Why This Was Worth Testing

- The previous heuristic cleanup removed the `logsumexp` tax, but the draft path was
  still paying for `topk(..., k=2)` whenever the logit-gap heuristic was enabled.
- If many rounds stop after the first uncertain draft token, delaying the signal could
  in principle keep most of the draft-saving effect while reducing the heuristic's own
  compute overhead.

### Artifacts

- Immediate activation profile:
  - `outputs/profiles/profile_20260322_064515.json`
- Delayed activation profile:
  - `outputs/profiles/profile_20260322_064640.json`
- Immediate activation benchmark:
  - `outputs/benchmarks/benchmark_20260322_064805.json`
- Delayed activation benchmark:
  - `outputs/benchmarks/benchmark_20260322_064825.json`

### Profile Delta

- Common config:
  - `gamma = 2`
  - `proposal_logit_gap_threshold = 1.0`
  - SmolLM2 maintained path:
    - draft static cache + `cudagraphs`
    - target dynamic cache + cached-batched verify

- `start_step = 1`
  - wall time:
    - `1.761 s`
  - `draft_model_calls = 41`
  - `target_model_calls = 29`
  - `decoder.greedy_proposal_logit_gap`
    - `41 calls`
    - `20.1 ms`
  - `decoder.propose`
    - `442.1 ms`
  - `hf.session.append_token`
    - `13 calls`
    - `324.3 ms`
  - `hf.cudagraphs_decode.thin_forward`
    - `16 calls`
    - `392.1 ms`

- `start_step = 2`
  - wall time:
    - `4.015 s`
  - `draft_model_calls = 49`
  - `target_model_calls = 26`
  - `decoder.greedy_proposal_logit_gap`
    - `24 calls`
    - `56.9 ms`
  - `decoder.propose`
    - `1329.6 ms`
  - `hf.session.append_token`
    - `24 calls`
    - `1131.4 ms`
  - `hf.cudagraphs_decode.thin_forward`
    - `26 calls`
    - `1162.1 ms`

### Interpretation of the Profile Delta

- The heuristic was called less often:
  - `41 -> 24` calls
- But the delayed path moved much closer to the "no early stop" proposal behavior:
  - `draft_model_calls = 41 -> 49`
  - `target_model_calls = 29 -> 26`
- On this stack, the extra real draft decode work is much more expensive than the
  saved signal work.
- An important profiling caveat also showed up clearly:
  - once the decoder performs more small append/forward calls, the profiling path adds
    more synchronization/bookkeeping overhead as well
  - therefore the profiled slowdown for `start_step = 2` is larger than the
    non-profiled benchmark slowdown

### Benchmark Read

- `start_step = 1`
  - target-only:
    - `1.689 s`
  - speculative:
    - `2.284 s`
  - `target_call_reduction_ratio = 54.69%`

- `start_step = 2`
  - target-only:
    - `1.430 s`
  - speculative:
    - `1.791 s`
  - `target_call_reduction_ratio = 59.38%`

- Both variants remained exactly correct against target-only.

### What We Learned

- Reducing the heuristic's own compute frequency is not enough to solve the wall-clock
  problem.
- The dominant tradeoff is still:
  - save a few target verifies
  - pay for more draft single-token decode work
- That makes the next optimization target clearer:
  - reduce the runtime cost of `hf.session.append_token` /
    `hf.cudagraphs_decode.thin_forward`
  - or reduce the number of draft append steps without giving back too much target work

## Code vs Natural Cost Classification

This section answers a more careful engineering question than "what is slow?":
which costs are expected on this algorithm/runtime path, and which ones look like
avoidable implementation-level overhead in the current code.

### 1. Costs That Are Fundamentally Expected

- Model forward time dominating wall-clock
  - This is expected on both paths.
  - `target-only` spends about `95.56%` of wall time in `hf.forward_causal_lm`.
  - `speculative` spends about `95.42%` of wall time in the same leaf forward call.
  - Conclusion:
    - the main story is GPU inference work, not Python bookkeeping.

- Batched target verify is not free
  - `hf.session.append_tokens` still costs about `488.6 ms` total across `16` rounds.
  - That is normal: speculative decoding does not remove target verification; it tries
    to amortize it over multiple proposed tokens.
  - So a non-trivial verify cost is expected even in a "good" implementation.

- Running the draft model is real extra work
  - The speculative path performs `93` draft calls on top of `32` target calls.
  - Even if target calls are reduced, speculative cannot win wall-clock unless the
    draft-side work is cheap enough relative to the saved target work.

- Small draft models are not guaranteed to be cheap in eager single-token decode
  - In this profile, `hf.session.append_token` averages about `42.1 ms` per call,
    while the target-only exact/full-forward baseline averages about `29.3 ms` per
    call for `hf.adapter.full_forward_next_token_logits`.
  - Interpretation:
    - this suggests the current `transformers` eager runtime is paying a large
      fixed latency per decode step, so a smaller draft model does not automatically
      translate into proportionally smaller wall time.
  - This is an inference from the profile rather than a directly instrumented
    per-model measurement, but it matches the observed timings.

### 2. Costs That Are Intentional Correctness Taxes

- Target session refresh after committed correction/extra tokens
  - Code:
    - `src/specdec/decoder.py`, `_advance_target_session_after_commit(...)`
  - Current behavior:
    - on the greedy + cached-batched path, the implementation rebuilds the target
      session via `self.target_model.start_session(full_ids)` instead of trusting
      repeated cached single-token appends.
  - Why it exists:
    - earlier probes showed drift across rounds on the SmolLM2 cached-batched path
      when the next round relied on repeated single-token appends.
  - Profile impact:
    - `decoder.advance_target_after_commit`: `464.7 ms`
    - nested `hf.adapter.start_session`: `544.4 ms` overall
  - Conclusion:
    - this is expensive, but it is not accidental waste; it is a deliberate
      correctness-preserving workaround on the current backend/model path.

- CPU / float64 probability path
  - Code:
    - `src/specdec/adapters/hf.py`, `_extract_next_token_logits(...)`
    - `src/specdec/adapters/hf.py`, `HFModelSession.append_tokens(...)`
    - `src/specdec/sampling.py`, `Sampler.distribution_from_logits(...)`
  - Current behavior:
    - logits are detached to CPU and converted to `float64` before downstream
      probability logic.
  - Why it exists:
    - it keeps the probability math and correctness/debugging path simple and
      stable across adapters.
  - Profile impact:
    - small relative to forward time in this run.
  - Conclusion:
    - this is a mild implementation tax, but not the root cause of the current
      multi-second slowdown.

### 3. Costs That Look Like Real Optimization Targets

- Draft replay after rejection
  - Code:
    - `src/specdec/decoder.py`, `_advance_draft_session_after_rejection(...)`
  - Current behavior:
    - after a rejection, the committed `draft_session` replays all accepted draft
      tokens and then appends the correction token.
  - Why it is suspicious:
    - those accepted draft tokens were already traversed on `proposal_session`
      during `_propose(...)`.
    - this means rejection rounds pay additional draft forwards to "catch up" the
      committed draft session.
  - Profile impact:
    - `decoder.advance_draft_after_rejection`: `905.1 ms` across only `7` calls.
  - Conclusion:
    - this is the clearest implementation-level waste and should be a top
      optimization target.

- Proposal-session fork by deep-copying the KV cache
  - Code:
    - `src/specdec/adapters/hf.py`, `HFModelSession.fork(...)`
  - Current behavior:
    - `copy.deepcopy(self._past_key_values)` is used every proposal round.
  - Why it is suspicious:
    - deep-copying a growing KV cache is not algorithmically fundamental; it is a
      convenience implementation for session isolation.
    - its cost will likely scale with context length and cache size.
  - Profile impact in the current run:
    - only about `75.4 ms` total, so it is not the primary culprit right now.
  - Conclusion:
    - this is a secondary optimization target, especially for longer prompts or
      larger decode lengths.

- Too many total forward launches on the speculative path
  - Current behavior:
    - `target-only`: `64` total forwards
    - `speculative`: `125` total forwards
  - Why it matters:
    - the speculative path currently reduces target calls but still launches far
      more total forwards because proposal generation and rejection recovery are
      both expensive.
  - Conclusion:
    - this is the top system-level optimization target.
    - If we do not reduce total forward launches, speculative will remain slower
      even if target-call metrics look better.

### 4. What Does Not Look Worth Chasing First

- `sampling.distribution_from_logits`
- `sampling.sample_token`
- `hf.prepare_input_ids`
- `hf.session.rewind`

These are all measurable, but their contribution is tiny relative to GPU forward
time. Optimizing them first would likely improve code complexity more than runtime.

## Optimization Priority After This Analysis

Given the current evidence, the best optimization order is:

1. Eliminate or greatly reduce draft replay after rejection
   - The ideal direction is to reuse proposal-side cached state instead of replaying
     accepted tokens on the committed draft session.

2. Re-measure total forward count and wall-clock
   - If speculative is still slower, quantify how much of the gap remains after the
     replay tax is removed.

3. Revisit target-session refresh cost
   - Only after draft replay is improved should we try to remove or amortize the
     correctness-preserving `start_session(full_ids)` refresh.
   - This step is higher risk because it touches correctness.

4. Consider a more decode-optimized runtime if needed
   - If eager `transformers` still leaves the draft side latency-bound, the next
     ceiling is likely the runtime/backend rather than Python control flow.

## First Optimization Pass: Reuse Proposal Cache On Rejection

The first follow-up optimization targeted the highest-confidence implementation waste:
replaying accepted draft tokens after a rejection.

### Change

- Updated `SpeculativeDecoder._propose(...)` to return a per-step draft-logit history.
- Updated `SpeculativeDecoder._advance_draft_session_after_rejection(...)` so that,
  when the proposal-side session supports rewind, it:
  - rewinds the `proposal_session` back to the accepted prefix
  - reuses the cached proposal-side state
  - appends only the correction token
- The old replay behavior remains as a fallback for non-rewindable sessions.

### Correctness Status

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`19 passed`)
- Added a regression test that locks in the lower draft-call count for the toy
  rewindable rejection path.

### Artifacts

- New benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_182253.json`
- New profile artifact:
  - `outputs/profiles/profile_20260321_182337.json`

### Observed Effect

- Draft model calls dropped:
  - before: `93`
  - after: `80`
- Total forward calls in the profiled speculative path dropped:
  - before: `125`
  - after: `112`
- Rejection recovery time dropped sharply:
  - `decoder.advance_draft_after_rejection`
    - before: `905.1 ms`
    - after: `354.7 ms`

### What Improved

- The targeted implementation waste was real.
- Reusing the proposal-side cache successfully removed a meaningful amount of
  rejection-driven draft work.
- The optimization is therefore worth keeping.

### What Did Not Improve Enough

- Wall-clock is still much worse than target-only.
- In the new profile, speculative still spends about `95.04%` of time in
  `hf.forward_causal_lm`.
- The remaining large buckets are now:
  - `decoder.propose`: `3141.7 ms`
  - `hf.session.append_token`: `3775.0 ms` total across `79` calls
  - `hf.adapter.start_session`: `612.8 ms`
  - `decoder.advance_target_after_commit`: `522.9 ms`

### Interpretation

- This confirms that the rejection replay tax was only one piece of the gap.
- After removing much of that waste, the deeper limitation is still the total
  latency of eager decode forwards on the current runtime path.
- The next most likely high-value direction is to reduce correctness-preserving
  target-session rebuilds, or to move to a runtime/back-end where draft-side
  single-token decode latency is much lower.

## Second Optimization Pass: Defer The Committed Target Token

The next optimization targeted the remaining correctness-preserving target-session
refresh cost on the greedy cached-batched path.

### Change

- Added a deferred target-token flow in `SpeculativeDecoder.generate(...)`.
- New behavior:
  - after a committed correction or extra token, do **not** immediately materialize
    that token into the target session
  - instead, carry it as deferred state into the next round
  - prepend that deferred token to the next round's `target_session.append_tokens(...)`
    continuation
- New helper points:
  - `SpeculativeDecoder._prepare_target_cached_batched_round(...)`
  - `SpeculativeDecoder._advance_target_session_after_commit(...)`
- Rationale:
  - this keeps the target path on the already-probed SmolLM2 multi-token cached-verify
    behavior
  - and removes the extra round-end `start_session(full_ids)` forward that had been
    used as the correctness workaround

### Correctness Status

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`20 passed`)
- Added a batched-count toy regression test so the deferred greedy path must reduce
  target-call accounting to:
  - one initial target session start
  - plus one cached-batched verify call per speculative round

### Artifacts

- New profile artifact:
  - `outputs/profiles/profile_20260321_184059.json`
- New single-run benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_184008.json`
- New repeat-3 benchmark artifact:
  - `outputs/benchmarks/benchmark_20260321_184226.json`

### Observed Effect

Compared with the previous profile after the draft replay optimization:

- Target model calls dropped again:
  - before: `32`
  - after: `17`
- Total profiled forward calls dropped again:
  - before: `112`
  - after: `97`
- `hf.adapter.start_session` almost disappeared from the hot path:
  - before: `17` calls, `612.8 ms`
  - after: `2` calls, `68.5 ms`
- `decoder.advance_target_after_commit` became negligible:
  - before: `522.9 ms`
  - after: `0.071 ms`
- Speculative profile wall-clock improved:
  - before: `5.166 s`
  - after: `4.231 s`

### What Improved

- The target-side correctness tax was real and removable without losing exact
  correctness on the current SmolLM2 greedy cached-batched path.
- The custom speculative path now reduces target calls very aggressively:
  - `64 -> 17`
  - target-call reduction: `73.4375%`
- `tokens_per_target_call` improved from `2.0` to about `3.765`.

### What Still Limits Wall-Clock

- Even after removing the target refresh bottleneck, speculative is still dominated by
  total forward cost:
  - `hf.forward_causal_lm`: about `94.30%` of wall time
- The new largest remaining buckets are:
  - `decoder.propose`: `2900.0 ms`
  - `hf.session.append_token`: `3474.8 ms` total across `79` calls
  - `hf.session.append_tokens`: `509.9 ms`
- Interpretation:
  - the bottleneck has now shifted even more clearly to draft-side proposal cost
  - especially eager single-token decode latency on the draft path

### Benchmark Reading Note

- The real-model benchmark still shows speculative slower than target-only.
- However, the repeat-3 benchmark also showed substantial run-to-run variance,
  especially on the target-only baseline:
  - target-only wall-time std: about `0.852 s`
  - speculative wall-time std: about `0.650 s`
- Because of that variance, the profile comparison is currently the cleaner signal for
  measuring the effect of this optimization pass.

### Updated Optimization Priority

After the deferred target-token optimization, the next most promising direction is:

1. Reduce draft proposal latency and/or draft forward count
2. Re-examine `HFModelSession.fork()` deep-copy cost for longer contexts
3. If draft-side eager latency remains dominant, consider moving the runtime path to a
   more decode-optimized backend rather than continuing to micro-optimize Python logic

## Second Optimization Pass: Defer The Committed Target Token

The next follow-up optimization targeted the remaining correctness tax on the target
side: `start_session(full_ids)` after each committed correction/extra token on the
cached-batched greedy path.

### Change

- Replaced the round-end target refresh with a deferred-target-token invariant:
  - do not immediately materialize the committed target token into the target session
  - keep the session anchored at the exact prefix *before* that token
  - feed the deferred token into the next round's `append_tokens(...)` batched verify
    continuation
- This keeps the target path on the already better-supported multi-token cached-append
  semantics instead of relying on cross-round single-token cached append.

### Correctness Status

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`19 passed`)
- Real-model benchmark correctness remained exact:
  - `token_ids_match = true`
  - `generated_text_match = true`
  - `full_text_match = true`

### Artifacts

- Single-run benchmark:
  - `outputs/benchmarks/benchmark_20260321_183847.json`
- Repeated-run benchmark:
  - `outputs/benchmarks/benchmark_20260321_184026.json`
- Sequential profile:
  - `outputs/profiles/profile_20260321_184159.json`

### Observed Effect

- Target model calls dropped sharply:
  - before: `32`
  - after: `17`
- Tokens per target call increased:
  - before: `2.0`
  - after: about `3.765`
- Target session rebuilds almost disappeared in the sequential profile:
  - `hf.adapter.start_session`
    - before: `17` calls, about `612.8 ms`
    - after: `2` calls, about `109.8 ms`
- `decoder.advance_target_after_commit` became negligible:
  - after: about `0.083 ms`

### What Improved

- The target refresh workaround was successfully removed as a major hotspot.
- The decoder now amortizes more emitted tokens per target call while preserving exact
  correctness on the SmolLM2 cached-batched greedy track.

### What Did Not Improve Enough

- Wall-clock still did not improve enough to beat the earlier speculative path, let
  alone the target-only exact baseline.
- The sequential profile is still dominated by draft-side proposal work:
  - `decoder.propose`: about `4082.2 ms`
  - `hf.session.append_token`: about `4828.4 ms` across `79` calls
- `hf.forward_causal_lm` remains the wall-clock story:
  - `97` calls
  - about `5576.5 ms`
  - about `94.49%` of wall time

### Interpretation

- This experiment confirms that the target refresh cost was real but not primary.
- After removing most of that tax, the dominant remaining bottleneck is still draft-side
  eager single-token decode latency on the current `transformers` path.
- In practical terms:
  - the target side is no longer where the biggest win is hiding
  - the next meaningful speedup must come from reducing draft-side proposal cost or
    moving to a more decode-optimized runtime

## Measurement Cleanup: Single-Process Shared-Model Benchmarks

The next issue was not decoder correctness but measurement quality.

### Problem

- The old `benchmark-config` flow loaded models multiple times across:
  - target-only benchmark
  - speculative benchmark
  - prompt-length measurement
  - correctness measurement
- That made `gamma=2` vs `gamma=4` comparisons noisy because each stage could see
  different allocator state, kernel warm state, and general GPU runtime conditions.

### Change

- Refactored `benchmark_transformers_config(...)` to use:
  - a single process
  - one shared draft model object
  - one shared target model object
  - interleaved measurement order across repeats
- Added a new CLI command:
  - `python -m specdec benchmark-gamma-sweep-config --config ... --gammas 2 --gammas 4`
- Added helper coverage in:
  - `tests/test_benchmarking.py`

### Verification

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`23 passed`)

### New Artifacts

- Controlled gamma sweep:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_191222.json`
- Updated shared-model benchmark:
  - `outputs/benchmarks/benchmark_20260321_191303.json`

### Controlled Gamma Sweep Result

Using the new shared-model interleaved benchmark on the SmolLM2 pair:

- `target_only`
  - `1.601 s`
  - `40.01 tok/s`
- `gamma=2`
  - `3.308 s`
  - `19.35 tok/s`
  - `26` target calls
  - `74` draft calls
- `gamma=4`
  - `3.281 s`
  - `19.51 tok/s`
  - `17` target calls
  - `80` draft calls

### Interpretation

- Under a cleaner measurement method, `gamma=2` is **not** clearly better than `gamma=4`.
- The previous apparent `gamma=2` advantage was at least partly measurement noise.
- On the current stack, `gamma=2` and `gamma=4` are effectively in the same wall-clock band,
  while `gamma=4` buys a stronger target-call reduction.
- The larger conclusion remains unchanged:
  - speculative is still about `2x` slower than target-only in wall-clock
  - the main remaining limiter is draft-side eager cached decode latency

## Draft Kernel Sanity Check: Cached Append vs Full Forward

To test whether the draft-side cached path was obviously mis-implemented, I also ran a
small direct microbenchmark on `HuggingFaceTB/SmolLM2-135M`.

### Result

Approximate mean per-step times across prefix lengths `4, 8, 16, 32, 64`:

- cached single-token append:
  - about `36-40 ms`
- exact full forward next-token logits:
  - about `39-48 ms`

### Interpretation

- The cached draft path is only modestly better than full forward on this HF eager stack.
- That means the current slowdown is **not** mainly explained by a trivial Python bug.
- Instead, the runtime appears to have a large fixed decode-step cost on this model/backend pair.
- This strengthens the case for:
  - cleaner benchmark methodology first
  - then either a more decode-optimized backend/runtime, or a more aggressive reduction in
    draft-side forward count

## Greedy Logits Lifecycle Optimization

The next optimization pass targeted a specific implementation tax on the real-model path:
we were converting every HF next-token logits tensor to CPU `float64` immediately inside the
adapter, even on the greedy path where speculative verification only needed `argmax`.

### Change

- `HFModelAdapter` / `HFModelSession` now keep cached logits on the model device instead of
  eagerly materializing them as CPU `float64`.
- `Sampler.distribution_from_logits(...)` still performs the stable CPU `float64` conversion
  when probability math is actually needed.
- `prepare_input_ids(...)` now receives a cached device directly instead of calling
  `next(model.parameters()).device` on every append.
- Benchmark/profile/correctness paths now call speculative generation with
  `collect_traces=False` so measurement runs do not keep full per-round traces.

### Verification

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`24 passed`)

### New Artifacts

- Controlled gamma sweep after the logits optimization:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_194147.json`
- Updated profile:
  - `outputs/profiles/profile_20260321_194228.json`

### Draft Microbenchmark Delta

Re-running the same `SmolLM2-135M` cached-append microbenchmark after the adapter change:

- previous cached single-token append:
  - about `36-40 ms`
- new cached single-token append:
  - about `33-35 ms`
- previous full forward:
  - about `39-48 ms`
- new full forward:
  - about `36-40 ms`

Interpretation:

- the eager CPU `float64` materialization was a real implementation tax
- removing it did not change the runtime regime, but it did cut several milliseconds from
  the hot draft append path

### Controlled Gamma Sweep After Optimization

- `target_only`
  - `1.734 s`
  - `36.97 tok/s`
- `gamma=2`
  - `3.062 s`
  - `20.90 tok/s`
  - `26` target calls
  - `74` draft calls
- `gamma=4`
  - `3.013 s`
  - `21.34 tok/s`
  - `17` target calls
  - `80` draft calls

Compared with the previous controlled sweep:

- `gamma=2`
  - `3.308 s -> 3.062 s`
- `gamma=4`
  - `3.281 s -> 3.013 s`

### Updated Speculative Profile Reading

On `profile_20260321_194228.json` with the current `gamma=2` config:

- speculative wall time:
  - about `2.712 s`
- `hf.forward_causal_lm`
  - `100` calls
  - about `2665.4 ms`
- `hf.session.append_token`
  - `73` calls
  - about `2121.9 ms`
- `hf.session.append_tokens`
  - `25` calls
  - about `518.2 ms`

### Interpretation

- The greedy logits-materialization change produced a meaningful real improvement.
- The speculative path is still slower than target-only, but the wall-clock gap narrowed again.
- The dominant bottleneck is still draft-side eager cached decode latency, not target verify.
- `gamma=4` currently looks like the slightly better operating point on the shared-process
  benchmark, though the margin over `gamma=2` is still small enough that it should be treated
  as a best current estimate rather than a final truth.

## Trace / Clone Lightening Pass

After the logits-lifecycle optimization, the next low-risk cleanup targeted two remaining
implementation taxes:

- `collect_traces=False` still built an empty `RoundTrace` object and still executed many
  trace-list appends behind the scenes
- the hot HF cached path still kept several avoidable `clone()` calls around returned logits
  and rewind inputs

### Change

- `collect_traces=False` now truly skips round-trace object creation and trace mutation.
- Removed the unused `distribution_shape` field from `ProposalStep`.
- Reduced extra tensor copying in the HF cached path:
  - `append_token(...)` now returns the session logits tensor directly
  - `append_tokens(...)` now returns unbound logits views instead of cloning every row
  - rewind now reuses the provided logits tensor reference
  - cached proposal / target-round history now stores existing logits tensors instead of
    cloning them first

### Verification

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`24 passed`)

### Important Measurement Note

- One intermediate attempt launched a gamma sweep and a profile in parallel on the same GPU.
- Those artifacts are **discarded** for interpretation:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_194958.json`
  - `outputs/profiles/profile_20260321_194946.json`

### Reliable New Artifacts

- Full gamma sweep on the current code:
  - `outputs/benchmarks/benchmark_gamma_sweep_20260321_195134.json`
- Sequential profile on the current code:
  - `outputs/profiles/profile_20260321_195215.json`

### Full Gamma Sweep Result On Current Code

Using a shared-process sweep over `gamma=1..6`:

- `target_only`
  - `1.542 s`
  - `41.50 tok/s`
- `gamma=1`
  - `2.384 s`
  - `26.86 tok/s`
- `gamma=2`
  - `2.229 s`
  - `28.71 tok/s`
- `gamma=3`
  - `2.333 s`
  - `27.43 tok/s`
- `gamma=4`
  - `2.274 s`
  - `28.18 tok/s`
- `gamma=5`
  - `2.672 s`
  - `23.97 tok/s`
- `gamma=6`
  - `3.296 s`
  - `19.94 tok/s`

### Interpretation

- On the current implementation, `gamma=2` is once again the best wall-clock point.
- `gamma=4` remains competitive, but no longer looks better than `gamma=2` on the cleaner
  broader sweep.
- Larger `gamma` still reduces target calls, but draft-side cost eventually dominates.

### Updated Sequential Profile Reading

On `profile_20260321_195215.json` with the current `gamma=2` config:

- target-only wall time:
  - about `1.684 s`
- speculative wall time:
  - about `2.399 s`
- speculative hotspots:
  - `hf.forward_causal_lm`
    - `100` calls
    - about `2366.1 ms`
  - `hf.session.append_token`
    - `73` calls
    - about `1880.4 ms`
  - `hf.session.append_tokens`
    - `25` calls
    - about `453.8 ms`

Compared with the previous reliable sequential profile after the logits optimization:

- speculative wall time:
  - `2.712 s -> 2.399 s`
- `hf.session.append_token` total:
  - `2121.9 ms -> 1880.4 ms`
- `hf.session.append_tokens` total:
  - `518.2 ms -> 453.8 ms`

### Updated Conclusion

- The no-trace / reduced-clone pass produced another real improvement.
- The project is now much closer to target-only than at the start of wall-clock work, but
  speculative is still slower on this HF eager stack.
- The main remaining limiter is still the same:
  - draft-side cached eager decode latency

## HF StaticCache Spike

To test whether we could stay on the HF-native path but still move toward a more
decode-oriented runtime, we added an opt-in `StaticCache` spike for the draft model.

### Implementation Surface

- New model-config knobs:
  - `cache_implementation`
  - `max_cache_len`
  - `compile_enabled`
  - `compile_fullgraph`
  - `compile_dynamic`
  - `compile_backend`
  - `compile_mode`
- New example config:
  - `configs/smollm2_pair_static_draft.example.yaml`
- Scope of the first spike:
  - keep target on the already-validated dynamic-cache path
  - switch only the smaller draft model to `StaticCache`

### Important Semantics Finding

- HF `StaticCache` cannot be treated as a rewindable cache in the decoder.
- Although the cache object exposes `crop()`, the underlying `StaticLayer` does not
  support the crop path needed by speculative rewind.
- We therefore downgraded static-cache sessions to:
  - forkable
  - not rewindable

### Compile Feasibility

- The code path now supports `compile_enabled: true` for static-cache models.
- On the current Windows `specdec` environment, the first compiled draft append still fails.
- The wrapped runtime error is now:
  - `Compiled Hugging Face forward failed. Disable compile_enabled or fix the local torch.compile/Triton setup for this environment.`
- So for this machine, the practical status is:
  - `StaticCache`: usable
  - `torch.compile`: wired in, but currently blocked by the local Triton/backend setup

### End-to-End Measurement

Reliable artifacts:

- dynamic reference benchmark:
  - `outputs/benchmarks/benchmark_20260321_220606.json`
- static-draft spike benchmark:
  - `outputs/benchmarks/benchmark_20260321_220736.json`
- static-draft spike profile:
  - `outputs/profiles/profile_20260321_220839.json`

Dynamic draft benchmark summary:

- target-only:
  - `1.413 s`
  - `45.32 tok/s`
- speculative:
  - `2.226 s`
  - `28.76 tok/s`

Static-draft spike benchmark summary:

- target-only:
  - `1.432 s`
  - `44.78 tok/s`
- speculative:
  - `2.901 s`
  - `22.07 tok/s`

### Profile Reading

On `profile_20260321_220839.json`:

- speculative wall time:
  - about `2.822 s`
- `hf.forward_causal_lm`:
  - `105` calls
  - about `2705.7 ms`
- `hf.session.append_token`:
  - `78` calls
  - about `2273.7 ms`
- `hf.session.fork`:
  - `25` calls
  - about `71.5 ms`

### Interpretation

- The static-draft slowdown is **not** mostly caused by session forking.
- The dominant regression is still the kernel path behind `hf.session.append_token`.
- So the net story on this machine is:
  - isolated eager static decode can look slightly better
  - but inside the real speculative loop, eager `StaticCache` does not deliver the wall-clock
    win we need
  - without a working compiled path, `StaticCache` by itself is not enough

## HF Compile Usability Follow-Up

The original static-cache spike concluded that the compiled path was effectively blocked on
this machine. That is no longer the current state.

### Source-Level Finding

- In local `transformers 5.3.0`:
  - `CompileConfig` just stores kwargs for `torch.compile`
  - `PreTrainedModel.get_compiled_call(...)` forwards `CompileConfig.to_dict()` directly
    into `torch.compile(self.__call__, ...)`
- Therefore backend-specific issues are ours to manage at the config boundary.

### Runtime Finding

- `cudagraphs` failed only when `mode='reduce-overhead'` was forwarded.
- `cudagraphs` works when `mode=None`.
- `aot_eager` works, but passing `mode` only produces an "ignored extra kwargs" warning.

### Project-Level Fix

- `compile_mode` is now nullable in the project config.
- The HF adapter now passes `mode` through only for `inductor`.
- For `aot_eager` and `cudagraphs`, the project normalizes `compile_mode` to `None`.

### Verified Status

- Real adapter smoke now succeeds on:
  - `aot_eager`
  - `cudagraphs`
- This means draft single-token decode can now genuinely run on a compiled static path
  inside the project codebase.

### Performance Follow-Up

Same-session warmed draft microbenchmark on `HuggingFaceTB/SmolLM2-135M`:

- eager static:
  - `30.02 ms/token`
- `aot_eager` static:
  - `33.64 ms/token`
- `cudagraphs` static:
  - `44.12 ms/token`

Small end-to-end benchmark artifact:

- `outputs/benchmarks/benchmark_20260321_223608.json`

Summary:

- target-only:
  - `1.2127 s`
- speculative with compiled `aot_eager` draft:
  - `2.7697 s`
- target-call reduction:
  - `59.38%`

### Updated Conclusion

- We have upgraded the compile story from "blocked" to "available but not yet beneficial".
- On this stack, compile usability is no longer the immediate blocker.
- The remaining blocker is that the available compiled backends still do not beat the eager
  static draft path on decode wall-clock.

## Cudagraphs Step-Boundary Follow-up

The first `cudagraphs` result turned out to be polluted by a runtime integration issue,
not just by backend quality.

### What Changed

- Added a thin wrapper around compiled HF forwards:
  - when `compile_backend == "cudagraphs"`, call
    `torch.compiler.cudagraph_mark_step_begin()` before each compiled invocation
- This stays fully on the HF-native route:
  - still uses `transformers` + `model.get_compiled_call(...)`
  - only adds the missing per-step runtime boundary glue

### New Benchmark Artifacts

- dynamic draft:
  - `outputs/benchmarks/benchmark_20260321_223617.json`
- compiled `aot_eager` draft:
  - `outputs/benchmarks/benchmark_20260321_223654.json`
- compiled `cudagraphs` draft after step-begin fix:
  - `outputs/benchmarks/benchmark_20260321_224322.json`

### New Profile Artifacts

- dynamic draft:
  - `outputs/profiles/profile_20260321_224009.json`
- compiled `aot_eager` draft:
  - `outputs/profiles/profile_20260321_224041.json`
- compiled `cudagraphs` draft after step-begin fix:
  - `outputs/profiles/profile_20260321_224412.json`

### Directional Comparison

Benchmark wall-clock for the speculative path:

- dynamic:
  - `3.3514 s`
- compiled `aot_eager`:
  - `3.5807 s`
- compiled `cudagraphs` with explicit step-begin:
  - `2.4827 s`

Profile totals for the speculative path:

- dynamic:
  - `hf.forward_causal_lm`: `3381.8 ms`
  - `hf.session.append_token`: `2722.8 ms`
  - `decoder.propose`: `1866.6 ms`
- compiled `aot_eager`:
  - `hf.forward_causal_lm`: `2992.8 ms`
  - `hf.session.append_token`: `2512.7 ms`
  - `decoder.propose`: `1658.1 ms`
- compiled `cudagraphs`:
  - `hf.forward_causal_lm`: `2416.5 ms`
  - `hf.session.append_token`: `1917.6 ms`
  - `decoder.propose`: `1290.2 ms`

### Updated Reading

- `cudagraph_mark_step_begin()` matters materially for decode-style loops on this stack.
- After adding it, `cudagraphs` becomes the best compiled HF-native backend tested so far.
- This is the first compile-related change that clearly improves the dominant draft-side
  buckets instead of merely making the path executable.
- Even so, the best compiled speculative path is still slower than target-only inside the
  same benchmark artifact:
  - target-only: `1.5771 s`
  - speculative with compiled `cudagraphs` draft: `2.4827 s`
- So the next performance question is no longer "can we use compile?" but rather:
  - how much more decode overhead remains after the draft append kernel is improved
  - whether `inductor + Triton` can beat the current `cudagraphs` ceiling

## Inductor + Triton Spike

After the `cudagraphs` improvement, the next obvious question was whether the project
could move to a true `inductor` path on the same native Windows machine.

### Local Runtime Result

- Environment:
  - Python `3.11.15`
  - `torch 2.10.0+cu128`
  - CUDA wheel `12.8`
- `torch.compiler.list_backends()` still reports:
  - `cudagraphs`
  - `inductor`
  - `openxla`
  - `tvm`
- But `import triton` fails.
- Minimal `torch.compile(..., backend='inductor')` also fails immediately with
  `TritonMissing`, regardless of whether `mode` is omitted, set to
  `'reduce-overhead'`, or set to `None`.

### Package Availability Result

On the current native Windows platform:

- `pip index versions triton`:
  - no matching distribution
- `pip install --dry-run triton`:
  - no matching distribution
- `pip install --dry-run pytorch-triton` against the official PyTorch `cu128` index:
  - no matching distribution
- the same `pytorch-triton` dry run against the official nightly `cu128` index:
  - no matching distribution

### Project-Level Smoke

The actual project path was also tested directly:

- `HFModelAdapter.from_pretrained(HFModelConfig(..., cache_implementation='static',
  compile_enabled=True, compile_backend='inductor'))`
- result:
  - model load succeeds
  - compiled draft append fails on first use
  - surfaced through the project wrapper as:
    - `Compiled Hugging Face forward failed. Disable compile_enabled or fix the local torch.compile/Triton setup for this environment.`

### Official Support Reading

Using official sources:

- PyTorch describes GPU Inductor as Triton-based.
- Triton officially lists Linux as the supported platform.
- PyTorch release notes only call out `TorchInductor CPU on Windows` as a prototype,
  not CUDA Inductor on Windows.

### Engineering Conclusion

- On this native Windows stack, `inductor + Triton` is not just "currently failing";
  it is blocked at the platform/support boundary.
- So this spike should be considered complete with a negative result:
  - no actionable native-Windows installation path was found from official sources
  - the local runtime behavior is fully consistent with that support boundary
- For this repository, the practical split is now:
  - native Windows:
    - keep using `cudagraphs` as the strongest HF-native compiled option currently
      validated
  - true `inductor` follow-up:
    - move the spike to Linux / WSL2

## Native Windows Cudagraphs Follow-up

After closing the `inductor` spike with a negative result, the remaining useful work on
the current machine is to continue optimizing the validated `cudagraphs` path.

### Why PyTorch Issue #163801 Does Not Change The Immediate Plan

- Examined:
  - https://github.com/pytorch/pytorch/issues/163801
- Practical reading:
  - the issue is about Triton wheel / `ptxas` packaging behavior on newer CUDA/Triton
    environments
  - our native-Windows blocker appears earlier:
    - no official Windows Triton route
    - no matching `triton` / `pytorch-triton` distribution
    - `inductor` dies at `TritonMissing`
- So it is not the lever that unlocks native Windows `inductor` for this repository.

### Gamma Sweep Under Cudagraphs

Artifact:

- `outputs/benchmarks/benchmark_gamma_sweep_20260321_230514.json`

Directional result:

- target-only:
  - `1.6301 s`
- speculative `gamma=1`:
  - `2.4539 s`
- speculative `gamma=2`:
  - `2.4881 s`
- speculative `gamma=3`:
  - `2.5738 s`
- speculative `gamma=4`:
  - `2.6167 s`

Reading:

- once draft-side decode becomes materially faster under `cudagraphs`, the optimum still
  does not move to larger gamma
- on this stack, `gamma=1` is now the best wall-clock point among the tested values

### Compile-Knob Sweep Under Cudagraphs

Artifacts:

- baseline BF16:
  - `outputs/benchmarks/benchmark_20260321_230609.json`
- draft FP16:
  - `outputs/benchmarks/benchmark_20260321_230634.json`
- `compile_dynamic=false`:
  - `outputs/benchmarks/benchmark_20260321_230659.json`
- `compile_fullgraph=true`:
  - `outputs/benchmarks/benchmark_20260321_230718.json`

Reading:

- these low-risk configuration knobs were all effectively tied
- none produced a clear win over the `cudagraphs` baseline

### Batched Draft Replay Follow-up

Implemented:

- for non-rewindable draft sessions, rejection recovery now uses one
  `append_tokens(...)` replay for `accepted + correction`

Artifact:

- `outputs/profiles/profile_20260321_231118.json`

Profile reading on the real `cudagraphs` `gamma=1` path:

- `hf.forward_causal_lm`:
  - `2319.0 ms`
- `hf.session.append_token`:
  - `63 calls`
  - `1524.7 ms`
- `hf.session.append_tokens`:
  - `41 calls`
  - `776.5 ms`
- `decoder.advance_draft_after_rejection`:
  - `143.1 ms`

Interpretation:

- rejection replay is cleaner and more batched than before
- but the dominant bottleneck is still model forward execution itself
- the next meaningful native-Windows gains are more likely to come from:
  - further reducing draft forward count
  - or replacing more single-token draft decode with stronger graph/static execution

## Manual CUDA Graph Runner Spike

This section records the later experiment where we replaced the generic
`torch.compile(..., backend='cudagraphs')` draft wrapper with a hand-written
single-token CUDA graph runner on the HF-native static-cache draft path.

### Goal

- Test whether a narrower, purpose-built graph runner could outperform the generic
  compiled `cudagraphs` wrapper for draft single-token decode.
- Keep the project on an HF-native route instead of switching to a separate serving runtime.

### Implementation Shape

- New experimental backend string:
  - `manual_cuda_graph`
- New example config:
  - `configs/smollm2_pair_static_draft_manual_cuda_graph.example.yaml`
- High-level behavior:
  - only activates on CUDA
  - only activates for `batch=1`, `seq=1`
  - only activates for `StaticCache`
  - falls back to eager HF forward for everything else

### Early Correctness And Lifecycle Findings

- Direct CUDA probes showed that the captured single-token append path can match eager
  exactly on the SmolLM2 static-cache path.
- Two lifecycle bugs were found during the spike:
  - the cached runner held a strong reference to `past_key_values`
  - the cached runner also held the full captured `outputs` object, which indirectly
    retained `past_key_values`
- After reducing the retained state to only the captured logits tensor, the manual
  runner's `WeakKeyDictionary` state table correctly returns to zero entries after
  generation finishes.

### Reliable Measurement Result

Important distinction:

- `specdec.exe benchmark-config ...`
  - produced obviously distorted manual-backend speculative times on this native
    Windows setup
  - these numbers should not be treated as reliable for backend comparison
- Direct Python benchmarking:
  - calling `benchmark_transformers_config(...)` in-process produced stable numbers
  - on the manual config:
    - `target_only_wall_time_sec ~= 2.221`
    - `speculative_wall_time_sec ~= 5.654`
  - a direct `decoder.generate(...)` timing on the same config was around
    `4.58 - 4.90 s`

### Interpretation

- The hand-written graph runner was not catastrophically broken on the core draft
  generate path.
- But on this machine it stayed slower than the current best generic HF-native
  `cudagraphs` route.
- The project decision after the spike was:
  - remove `manual_cuda_graph` from the maintained code path
  - keep the generic `cudagraphs` wrapper as the mainline backend

### Why This Matters

- This spike still produced useful knowledge even without becoming the new default:
  - it proved that a session-bound static-cache CUDA graph runner is viable in principle
  - it clarified the graph-lifecycle hazards that come with cache-bound graph state
  - it showed that the remaining performance ceiling is not solved automatically by
    replacing the generic wrapper with a hand-written graph replay layer

## Fresh Cudagraphs Hotspot Read-Back

After removing the manual backend from the maintained tree, the current mainline was
re-profiled directly through Python on:

- `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
- artifact:
  - `outputs/profiles/profile_20260322_002755.json`

### Current Reading

- speculative wall time:
  - about `2.475 s`
- `hf.forward_causal_lm`:
  - `100` calls
  - about `2344.2 ms`
  - about `94.7%` of wall time
- `hf.session.append_token`:
  - `66` calls
  - about `1637.5 ms`
- `hf.session.append_tokens`:
  - `32` calls
  - about `683.0 ms`
- `hf.session.fork`:
  - `25` calls
  - about `75.2 ms`

### Prefix-Length Probe

A fresh draft-vs-target microbenchmark on the same maintained path showed:

- steady-state compiled draft single-token append:
  - about `24 - 25 ms` from prefix lengths `16 -> 128`
- target-only exact/full-forward next-token logits:
  - about `16 - 17.5 ms` on the same prefix lengths

### Updated Interpretation

- The current mainline bottleneck is not primarily:
  - prefix-length scaling
  - or `fork()` growth
- The mainline bottleneck is primarily:
  - the high fixed cost of the draft-side single-token decode path itself

This strongly suggests that the next fine-grained optimization work should begin with
the draft decode kernel/wrapper path, not with more speculative-control-flow cleanup.

## Thin Cudagraphs Decode-Step Wrapper

The next spike stayed on the same maintained backend but made the decode-step wrapper
thinner for the hottest eligible case.

### Change

- Inside the existing `cudagraphs` mainline path:
  - keep the generic `model.get_compiled_call(...)` route as the default
  - add a narrower compiled `model.forward(...)` callable for the specific draft
    single-token static-cache append case
  - fall back to the generic route for everything else
  - if the thin path throws once, disable it and keep using the generic route

### Verification

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`36 passed`)

### New Artifacts

- benchmark:
  - `outputs/benchmarks/benchmark_20260322_004850.json`
- profile:
  - `outputs/profiles/profile_20260322_004959.json`

### Result

Compared with the previous direct-Python `cudagraphs` measurements:

- benchmark wall time:
  - before:
    - `speculative ~= 2.436 s`
  - after:
    - `speculative ~= 2.419 s`
- profile wall time:
  - before:
    - `2.475 s`
  - after:
    - `2.438 s`
- `hf.session.append_token`:
  - before:
    - `1.637 s`
  - after:
    - `1.606 s`
- `hf.session.append_tokens`:
  - before:
    - `0.683 s`
  - after:
    - `0.658 s`

### Interpretation

- The thinner decode-step wrapper is directionally correct:
  - it reduces some fixed wrapper overhead on the hottest draft path
- But it is not a breakthrough:
  - the gain remains in the low single-digit percent range
- This means the next meaningful work should likely move one layer deeper than
  output/wrapper thinning alone

## Phase-Level Drill-Down Under `append_token(...)` / `append_tokens(...)`

To push the hotspot analysis one layer deeper, the HF-native profiling
instrumentation was extended inside the append paths themselves instead of only
around the outer session methods.

### Instrumentation Added

- `HFModelSession.append_token(...)` now records:
  - `hf.session.append_token.prepare`
  - `hf.session.append_token.cache_position`
  - `hf.session.append_token.forward`
  - `hf.session.append_token.commit`
- `HFModelSession.append_tokens(...)` now records:
  - `hf.session.append_tokens.normalize`
  - `hf.session.append_tokens.prepare`
  - `hf.session.append_tokens.cache_position`
  - `hf.session.append_tokens.forward`
  - `hf.session.append_tokens.materialize_logits`
  - `hf.session.append_tokens.commit`
- `HFModelSession._build_cache_position(...)` now records:
  - `hf.session.build_cache_position`
  - `hf.session.build_cache_position.bounds_check`
  - `hf.session.build_cache_position.prepare`
- `forward_causal_lm(...)` now records:
  - `hf.forward_causal_lm.build_kwargs`
  - `hf.forward_causal_lm.model_call`
- The maintained `cudagraphs` thin draft path now records:
  - `hf.cudagraphs_decode.check_fast_path`
  - `hf.cudagraphs_decode.mark_step_begin`
  - `hf.cudagraphs_decode.thin_forward`
  - `hf.cudagraphs_decode.generic_forward`
  - `hf.cudagraphs_decode.wrap_outputs`

### Verification

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`36 passed`)

### New Artifact

- Profile:
  - `outputs/profiles/profile_20260322_010253.json`

### Direct Measurements

On the maintained config
`configs/smollm2_pair_static_draft_cudagraphs.example.yaml`, the deeper
speculative profile reports:

- total wall time:
  - about `2.495 s`
- hottest leaf-like draft path:
  - `hf.cudagraphs_decode.thin_forward`
  - `66` calls
  - about `1619.3 ms` total
  - about `24.53 ms` per call
- draft replay path that falls back to the generic compiled wrapper:
  - `hf.cudagraphs_decode.generic_forward`
  - `7` calls
  - about `206.5 ms` total
  - about `29.50 ms` per call
- append-token outer breakdown:
  - `hf.session.append_token`
    - about `1650.7 ms` total
  - `hf.session.append_token.forward`
    - about `1634.0 ms`
  - `hf.session.append_token.prepare`
    - about `8.0 ms`
  - `hf.session.append_token.cache_position`
    - about `3.3 ms`
  - `hf.session.append_token.commit`
    - about `3.1 ms`
- append-tokens outer breakdown:
  - `hf.session.append_tokens`
    - about `676.8 ms` total
  - `hf.session.append_tokens.forward`
    - about `669.6 ms`
  - `hf.session.append_tokens.prepare`
    - about `4.2 ms`
  - `hf.session.append_tokens.materialize_logits`
    - about `1.0 ms`
  - `hf.session.append_tokens.cache_position`
    - about `0.42 ms`
  - `hf.session.append_tokens.commit`
    - about `0.20 ms`
- forward wrapper overhead:
  - `hf.forward_causal_lm`
    - about `2356.1 ms` total
  - `hf.forward_causal_lm.build_kwargs`
    - about `0.24 ms` total across all `100` calls
  - `hf.forward_causal_lm.model_call`
    - about `2350.1 ms` total

### What We Now Know Directly

This profile finally resolves a previously open ambiguity:

- The dominant cost is not in Python-side glue such as:
  - token normalization
  - `prepare_input_ids(...)`
  - cache-position construction
  - logits materialization
  - session-state commit
- Those pieces are all tiny compared with the actual model-call path:
  - `append_token.prepare + cache_position + commit`
    together are only about `14.4 ms` total across `66` calls
  - `append_tokens.prepare + cache_position + materialize_logits + commit`
    together are only about `5.9 ms` total across `32` calls
  - `hf.forward_causal_lm.build_kwargs`
    is effectively negligible
- The largest confirmed hotspot is the compiled draft single-token static-cache path
  itself:
  - `hf.cudagraphs_decode.thin_forward ~= 1.619 s`

### Inference From Nested Self-Time

The nested stats also support a more precise inference:

- `hf.forward_causal_lm.model_call` has:
  - total time about `2350.1 ms`
  - self time about `522.4 ms`
- Because the compiled draft path contributes child blocks
  (`thin_forward` / `generic_forward`), that `522.4 ms` self time is primarily the
  un-nested model-call work that remains outside those draft child blocks.
- The most likely contents of that bucket are:
  - target-side dynamic cached batched verify forwards
  - session bootstrap forwards

This is still an inference rather than a directly isolated target-only phase
measurement, but the nesting structure makes it a fairly strong one.

### Updated Interpretation

- We now have strong direct evidence that the remaining wall-clock problem is not
  mainly a Python/HF wrapper issue.
- The main bottleneck on this maintained HF-native stack is:
  - the compiled draft single-token decode kernel path itself
- A secondary but much smaller bucket remains in the uncompiled target-side
  model calls.
- This means the next meaningful optimization work should focus on one of:
  - reducing draft single-token decode cost further on the HF-native path
  - reducing how often draft single-token decode is invoked
  - or changing the draft/target runtime balance, because wrapper shaving alone
    is now unlikely to unlock a large gain

## Loop-Free Draft Decode Runtime Probe

To separate draft decode cost from speculative-control-flow overhead, a new
runtime probe was added that measures fixed-prefix single-token decode kernels
directly.

### Why This Probe Was Added

The phase-level profile already showed that:

- `append_token(...)` is dominated by its forward path
- Python-side glue inside the session method is tiny

But that still left one open question:

- inside the draft single-token path, is there any meaningful remaining overhead in
  `forward_causal_lm(...)` or the compiled-forward wrapper itself?

To answer that, the new probe measures the draft path in a loop-free, fixed-prefix
setting with exact output checks against a reference `session.append_token(...)`
call.

### New Tooling

- New probing entrypoint:
  - `specdec probe-runtime-config`
- New artifact family:
  - `outputs/probes/decode_runtime_probe_*.json`

The runtime probe measures kernels such as:

- `session_fork`
- `session_append_token_from_fork`
- `forward_causal_lm_cached_single_token_eager`
- `forward_causal_lm_cached_single_token_compiled`
- `compiled_forward_cached_single_token_direct`

### Important Engineering Issue Found

The first version of this probe crashed on the direct compiled-forward path with
`cudagraphs` lifecycle / pool-accounting errors.

What caused it:

- the timed loop was retaining direct compiled-forward GPU output tensors
- those outputs belonged to the cudagraph memory pool
- that interfered with later graph reuse / capture

How it was fixed:

- separate timing from correctness validation
- do not keep GPU outputs alive during the timed loop
- run a small independent validation phase that moves logits to CPU immediately
- wrap the direct compiled-forward call in `torch.inference_mode()`

This is an important practical lesson for any future HF-native CUDA-graph-style
microbenchmarking in this repository.

### Reliable Artifact

- `outputs/probes/decode_runtime_probe_20260322_012808.json`

### Probe Setup

- model role:
  - `draft`
- model:
  - `HuggingFaceTB/SmolLM2-135M`
- config:
  - `configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
- prefix token count:
  - `16`
- chunk token count:
  - `4`
- warmup iterations:
  - `6`
- measured iterations:
  - `24`

### Direct Measurements

- `session_fork`
  - about `5.10 ms`
- `session_append_token_from_fork`
  - about `33.57 ms`
  - exact output match vs reference on all validation samples
- `forward_causal_lm_cached_single_token_eager`
  - about `46.85 ms`
  - exact output match vs reference on all validation samples
- `forward_causal_lm_cached_single_token_compiled`
  - about `26.46 ms`
  - exact output match vs reference on all validation samples
- `compiled_forward_cached_single_token_direct`
  - about `26.92 ms`
  - exact output match vs reference on all validation samples

### Derived Read-Back

- estimated fixed-prefix append cost after subtracting `fork()`:
  - `33.57 ms - 5.10 ms ~= 28.47 ms`
- eager vs compiled gap on the same fixed cached single-token forward:
  - `46.85 ms - 26.46 ms ~= 20.40 ms`
- `forward_causal_lm(...)` compiled wrapper versus direct compiled-forward call:
  - difference is only about `0.47 ms`
  - and that is within the same rough scale as run-to-run jitter here

### Interpretation

This probe sharpens the conclusion considerably:

- `torch.compile(..., backend='cudagraphs')` is doing real work here
  - it cuts about `20 ms` off the fixed cached single-token draft forward relative
    to the eager path
- The remaining problem is not the `forward_causal_lm(...)` helper:
  - the wrapper gap is well below `1 ms`
- In other words:
  - most of the remaining `~26 - 27 ms` draft decode cost is already inside the
    compiled runtime path itself

### Current Best Interpretation

At this point, the strongest evidence is:

- we have already squeezed most of the useful wrapper-level overhead out of the
  draft path
- further meaningful speedups will likely require one of:
  - a more favorable draft model / runtime combination
  - reducing the number of draft single-token decode steps
  - or deeper runtime-level work beneath the current HF-native compiled path

## Deferred Final Proposal Append

The next workflow-level optimization targeted the draft proposal loop itself rather
than the HF wrapper/runtime internals.

### Core Idea

In the original `_propose(...)` loop, every proposed draft token was appended
immediately, including the final token in the proposal chunk.

That final append is only necessary if:

- the whole proposal chunk is accepted
- and generation needs to continue after the chunk

If the round rejects anywhere, the final proposed token never becomes part of the
committed draft prefix. That means the old code was doing one avoidable draft
single-token append per rejected round.

The updated logic now:

- always defers the append of the last proposed token
- only materializes that append later if the whole proposal chunk is accepted and
  generation continues
- also stops the proposal loop early if the draft proposes EOS, because any later
  proposals in that round are irrelevant

### Files Updated

- `src/specdec/decoder.py`
- `tests/test_decoder_greedy.py`

### Verification

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`42 passed`)

### New Behavioral Tests

- budget tail:
  - when `max_new_tokens` is exhausted on the proposal token itself, no trailing
    draft append is performed
- EOS proposal:
  - when the draft proposes EOS, the proposal loop stops immediately and does not
    spend extra draft appends on tokens that can never be used

### Reliable Artifacts

- benchmark:
  - `outputs/benchmarks/benchmark_20260322_014239.json`
- profile:
  - `outputs/profiles/profile_20260322_014257.json`

### Direct Results

Compared with the previous maintained-mainline measurements:

- speculative `draft_model_calls`:
  - before:
    - `74`
  - after:
    - `66`
- speculative `hf.session.append_token` profile call count:
  - before:
    - `66`
  - after:
    - `58`
- speculative `hf.session.append_token` total profile time:
  - before:
    - about `1.606 s`
  - after:
    - about `1.530 s`
- speculative `hf.cudagraphs_decode.thin_forward` total profile time:
  - before:
    - about `1.619 s`
  - after:
    - about `1.499 s`

### Caveat On End-to-End Wall-Clock

This round did not produce a clean end-to-end benchmark win in the raw wall-clock
summary:

- the new benchmark run showed:
  - speculative wall time about `2.727 s`
- but the same run also showed a slower `target-only` baseline than earlier
  measurements:
  - target-only about `2.085 s`
  - versus earlier direct benchmarks around `1.63 s`

That means this benchmark batch was taken under a materially slower machine/runtime
state than some earlier reference runs, so it is not safe to interpret the wall-clock
difference alone as a regression caused by the code change.

### Best Reading So Far

- The targeted objective was achieved:
  - the number of draft single-token calls went down materially
  - the hottest draft append bucket also dropped in the profile
- The remaining wall-clock question is still somewhat noisy at full-program level.
- This makes the current change worthwhile as a semantics-preserving reduction in
  draft work, while also showing that the next major speedup still likely needs a
  larger algorithmic/runtime move than shaving one deferred proposal append.

## Current Mainline After Batched Greedy Draft Catch-Up

While continuing the same optimization line, the current maintained decoder path now
does three things together on the greedy cached-batched SmolLM2 mainline:

- defer the final proposal-token append
- batch the all-accepted draft catch-up as `append_tokens([last_proposed, extra])`
  when generation continues
- skip draft catch-up entirely when the emitted extra token already ends generation

### New Safety / Regression Coverage

- toy greedy tests now explicitly cover:
  - budget-tail skip of unnecessary draft catch-up
  - proposal stop on draft EOS
  - one-call batched catch-up on an all-accepted round that continues
  - zero catch-up when the extra token fills the remaining generation budget

### Verification

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`45 passed`)

### Fresh Reliable Artifacts

- benchmark:
  - `outputs/benchmarks/benchmark_20260322_020033.json`
- profile:
  - `outputs/profiles/profile_20260322_020048.json`

### Fresh Direct Results

On the maintained config
`configs/smollm2_pair_static_draft_cudagraphs.example.yaml`:

- benchmark:
  - `target_only ~= 1.963 s`
  - `speculative ~= 1.854 s`
  - correctness:
    - token ids match
    - generated text match
    - full text match
  - `draft_model_calls ~= 49`
  - `target_model_calls ~= 26`
- speculative profile:
  - wall time:
    - about `1.946 s`
  - `hf.session.append_token`
    - `24` calls
    - about `614.4 ms`
  - `hf.cudagraphs_decode.thin_forward`
    - `24` calls
    - about `605.7 ms`
  - `hf.session.append_tokens`
    - `49` calls
    - about `1155.1 ms`
  - `decoder.propose`
    - about `721.8 ms`
  - `hf.session.fork`
    - about `97.5 ms`

### Interpretation

This is the first recent maintained-mainline benchmark batch that clearly shows the
desired direction:

- speculative is now faster than target-only in the direct Python benchmark batch
- correctness still holds
- draft single-token work has been pushed down substantially:
  - from the earlier `66` profiled `append_token` calls
  - to the current `24`

The hotspot has not disappeared; it has moved shape:

- much less work remains in single-token draft decode
- more draft work is now concentrated in batched `append_tokens(...)`

That is consistent with the intended optimization strategy:

- replace many expensive single-token draft decode steps with fewer, denser batched
  draft catch-up operations when semantics allow

## Draft Single-Token Runtime Microbenchmark

The next step isolated the hottest draft path more aggressively by removing the
speculative control loop and measuring a fixed-prefix single-token decode
microbenchmark directly.

### Runtime Probe Shape

The runtime probe now measures the maintained SmolLM2 draft path at a fixed
prefix using these kernels:

- `session_fork`
  - deep-copy the already prepared prefix session
- `session_append_token_from_fork`
  - fork the fixed-prefix session and run one realistic `append_token(...)`
- `forward_causal_lm_cached_single_token_eager`
  - direct cached single-token forward through `forward_causal_lm(...)` on the eager path
- `forward_causal_lm_cached_single_token_compiled`
  - the same direct cached single-token forward through `forward_causal_lm(...)`,
    but using the configured compiled wrapper
- `compiled_forward_cached_single_token_direct`
  - call the compiled wrapper directly with fixed cached kwargs

### Trustworthiness Checks

This probe was also made more conservative so the diagnostic itself is trustworthy:

- direct compiled forward validation now runs under `torch.inference_mode()`
  because bypassing `forward_causal_lm(...)` also bypasses its inference-mode guard
- direct compiled validation outputs are collected separately from the timed loop
  to avoid keeping graph-pool tensors alive across many measured iterations
- every timed kernel is checked against a realistic reference:
  - one fixed-prefix `session.fork().append_token(...)`
- the probe records:
  - max absolute logit difference vs that reference
  - argmax match ratio vs that reference

### Reliable Artifact

- Runtime probe:
  - `outputs/probes/decode_runtime_probe_20260322_012510.json`

### Direct Measurements

On the maintained config
`configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
with `draft` only, `prefix_token_count=16`, `warmup_iterations=8`,
`measure_iterations=32`:

- `session_fork`
  - about `5.675 ms`
- `session_append_token_from_fork`
  - about `32.611 ms`
- implied `append_token(...)` cost after subtracting fork
  - about `26.936 ms`
- `forward_causal_lm_cached_single_token_eager`
  - about `43.539 ms`
- `forward_causal_lm_cached_single_token_compiled`
  - about `26.344 ms`
- `compiled_forward_cached_single_token_direct`
  - about `26.384 ms`
- compiled wrapper delta:
  - `compiled_forward_direct - forward_causal_lm_compiled ~= 0.040 ms`

All measured kernels matched the reference logits exactly on this run:

- max abs diff vs reference:
  - `0.0` for every measured decode kernel
- argmax match ratio:
  - `1.0` for every measured decode kernel

### What This Resolves

This microbenchmark closes the remaining ambiguity left by the phase-level profile:

- `session_append_token_from_fork - session_fork`
  lands at about `26.94 ms`
- `forward_causal_lm_cached_single_token_compiled`
  lands at about `26.34 ms`
- `compiled_forward_cached_single_token_direct`
  lands at about `26.38 ms`

These numbers are all essentially the same bucket.

So the remaining overhead outside the compiled cached decode path is now very small:

- the gap between realistic `append_token(...)` decode cost and
  direct compiled cached forward is only about `0.55 - 0.60 ms`
- the gap between `forward_causal_lm(..., compiled)` and direct compiled wrapper
  is only about `0.04 ms`

### Updated Interpretation

- The HF-native wrapper layer is now effectively exonerated for this hotspot.
- The dominant cost is not:
  - `forward_causal_lm(...)` wrapper logic
  - or `append_token(...)` bookkeeping
- The dominant cost is:
  - the compiled draft single-token cached decode path itself
- The eager-vs-compiled delta is still meaningful:
  - `43.54 ms -> 26.34 ms`
  - so `cudagraphs` is helping substantially
- But after that win, the remaining ceiling appears to be inside the actual decode runtime,
  not in surrounding Python glue.

## Batched Runtime Probe

The next step was to perform the same kind of loop-free runtime isolation for the
new batched hotspot.

### Why This Probe Was Added

After the draft-call-reduction work, the mainline profile had shifted from:

- many draft single-token calls

to:

- many batched `hf.session.append_tokens(...)` calls

But the aggregate profile still could not answer three important questions:

1. Is one batched `append_tokens(...)` call intrinsically expensive on this runtime?
2. How does one batched call compare with doing the same work as sequential
   single-token appends?
3. Is there any meaningful wrapper overhead left around the multi-token compiled path?

### New Tooling

The maintained runtime probe now also measures batched chunk kernels:

- `session_append_token_sequence_from_fork`
- `session_append_tokens_from_fork`
- `forward_causal_lm_cached_multi_token_eager`
- `forward_causal_lm_cached_multi_token_compiled`
- `compiled_forward_cached_multi_token_direct`

The probe output was also extended to record:

- `comparison_position_count_vs_reference`

so multi-token top-1 match is interpreted per token position rather than per
validation sample.

### Two Engineering Issues Found

Two real probe bugs were uncovered while adding this batched measurement path.

#### 1. Device mismatch in the reference path

The first multi-token reference tensor was still on GPU while validation outputs
had already been moved to CPU.

Resolution:

- move the batched reference logits to CPU immediately

#### 2. Sequential validation rows were being overwritten

The first implementation of the sequential single-token validation path retained
GPU tensor references across several compiled decode steps.

On the maintained `cudagraphs` path, those outputs can reuse graph-pooled buffers,
so later decode steps can overwrite earlier validation rows.

Resolution:

- keep the timed loop unchanged
- but during validation, materialize each per-step single-token row immediately
  before moving to the next decode step

This is the same general lesson as the earlier direct compiled-forward probe:

- timed loops on graph-backed runtimes must avoid retaining pooled GPU outputs
  longer than necessary

### Reliable Artifact

- Runtime probe:
  - `outputs/probes/decode_runtime_probe_20260322_022224.json`

### Direct Measurements

On the maintained config
`configs/smollm2_pair_static_draft_cudagraphs.example.yaml`
with:

- `draft`
- `prefix_token_count = 16`
- `chunk_token_count = 4`
- `warmup_iterations = 6`
- `measure_iterations = 24`

the reliable draft-side measurements are:

- `session_fork`
  - about `5.54 ms`
- `session_append_token_from_fork`
  - about `33.93 ms`
- `session_append_token_sequence_from_fork`
  - about `115.12 ms`
- `session_append_tokens_from_fork`
  - about `34.36 ms`
- `forward_causal_lm_cached_multi_token_eager`
  - about `49.31 ms`
- `forward_causal_lm_cached_multi_token_compiled`
  - about `27.34 ms`
- `compiled_forward_cached_multi_token_direct`
  - about `27.15 ms`

### Correctness Read-Back

Against the realistic batched session reference:

- the sequential four-step single-token path is not numerically identical:
  - max abs diff `~= 0.5`
- but row-wise top-1 still matched on all checked positions:
  - `16 / 16`

The batched session path and the direct multi-token forward paths matched the
batched reference exactly on the validation samples:

- max abs diff `= 0.0`
- row-wise top-1 match `= 16 / 16`

### What This Resolves

This probe answers the new batched hotspot question very clearly.

One four-token batched append is almost as cheap as one single-token append from
a fresh fork:

- `session_append_tokens_from_fork ~= 34.36 ms`
- `session_append_token_from_fork ~= 33.93 ms`

And batched append is dramatically cheaper than doing the same four-token work as
four sequential single-token appends:

- `34.36 ms` vs `115.12 ms`

The direct multi-token compiled path tells the same story:

- compiled batched cached forward is about `27.15 - 27.34 ms`
- the realistic batched session path is only about `7 ms` above that
  if fork cost is included

### Updated Interpretation

This changes the reading of the aggregate hotspot materially.

- Batched draft work is already the efficient execution shape on this stack.
- The fact that `hf.session.append_tokens(...)` is large in the end-to-end profile
  does **not** mean batched append is a bad primitive.
- Instead, it means:
  - the system is invoking batched append often enough that it dominates aggregate wall-clock
  - so the next question is not "how do we replace batched append?"
  - the next question is "which caller categories are spending that batched time?"

## Caller-Split Batched Append Profile

To answer that next question, the speculative decoder was instrumented at the
call-site level around the main batched append categories.

### Instrumentation Added

New caller-level profile blocks were added around:

- `decoder.target_cached_batched_verify_call`
- `decoder.draft_all_accepted_catchup_batched_call`
- `decoder.draft_rejection_replay_batched_call`

These sit one level above the shared `hf.session.append_tokens(...)` profile
bucket and therefore split the aggregated batched cost by semantic purpose.

### Verification

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`46 passed`)

### Reliable Artifact

- Profile:
  - `outputs/profiles/profile_20260322_022451.json`

### Direct Measurements

On the maintained speculative config, the fresh caller-split profile reports:

- total wall time:
  - about `2.692 s`
- aggregate `hf.session.append_tokens`
  - `49` calls
  - about `1.737 s`

Split by caller:

- `decoder.target_cached_batched_verify_call`
  - `25` calls
  - about `0.999 s`
- `decoder.draft_all_accepted_catchup_batched_call`
  - `17` calls
  - about `0.472 s`
- `decoder.draft_rejection_replay_batched_call`
  - `7` calls
  - about `0.266 s`

### What This Resolves

The aggregate batched hotspot is now decomposed into three concrete buckets.

- The largest batched bucket is target cached-batched verify.
- The second-largest batched bucket is all-accepted draft catch-up.
- Rejection replay still matters, but it is now clearly the smallest of the three.

### Updated Interpretation

This points the next optimization round toward workflow-level levers rather than
micro-shaving the append primitive itself.

The most promising next directions are now:

1. Reduce target cached-batched verify work
   - fewer invocations
   - or a better average verified chunk shape

2. Reduce all-accepted draft catch-up work
   - especially if some rounds can avoid explicit catch-up or batch it more effectively

3. Keep batched work on the compiled / generic multi-token path
   - because the batched runtime probe now shows that is already the efficient
     execution shape on this HF-native stack

## Adaptive Gamma Follow-Up And Multi-Token Cudagraphs Hardening

The next optimization attempt tried to reduce the largest remaining batched bucket:

- target cached-batched verify frequency

The strategy chosen was deliberately low-risk from a correctness perspective:

- do not change acceptance / correction semantics
- only change how many tokens the draft proposes per round

### Adaptive Gamma Design

An opt-in adaptive-gamma mode was added to `DecodeConfig`:

- `adaptive_gamma_min`
- `adaptive_gamma_max`

When these bounds are present:

- `gamma` remains the initial proposal length
- after an all-accepted continuing round:
  - next round gamma increases by `1`, up to `adaptive_gamma_max`
- after a rejection:
  - next round gamma becomes `accepted_count + 1`, clipped into the configured bounds

This is an engineering heuristic, not a correctness change:

- the emitted tokens remain governed by the same speculative verify logic

### Immediate Runtime Issue Discovered

Testing this adaptive path uncovered a real runtime limitation in the maintained
HF-native `cudagraphs` stack.

What failed:

- the generic multi-token compiled wrapper path was not robust to changing
  chunk lengths
- switching lengths such as `2 -> 3` on the same compiled wrapper could crash with
  cudagraph input-copy shape-mismatch errors

This is an important finding because it was not obvious on the fixed-gamma mainline,
where the dominant draft batched lengths were much more stable.

### Runtime Fix Implemented

Instead of keeping the old generic multi-token path as the main execution route,
the runtime was hardened by adding a new specialized batched path:

- keep the existing single-token thin `cudagraphs` callable
- add a per-token-count multi-token thin `cudagraphs` callable
  - built lazily
  - cached by `token_count`

If that specialized multi-token path fails:

1. try the previous generic compiled wrapper
2. if that also fails:
   - fall back to eager model execution

This makes the runtime much more robust for any future strategy that changes
batched token counts, including adaptive gamma.

### Verification

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`52 passed`)

### Shared-Model Adaptive Comparison

Using one shared model load and interleaved scenario execution, the following
configurations were compared:

- fixed `gamma=2`
- adaptive `gamma=2`, bounds `[1, 3]`
- adaptive `gamma=2`, bounds `[1, 4]`
- adaptive `gamma=1`, bounds `[1, 4]`

Representative results:

- `target_only`
  - about `1.754 s`
- fixed `gamma=2`
  - about `2.043 s`
  - `target_calls = 26`
  - `draft_calls = 49`
- adaptive `gamma=2 -> [1, 3]`
  - about `2.210 s`
  - `target_calls = 25`
  - `draft_calls = 56`
- adaptive `gamma=2 -> [1, 4]`
  - about `2.116 s`
  - `target_calls = 18`
  - `draft_calls = 58`
- adaptive `gamma=1 -> [1, 4]`
  - about `2.066 s`
  - `target_calls = 18`
  - `draft_calls = 57`

### Interpretation Of The Adaptive Experiment

This experiment is useful precisely because it separates two questions:

1. Can adaptive gamma reduce target verify frequency?
2. Does that reduction actually improve wall-clock on the current stack?

The answer is now:

- yes, adaptive gamma can reduce target verify frequency materially
- no, on the current SmolLM2 + HF-native stack it still loses wall-clock because
  the extra draft work outweighs the saved target calls

So adaptive gamma should remain:

- opt-in
- experimental
- not the default mainline

### Fresh Fixed-Mainline Measurements After Runtime Hardening

Even though the adaptive strategy itself did not win, the runtime hardening is
still valuable on the fixed-gamma path.

Reliable artifacts:

- benchmark:
  - `outputs/benchmarks/benchmark_20260322_024654.json`
- profile:
  - `outputs/profiles/profile_20260322_024824.json`

Fresh fixed-mainline benchmark:

- `target_only ~= 1.813 s`
- `speculative ~= 2.095 s`
- correctness remained exact

Fresh fixed-mainline profile:

- total wall time:
  - about `2.132 s`
- `hf.cudagraphs_decode.multi_token_forward`
  - `24` calls
  - about `677 ms`
- `hf.cudagraphs_decode.thin_forward`
  - `24` calls
  - about `621 ms`
- `hf.forward_causal_lm.model_call`
  - `27` calls
  - about `649 ms`

### Updated Interpretation

This runtime change materially improves the fixed mainline by replacing the old
draft batched `generic_forward` bucket with a specialized multi-token thin path.

However, even after that improvement:

- speculative still does not beat target-only reliably on the current machine/runtime state

So the next optimization ceiling is still not solved, but the current runtime stack
is now:

- more robust
- more general
- and better prepared for future strategy experiments

## Session: 2026-03-22 Target Verify Runtime Investigation

### Why This Round Happened

The next priority was narrowed to one specific question:

- can we reduce the *single-call runtime* of the target cached-batched verify path?

That means the main focus moved to:

- `decoder.target_cached_batched_verify_call`
- `HFModelSession.append_tokens(...)` on the target side
- and the target model forward that sits underneath that call

### Direct Target Runtime Comparison

Before changing the mainline again, the target model was probed directly under three
runtime layouts:

- current maintained target:
  - dynamic cache
  - no compile
- experimental target:
  - static cache
  - eager
- experimental target:
  - static cache
  - `compile_enabled=true`
  - `compile_backend=cudagraphs`

Reliable probe artifacts:

- `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032834.json`
- `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032846.json`
- `outputs/probes/target_verify_runtime_compare/decode_runtime_probe_20260322_032927.json`

Representative fixed-shape result at:

- prefix length `16`
- cached chunk length `4`

was:

- dynamic target:
  - `session_append_tokens_from_fork ~= 28.72 ms`
- static eager target:
  - `session_append_tokens_from_fork ~= 39.92 ms`
  - `forward_causal_lm_cached_multi_token_eager ~= 33.46 ms`
- static compiled target:
  - `session_append_tokens_from_fork ~= 60.07 ms`
  - `forward_causal_lm_cached_multi_token_compiled ~= 53.73 ms`
  - `compiled_forward_cached_multi_token_direct ~= 52.94 ms`

### Interpretation Of That Comparison

This was an important narrowing result.

It says that on the current maintained SmolLM2 + HF-native stack:

- the target dynamic path is already the best simple target-verify runtime layout
- switching the target to static cache does not help
- switching the target to static cache plus cudagraphs makes it materially worse

So the target-side optimization problem is *not* currently solved by:

- “make target static”
- or
- “make target compiled with cudagraphs”

### Attention Backend Check

The target model was also inspected after load.

Result:

- `config._attn_implementation = "sdpa"`

So the maintained SmolLM2 target path is already running on the expected SDPA
attention implementation, and there is no hidden “just switch to SDPA” win here.

### A Smaller Target-Side Optimization That Was Worth Keeping

An ad-hoc target-model spike then checked a more local idea:

- on a multi-token cached verify call, we already know exactly how many output
  positions we need
- for a `4`-token chunk, that is `4` positions
- Hugging Face models on this path support `logits_to_keep`

Direct fixed-shape target cached forward measurement showed:

- `logits_to_keep = None`
  - `~29.56 ms`
- `logits_to_keep = 4`
  - `~23.51 ms`

This suggested a worthwhile low-risk change:

- keep `logits_to_keep = 1` for single-token `keep_last_only`
- pass `logits_to_keep = input_ids.shape[1]` for multi-token forwards when the
  model supports that kwarg

That optimization was wired into:

- `src/specdec/adapters/hf.py`

and the static `cudagraphs` multi-token thin path was updated so the new kwarg
does not accidentally disable that fast path.

### Verification After The Change

- `ruff check src tests`
  - pass
- `pytest`
  - pass (`53 passed`)

### Fresh Mainline Measurements

Reliable artifacts:

- benchmark:
  - `outputs/benchmarks/benchmark_20260322_033106.json`
- speculative profile:
  - `outputs/profiles/profile_20260322_033055.json`

Fresh benchmark:

- `target_only ~= 2.461 s`
- `speculative ~= 2.337 s`
- correctness remained exact
- measured speedup vs target-only:
  - `~1.053x`

Fresh speculative profile:

- wall time:
  - `~3.291 s`
- `decoder.target_cached_batched_verify_call`
  - `25` calls
  - `~1.026 s`
  - `~41.06 ms / call`
- `hf.session.append_tokens.materialize_logits`
  - `~3.37 ms` total across `49` calls
- `hf.forward_causal_lm.model_call`
  - still a leading target-side cost bucket

### Updated Reading Of The Bottleneck

The new `logits_to_keep=token_count` change is still worth keeping because it is:

- small
- correctness-preserving
- low-maintenance
- and directionally helpful on the raw target eager multi-token forward

But the higher-level profiling read-back is still clear:

- the target cached-batched verify path is fundamentally dominated by target model
  forward time
- Python-side materialization and bookkeeping remain minor
- and static/compiled target variants are not the answer on this current stack

So if the next optimization round stays target-focused, it should investigate:

- whether the maintained dynamic target forward itself can be reduced further
- or whether target verify frequency / chunk structure can be improved without
  growing draft work too much

## Dynamic Target Forward Breakdown

After the target runtime compare and the `logits_to_keep=token_count` follow-up, the
next question became narrower:

- if the maintained target path is already `dynamic`
- and if wrapper-side materialization is already believed to be small
- then where, inside that maintained target forward body, is the time actually going?

To answer that, two additions were made:

1. The repo-owned wrapper path was split a bit further:
   - `hf.prepare_input_ids.normalize`
   - `hf.prepare_input_ids.tensor_alloc`
   - `hf.forward_causal_lm.build_kwargs.base`
   - `hf.forward_causal_lm.build_kwargs.logits_to_keep`
   - `hf.session.append_tokens.materialize_logits.slice_detach`
   - `hf.session.append_tokens.materialize_logits.unbind_rows`
2. A new target verify breakdown probe was added:
   - one realistic dynamic target `append_tokens(...)` call is profiled with the
     existing decorator-based profiler
   - the target model forward body is then timed again with per-module hooks so the
     decoder layers, norm, embeddings, and `lm_head` can be separated

Reliable artifact:

- `outputs/probes/target_verify_forward_breakdown_probe_20260322_044615.json`

Probe setup:

- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- cache path:
  - `dynamic`
- prefix length:
  - `64`
- verify chunk:
  - `4`
- warmup:
  - `1`
- measured module iterations:
  - `3`

### Wrapper-Level Read-Back

The realistic dynamic target `append_tokens(...)` call came out to about:

- `~77.15 ms`

Inside that one call:

- `hf.forward_causal_lm.model_call`
  - `~76.73 ms`
  - `~99.42%` of wrapper wall time
- `hf.prepare_input_ids.tensor_alloc`
  - `~0.061 ms`
- `hf.session.append_tokens.materialize_logits.slice_detach`
  - `~0.035 ms`
- `hf.session.append_tokens.materialize_logits.unbind_rows`
  - `~0.076 ms`

This makes the wrapper conclusion much stronger than before:

- the target verify wrapper is no longer a plausible optimization story
- `prepare_input_ids`, logits slicing, and row materialization are all far below the
  model forward bucket
- for the maintained dynamic target path, the real problem is the forward body itself

### Forward-Body Module Breakdown

The per-module hook probe is diagnostic rather than benchmark-faithful:

- it synchronizes around module boundaries
- so the summed module totals are larger than the single end-to-end wall time
- but it is still useful for attribution

Aggregated module shares:

- `decoder_layers_total`
  - `~92.81 ms`
  - `~97.17%` of measured module time
- `lm_head`
  - `~1.62 ms`
  - `~1.70%`
- `norm`
  - `~0.83 ms`
  - `~0.87%`
- `embed_tokens`
  - `~0.25 ms`
  - `~0.27%`

### Interpretation

This is a much sharper target-side attribution result:

- almost all of the maintained dynamic target verify time is in the decoder layers
- `lm_head`, embeddings, and output materialization are not where the next material
  win will come from
- so “deeper target optimization” on the current stack now mostly means:
  - better decoder-layer runtime
  - or fewer target decoder-layer invocations

## Gamma Sweep Re-Check

The second question in this round was not “can we reduce target verify frequency at
all?” because that was already known to be possible.

The sharper question was:

- can we reduce verify frequency
- without letting the draft side eat the savings back?

Reliable artifact:

- `outputs/benchmarks/benchmark_gamma_sweep_20260322_044909.json`

Setup:

- maintained SmolLM2 mainline
- shared-process interleaved benchmark
- `gamma in {1, 2, 3, 4}`
- warmup:
  - `1`
- repeats:
  - `3`

Results:

- `target_only`
  - `~1.850 s`
  - `64` target calls
- `gamma=1`
  - `~2.071 s`
  - `36` target calls
  - `35` draft calls
- `gamma=2`
  - `~2.114 s`
  - `26` target calls
  - `49` draft calls
- `gamma=3`
  - `~2.259 s`
  - `21` target calls
  - `60` draft calls
- `gamma=4`
  - `~2.290 s`
  - `17` target calls
  - `64` draft calls

### Interpretation

This sweep gives a very clean answer.

- Yes, increasing `gamma` reduces target verify frequency.
- No, that alone is not helping on the current maintained stack.

The trade-off is now easy to read:

- `gamma=1 -> 4`
  - target calls:
    - `36 -> 17`
  - draft calls:
    - `35 -> 64`
  - wall time:
    - `~2.071 s -> ~2.290 s`

So on the current HF-native SmolLM2 path:

- the saved target verifies are real
- but the added draft work grows faster than the saved target work
- and the best speculative point in this sweep is actually the smallest tested gamma
  (`gamma=1`)
- even that best speculative point still loses to the exact target-only baseline

This means the next optimization round should not rely on:

- “just push gamma higher”

It should focus on one of the following instead:

- making the draft work materially cheaper per saved target call
- or changing the runtime/backend assumptions behind the forward passes themselves
## Draft Path Breakdown And Saved-Verify Cost

The next question was: can we give the draft path the same level of internal
attribution that we now have for the target verify path?

### Tooling Added

- New module:
  - `src/specdec/forward_breakdown.py`
- Decoder instrumentation:
  - `src/specdec/decoder.py`
  - draft forward sites are now labeled with:
    - `draft.proposal_append_token`
    - `draft.rejection_replay_append_tokens`
    - `draft.rejection_recovery_append_token`
    - `draft.all_accepted_catchup_append_tokens`
    - `draft.all_accepted_catchup_append_token`
- New generic probe:
  - `probe_hf_session_forward_breakdown(...)`
- New CLI analysis:
  - `python -m specdec.cli analyze-draft-verify-tradeoff-config --config ... --gammas 1 --gammas 2 --gammas 3 --gammas 4`

### Important Limitation

The first design was to measure the real compiled draft path directly with module hooks.

That did not work.

- Maintained draft runtime:
  - `torch.compile(..., backend="cudagraphs")`
- Observed behavior:
  - the compiled path bypasses Python module hooks for the purpose of this probe
- Practical consequence:
  - real compiled draft decoder-layer timing cannot be directly attributed with the
    same hook mechanism used for the eager target-side deep dive

So the final design became a two-track measurement:

- real compiled mainline run for:
  - wall-clock
  - target verify counts
  - draft call counts
  - acceptance behavior
- shadow eager draft probe for:
  - decoder-layer attribution by operation label

The shadow draft uses:

- the same model weights
- the same cache path
- `compile_enabled = false`

So the tradeoff numbers should be read carefully:

- benchmark counts and wall-clock are real
- draft decoder-layer attribution is estimated

### Reliable Artifact

- `outputs/analyses/draft_verify_tradeoff_analysis_20260322_052718.json`

### Stack Used

- draft:
  - `HuggingFaceTB/SmolLM2-135M`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- draft cache:
  - `static`
- target verify:
  - `cached_batched`
- draft compile:
  - enabled
  - `backend="cudagraphs"`

### Combined Result

- `target_only`
  - `~1.548 s`
- `gamma=1`
  - `~1.736 s`
  - `35` target verify calls
  - `35` draft calls
  - estimated draft decoder-layer time:
    - `~45.046 ms`
- `gamma=2`
  - `~1.846 s`
  - `25` target verify calls
  - `49` draft calls
  - estimated draft decoder-layer time:
    - `~62.193 ms`
- `gamma=3`
  - `~2.029 s`
  - `20` target verify calls
  - `60` draft calls
  - estimated draft decoder-layer time:
    - `~76.147 ms`
- `gamma=4`
  - `~2.048 s`
  - `16` target verify calls
  - `64` draft calls
  - estimated draft decoder-layer time:
    - `~81.149 ms`

### Draft Decoder-Layer Attribution

- `gamma=1`
  - proposal:
    - `0.000 ms`
  - catch-up:
    - `36.828 ms`
  - replay / recovery:
    - `8.218 ms`
- `gamma=2`
  - proposal:
    - `30.517 ms`
  - catch-up:
    - `22.360 ms`
  - replay / recovery:
    - `9.316 ms`
- `gamma=3`
  - proposal:
    - `50.862 ms`
  - catch-up:
    - `14.468 ms`
  - replay / recovery:
    - `10.817 ms`
- `gamma=4`
  - proposal:
    - `61.034 ms`
  - catch-up:
    - `10.522 ms`
  - replay / recovery:
    - `9.592 ms`

### Per Saved Target Verify Cost

Relative to the `gamma=1` baseline:

- `gamma=2`
  - saved target verify calls:
    - `10`
  - extra draft decoder-layer time:
    - `17.147 ms`
  - cost per saved verify:
    - `1.715 ms`
- `gamma=3`
  - saved target verify calls:
    - `15`
  - extra draft decoder-layer time:
    - `31.101 ms`
  - cost per saved verify:
    - `2.073 ms`
- `gamma=4`
  - saved target verify calls:
    - `19`
  - extra draft decoder-layer time:
    - `36.103 ms`
  - cost per saved verify:
    - `1.900 ms`

### Interpretation

This gives a much more precise explanation of the current wall-clock failure mode.

- Fewer target verifies are real.
- But each further verify reduction is buying savings with extra draft decoder-layer
  work.
- The dominant growth term is proposal-side single-token draft work.
- Catch-up cost falls as `gamma` increases.
- Replay cost stays meaningful, but it is not the main reason the curve worsens.

So the current optimization priority should not be:

- "only reduce target verify frequency"

It should be:

- reduce proposal-path draft single-token cost
- or reduce proposal-path call count
- while checking that the draft-side savings are larger than any verify-side loss

## Greedy Proposal Confidence Early-Stop

The next experiment explicitly targeted proposal single-token *call count* rather than
proposal single-token *kernel cost*.

### Why This Direction Was Chosen

By this point, the repo had already established two things:

- the compiled HF-native draft single-token path had already been optimized fairly hard
- proposal-path single-token work was still the dominant growth term in the draft-side
  tradeoff

So the next low-risk question became:

- can the proposal loop stop earlier on low-confidence draft steps
- without touching correctness semantics on the verify/correction path?

### Heuristic Added

- New decode config field:
  - `proposal_confidence_threshold`
- Scope:
  - greedy only
- Behavior:
  - if the draft top-1 probability for the current proposal step falls below the
    threshold, the decoder ends the current proposal round early
  - the current token is still proposed
  - the decoder simply does not continue the lookahead chunk deeper

This is intentionally a proposal-policy heuristic, not a sampling-rule change.

### Important Performance Bug Found And Fixed

The first implementation accidentally computed the greedy top-1 probability on every
proposal step even when the heuristic was disabled.

That was a real performance bug because:

- it inserted an extra full-vocabulary `logsumexp` path into the hot proposal loop
- and polluted ordinary benchmark wall-clock even for the baseline path

The fix was:

- only compute greedy top-1 probability when:
  - `proposal_confidence_threshold` is enabled
  - or explicit trace collection is requested

This keeps the default benchmark/mainline path on the old cheap argmax route.

### Formal Benchmark Artifacts

- baseline maintained config:
  - `outputs/benchmarks/benchmark_20260322_060756.json`
- heuristic config:
  - `gamma=2`
  - `proposal_confidence_threshold=0.2`
  - `outputs/benchmarks/benchmark_20260322_060629.json`

### Formal Benchmark Read-Back

- baseline maintained config:
  - target-only:
    - `~1.700 s`
  - speculative:
    - `~1.985 s`
    - `draft_calls = 49`
    - `target_calls = 26`
- heuristic config (`gamma=2`, threshold `0.2`):
  - target-only:
    - `~1.696 s`
  - speculative:
    - `~1.859 s`
    - `draft_calls = 44`
    - `target_calls = 28`

So the heuristic improved speculative wall-clock by roughly:

- `1.985 s -> 1.859 s`

while reducing draft calls:

- `49 -> 44`

but also increasing target calls:

- `26 -> 28`

### Additional Same-Process Steady-State Read-Back

For quick tuning, the draft model was also explored in same-process steady-state runs.

These were not intended as formal benchmark replacements; they were used to read the
direction of the heuristic.

Key read-back:

- `gamma=4`
  - threshold `None`
    - `~2.268 s`
    - `proposal_append_calls = 48`
  - threshold `0.20`
    - `~2.109 s`
    - `proposal_append_calls = 28`
- `gamma=2`
  - threshold `None`
    - `~1.905 s`
    - `proposal_append_calls = 24`
  - threshold `0.20`
    - `~1.809 s`
    - `proposal_append_calls = 17`

### Interpretation

This is the strongest evidence so far that proposal call-count reduction is a real
optimization lever on the current stack.

- Higher threshold:
  - shortens proposal rounds
  - reduces proposal append count
  - reduces total draft calls
  - lowers speculative wall-clock

But the tradeoff is still real:

- shorter proposal rounds also increase target verify frequency

So the question is no longer:

- "does proposal call-count reduction help at all?"

It now becomes:

- how far can proposal-call reduction go before the extra target verify cost eats the
  gain back again?

## Logit-Gap Heuristic Replacement

The next refinement was not to change the policy shape, but to change the signal used
by that policy.

### Why Replace Probability With Logit Gap

The probability-threshold version had one clear drawback:

- when the heuristic was enabled, it needed a log-normalization path
- that means the proposal-stop decision itself paid a `logsumexp`-style tax

The replacement keeps the same high-level policy:

- end a greedy proposal round early when the draft looks uncertain

but changes the signal to:

- `top1_logit - top2_logit`

So the maintained decode config field is now:

- `proposal_logit_gap_threshold`

### Engineering Notes

- The heuristic still runs only for greedy decoding.
- Verify/correction semantics remain unchanged.
- Explicit trace collection can still compute true top-1 probabilities for diagnostic
  visibility, but that is no longer part of the heuristic decision itself.

### Real Read-Back

Formal benchmark artifact:

- `outputs/benchmarks/benchmark_20260322_062420.json`

Config used:

- `gamma = 2`
- `proposal_logit_gap_threshold = 1.0`

Formal benchmark result:

- target-only:
  - `~2.955 s`
- speculative:
  - `~3.054 s`
  - `draft_calls = 41`
  - `target_calls = 29`

### Exploratory Steady-State Sweep

Directional same-process read-back on the maintained SmolLM2 path:

- `gamma = 2`
  - threshold `None`
    - `wall ~= 1.851 s`
    - `draft_calls = 49`
    - `target_calls = 26`
    - `proposal_append_calls = 24`
  - threshold `1.0`
    - `wall ~= 1.661 s`
    - `draft_calls = 41`
    - `target_calls = 29`
    - `proposal_append_calls = 13`

One real draft gap-distribution probe also showed:

- min gap:
  - `0.0`
- mean gap:
  - `~1.399`
- max gap:
  - `5.75`
- many gaps appeared on small discrete steps such as:
  - `0.125`
  - `0.25`

### Interpretation

This replacement solves only part of the earlier problem.

- It avoids the old probability-normalization tax inside the heuristic decision.
- But it still pays for a top-2 extraction on each greedy proposal step when enabled.

That creates a sharper tradeoff:

- small thresholds are often bad
  - they do not shorten proposal rounds enough
  - but they still pay the top-2 extraction cost
- larger thresholds can become worthwhile
  - because the reduction in proposal append count finally dominates the signal cost

So the optimization question has become even more specific:

- not just "what threshold is best?"
- but:
  - "how cheap can the proposal-stop signal itself be made?"
  - and:
  - "can we apply that signal only where the expected saved draft work is large?"

## Replacing Probability Threshold With Logit Gap

The previous greedy proposal early-stop heuristic used a probability signal.

That was not ideal for the current goal because:

- top-1 probability requires `logsumexp`
- but the proposal decision only needs a ranking-strength proxy

So the current mainline now uses:

- `proposal_logit_gap_threshold`
- signal:
  - `top1_logit - top2_logit`

### Why This Is Better For The Current Stack

- it removes `logsumexp` from the heuristic decision path
- the early-stop rule can now be driven by:
  - one `topk(..., k=2)` read
- that is a cleaner fit for the current HF-native proposal hot loop

### Important Scope Clarification

- the heuristic decision itself no longer uses probability normalization
- explicit trace collection can still compute draft token probability for diagnostics
- benchmark/mainline timing keeps `collect_traces = false`
- therefore the ordinary benchmark path no longer pays the old probability-based
  heuristic overhead

### Verification

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`65 passed`)

### Reliable Comparison Artifact

- `outputs/analyses/proposal_logit_gap_compare_20260322_062515.json`

### Shared-Process Comparison

- target-only:
  - `~1.566 s`
- baseline speculative:
  - `gamma=2`
  - no heuristic
  - `~2.159 s`
  - `draft_calls = 49`
  - `target_calls = 26`
- logit-gap heuristic:
  - `gamma=2`
  - `proposal_logit_gap_threshold = 2.0`
  - `~1.945 s`
  - `draft_calls = 41`
  - `target_calls = 32`

### Interpretation

This replacement does not change the high-level tradeoff story.

- reducing proposal single-token work still helps
- but the draft-side savings are partly exchanged for more target verifies

What *does* improve is engineering cleanliness:

- the current heuristic is now cheaper and easier to justify than the probability
  version
- so if proposal early-stop remains part of the HF-native line, the logit-gap version
  is the better maintained form

## Depth-Gated Logit-Gap Follow-up (After Final-Step Fix)

This round finished the `proposal_logit_gap_start_step` migration and then added one
more decoder-side cleanup:

- do not compute logit gap on the final proposal step

That cleanup matters because a final-step heuristic decision cannot change control flow.

### Validation

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`69 passed`)

### Artifacts

- profile:
  - `outputs/profiles/profile_20260322_065118.json`
  - `outputs/profiles/profile_20260322_065202.json`
- benchmark:
  - `outputs/benchmarks/benchmark_20260322_065138.json`
  - `outputs/benchmarks/benchmark_20260322_065222.json`

### Profile comparison

- config:
  - `gamma = 2`
  - `proposal_logit_gap_threshold = 1.0`

- `start_step = 1`
  - speculative wall:
    - `~1.799 s`
  - `draft_calls = 41`
  - `target_calls = 29`
  - `decoder.greedy_proposal_logit_gap`
    - `27 calls`
    - `~15.0 ms`
  - `decoder.propose`
    - `~450.7 ms`
  - `hf.session.append_token`
    - `~326.7 ms`
  - `hf.cudagraphs_decode.thin_forward`
    - `~398.7 ms`

- `start_step = 2`
  - speculative wall:
    - `~1.941 s`
  - `draft_calls = 49`
  - `target_calls = 26`
  - `decoder.greedy_proposal_logit_gap`
    - absent
    - effectively `0 calls`
  - `decoder.propose`
    - `~718.0 ms`
  - `hf.session.append_token`
    - `~616.5 ms`
  - `hf.cudagraphs_decode.thin_forward`
    - `~654.7 ms`

### Interpretation

- Before the final-step fix, delayed activation looked directionally promising.
- After the fix, the interpretation sharpens:
  - with `gamma = 2`, `start_step = 2` leaves no non-final later step where the
    heuristic can actually trigger
  - so `start_step = 2` is effectively a no-heuristic control
- That is why the new profile now shows:
  - zero logit-gap calls
  - more draft single-token work
  - fewer target verifies

### Benchmark comparison

- `start_step = 1`
  - target-only:
    - `~1.471 s`
  - speculative:
    - `~1.734 s`
  - `target_call_reduction_ratio = 54.69%`
  - correctness:
    - exact token/text match

- `start_step = 2`
  - target-only:
    - `~1.510 s`
  - speculative:
    - `~1.770 s`
  - `target_call_reduction_ratio = 59.38%`
  - correctness:
    - exact token/text match

### Practical takeaway

On the maintained `gamma = 2` route:

- `proposal_logit_gap_start_step = 1`
  - remains the only meaningful heuristic setting
- `proposal_logit_gap_start_step >= 2`
  - is effectively disabled once final-step gap work is removed

The next serious optimization target is therefore still:

- draft single-token runtime
- especially `hf.session.append_token` and `hf.cudagraphs_decode.thin_forward`

## Three-Way Interleaved Logit-Gap Compare

This round added a dedicated benchmark runner for:

- `target_only`
- `speculative_logit_gap_on`
- `speculative_logit_gap_off`

The `off` variant is defined explicitly by:

- `proposal_logit_gap_threshold = null`

That is more robust than using `start_step = 2`, which only behaves like "off" on the
current `gamma = 2` route after the final-step skip fix.

### Validation

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`71 passed`)

### Artifacts

- `outputs/benchmarks/benchmark_logit_gap_compare_20260322_070709.json`
- `outputs/benchmarks/benchmark_logit_gap_compare_20260322_070908.json`

### Read-back (`repeat_runs = 5`)

- target-only:
  - `wall ~= 1.600 s`
  - `wall std ~= 0.089 s`
- logit-gap on:
  - `wall ~= 1.673 s`
  - `wall std ~= 0.022 s`
  - `target_calls = 29`
  - `draft_calls = 41`
- logit-gap off:
  - `wall ~= 1.791 s`
  - `wall std ~= 0.025 s`
  - `target_calls = 26`
  - `draft_calls = 49`

### Interpretation

The three-way interleaved runner resolved an important ambiguity:

- logit-gap on is clearly better than logit-gap off under shared-process measurement
- the heuristic saves:
  - about `0.118 s`
  - by trading:
    - `8` fewer draft calls
    - for `3` more target calls
- the remaining gap to target-only is now much smaller than earlier separate-run
  measurements suggested

So the runner did what we wanted:

- it reduced noise enough to clarify that the heuristic is directionally real
- but it also confirmed that the system is still not across the line yet

## Draft Append-Token Deep Dive

Used the existing session forward-breakdown probe on the maintained draft path and on
an otherwise-matched shadow draft with compile disabled.

### Artifact

- `outputs/analyses/logit_gap_compare_and_draft_append_token_breakdown_20260322_070714.json`

### Wrapper-level result

- compiled draft append-token:
  - total wrapper wall:
    - `~25.76 ms`
  - `hf.session.append_token.forward`
    - `~25.41 ms`
  - `hf.forward_causal_lm.cudagraphs_dispatch`
    - `~25.10 ms`
  - prepare/cache-position/commit:
    - negligible

- shadow no-compile append-token:
  - total wrapper wall:
    - `~30.22 ms`
  - `hf.session.append_token.forward`
    - `~29.96 ms`
  - `hf.forward_causal_lm.model_call`
    - `~29.87 ms`
  - prepare/cache-position/commit:
    - negligible

### Internal attribution result

- compiled path:
  - no module-group stats were captured
- interpretation:
  - the `cudagraphs` path likely bypasses the Python-level module-hook based
    attribution machinery

- shadow path:
  - module groups are dominated by:
    - `decoder_layers_total`
  - `embed_tokens`, `lm_head`, and `norm` are much smaller

### Practical takeaway

This narrows the problem substantially:

- wrapper overhead is not the issue
- prepare/cache-position/commit are not the issue
- the real cost is inside the forward itself
- the compiled path is already somewhat better than the shadow path, but not enough

That means the next deeper questions should be about one of two things:

- can we avoid some draft single-token forwards entirely?
- can we change the forward kernel/runtime path without leaving the HF-native line?

## Thin-vs-Generic CUDAGraphs Probe

To answer whether the thin single-token specialization itself still had meaningful
headroom, the runtime probe was extended to expose two extra direct kernels when the
compiled forward is the cudagraphs decode wrapper:

- `cudagraphs_generic_forward_cached_single_token_direct`
- `cudagraphs_thin_forward_cached_single_token_direct`

### Validation

- `ruff check src/specdec tests`
  - pass
- `pytest tests`
  - pass (`76 passed`)

### Artifact

- `outputs/analyses/draft_cudagraphs_thin_vs_generic_probe_20260322_072218.json`

### Read-back

- compiled draft:
  - `forward_causal_lm_cached_single_token_compiled`
    - `~25.10 ms`
  - `compiled_forward_cached_single_token_direct`
    - `~24.87 ms`
  - `cudagraphs_generic_forward_cached_single_token_direct`
    - `~25.40 ms`
  - `cudagraphs_thin_forward_cached_single_token_direct`
    - `~25.37 ms`

### Interpretation

This is the decisive result for route 2:

- thin vs generic inside the cudagraphs path differs by only about:
  - `0.03 ms`
- that is effectively no remaining headroom at this level

So the local runtime/kernel branch has now been checked pretty directly, and it does
not look like the main remaining bottleneck.

## Return To Route 1: Threshold Sweep

After the thin/generic probe, the work pivoted back to reducing draft single-token call
count directly via proposal policy.

### Artifact

- `outputs/analyses/logit_gap_threshold_sweep_interleaved_20260322_072506.json`

### Interleaved sweep (`gamma = 2`)

- target-only:
  - `~1.671 s`
- off:
  - `~1.899 s`
  - `draft_calls = 49`
  - `target_calls = 26`
- threshold `1.0`
  - `~1.734 s`
  - `draft_calls = 41`
  - `target_calls = 29`
- threshold `1.5`
  - `~1.795 s`
  - `draft_calls = 41`
  - `target_calls = 31`
- threshold `2.0`
  - `~1.865 s`
  - `draft_calls = 41`
  - `target_calls = 32`
- threshold `3.0`
  - `~1.800 s`
  - `draft_calls = 39`
  - `target_calls = 33`

### Practical takeaway

- threshold `1.0` remains the best tested point on the maintained path
- increasing the threshold further trades too much target-side work back in
- so simple threshold tuning on `gamma = 2` looks close to exhausted
