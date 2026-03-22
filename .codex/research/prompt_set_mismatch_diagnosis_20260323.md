# Prompt-Set Mismatch Diagnosis 2026-03-23

## Goal

Diagnose the four prompt-set correctness mismatches surfaced by the
proposal-policy prompt-set compare and determine whether the fault is in:

- the compare runner
- the target-only reference kernel
- or the maintained greedy speculative decoder path itself

This note also records the new real-model three-way prompt-set rerun.

## Scope

The investigation used the maintained SmolLM2 HF-native path:

- draft:
  - `HuggingFaceTB/SmolLM2-135M`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- heuristic config:
  - `.codex/configs/smollm2_proposal_policy_heuristic_20260323.yaml`
- prompt file:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`
- sampling:
  - `greedy`
- verify path:
  - `cached_batched`

## First Conclusion

The compare runner itself is not the primary problem.

`src/specdec/benchmarking.py` does not reinterpret correctness in any complex
way. The prompt-set compare path:

- runs target-only via `generate_autoregressive_result(...)`
- runs speculative via `decoder.generate(...)`
- compares them with `_build_correctness(...)`

and `_build_correctness(...)` is only direct equality on:

- generated token ids
- generated text
- full text

So the mismatch is not being introduced by post-processing in benchmarking.

## Relevant Code Path

Key functions:

- prompt-set compare runner:
  - `src/specdec/benchmarking.py`
  - `benchmark_transformers_proposal_policy_prompt_set_compare_configs(...)`
- correctness builder:
  - `src/specdec/benchmarking.py`
  - `_build_correctness(...)`
- target-only kernel routing:
  - `src/specdec/autoregressive.py`
  - `resolve_target_only_reference_kernel(...)`
- target-only execution:
  - `src/specdec/autoregressive.py`
  - `generate_autoregressive_result(...)`
- maintained greedy speculative path:
  - `src/specdec/decoder.py`
  - `SpeculativeDecoder.generate(...)`
- cached-batched target verification:
  - `src/specdec/decoder.py`
  - `_prepare_target_cached_batched_round(...)`
- deferred target commit:
  - `src/specdec/decoder.py`
  - `_advance_target_session_after_commit(...)`

Important routing detail:

- for `decode.target_verify_mode = "cached_batched"`,
  `resolve_target_only_reference_kernel(...)` selects:
  - `exact_full_forward`

That means the prompt-set benchmark is intentionally comparing the maintained
cached-batched speculative path against an exact full-forward target-only
baseline, not against the target model's incremental cached path.

## Summary Diagnosis

The four mismatching prompts do not all fail for the same reason.

They split into two categories:

1. `exact_full_forward` reference mismatch
2. maintained decoder target-session drift

The most important practical read-back is:

- the compare runner is not the root cause
- the root cause is split between:
  - reference-kernel disagreement on the target model path
  - and genuine decoder-side cache-state drift across rounds

## Prompt-by-Prompt Diagnosis

### Prompt 3

Prompt:

- `In a production Python service, the most important reliability practice is`

First mismatch:

- token index `34`

Observed round:

- round `17`
- rejection on proposal token `[30]`
- corrected token:
  - `288`

Kernel comparison on the same logical prefix:

- exact full-forward:
  - next tokens:
    - `[28, 284]`
- fresh cached-batched verify from rebuilt prefix:
  - next tokens:
    - `[28, 198]`
- incremental cached target-only:
  - next tokens:
    - `[28, 198]`
- maintained speculative path:
  - also follows:
    - `[28, 198]`

Interpretation:

- this mismatch is not caused by the compare runner
- the maintained speculative path is following cached-path semantics here
- the disagreement is between:
  - `exact_full_forward`
  - and:
    - cached/incremental verification semantics

Classification:

- primarily `reference-kernel mismatch`

### Prompt 6

Prompt:

- `A concise explanation of gradient descent is`

First mismatch:

- token index `8`

Observed round:

- round `4`
- accepted proposal:
  - `[198, 198]`
- extra token:
  - maintained path emitted:
    - `39844`

Kernel comparison on the same logical prefix:

- exact full-forward:
  - `[198, 198, 712]`
- fresh cached-batched verify from rebuilt prefix:
  - `[198, 198, 712]`
- incremental cached target-only:
  - `[198, 198, 39844]`
- actual maintained decoder round:
  - `[198, 198, 39844]`

Additional critical observation:

- the actual decoder's `target_session.prefix_token_ids` and current argmax
  looked logically correct before the round
- but running cached-batched verify on that in-flight session produced a
  different result than rebuilding a fresh session from the same logical prefix

Interpretation:

- this is not just a baseline-choice issue
- the maintained decoder is carrying a target-side cached state that has drifted
  from a fresh session for the same prefix

Classification:

- `decoder target-session drift`

### Prompt 9

Prompt:

- `An effective software engineering workflow usually includes`

First mismatch:

- token index `27`

Observed round:

- round `12`
- accepted proposal:
  - `[198, 29]`
- extra token:
  - maintained path emitted:
    - `1413`

Kernel comparison on the same logical prefix:

- exact full-forward:
  - `[198, 29, 37140]`
- fresh cached-batched verify from rebuilt prefix:
  - `[198, 29, 37140]`
- incremental cached target-only:
  - `[198, 29, 37140]`
- actual maintained decoder round:
  - `[198, 29, 1413]`

Interpretation:

- this one is the cleanest decoder bug in the set
- all clean references agree
- only the maintained in-flight target session disagrees

Classification:

- `decoder target-session drift`

### Prompt 10

Prompt:

- `In natural language processing, tokenization matters because`

First mismatch:

- token index `28`

Observed round:

- round `14`
- accepted proposal:
  - `[284]`
- correction token:
  - maintained path emitted:
    - `2634`

Kernel comparison on the same logical prefix:

- exact full-forward:
  - `[284, 965, 8993]`
- fresh cached-batched verify from rebuilt prefix:
  - `[284, 2634, 6579]`
- incremental cached target-only:
  - `[284, 2634, 6579]`
- actual maintained decoder round:
  - `[284, 2634, 6579]`

Interpretation:

- the first mismatch is again a disagreement between:
  - exact full-forward
  - and:
    - cached/incremental semantics
- there is also a later divergence:
  - speculative vs incremental first differ again at token index `42`
- so prompt 10 contains:
  - an initial reference-kernel mismatch
  - plus later downstream decoder divergence

Classification:

- first mismatch:
  - `reference-kernel mismatch`
- later behavior:
  - `mixed`, with downstream decoder drift still present

## Bottom-Line Diagnosis

For the four original mismatch prompts:

- `prompt_3`
  - primarily reference-kernel mismatch
- `prompt_6`
  - decoder target-session drift
- `prompt_9`
  - decoder target-session drift
- `prompt_10`
  - first mismatch from reference-kernel mismatch, with later mixed behavior

So the answer to "where is the bug?" is:

- not in the compare runner
- partly in the chosen exact target-only reference relative to the HF cached path
- and partly in the maintained decoder's target-session state across deferred
  cached-batched rounds

## New Real-Model Three-Way Prompt-Set Compare

Rerun artifact:

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_rerun/benchmark_proposal_policy_prompt_set_compare_20260323_090212_368735.json`

Headline result:

- target-only:
  - `1.788269 s`
  - `35.907398 tok/s`
- heuristic:
  - `1.734920 s`
  - `37.258939 tok/s`
- gain-vs-stop:
  - `1.506435 s`
  - `42.765328 tok/s`
- runtime-aligned:
  - `1.598963 s`
  - `40.365307 tok/s`

Ranking:

1. `gain_vs_stop`
2. `runtime_aligned`
3. `heuristic`

Correctness on the rerun remains:

- `6 / 10` prompts matched for all three speculative variants
- same mismatch set:
  - `prompt_3`
  - `prompt_6`
  - `prompt_9`
  - `prompt_10`

Prompt-level winner summary on the rerun:

- `gain_vs_stop`
  - won all `10 / 10` prompts by wall-clock

Interpretation:

- absolute wall-clock improved relative to the earlier run
- the relative ranking remained stable:
  - `gain_vs_stop` still wins
  - `runtime_aligned` still beats the heuristic baseline
- correctness did not improve on its own

## Engineering Follow-Up

During this iteration I also fixed a separate operational issue:

- the CLI could raise `UnicodeEncodeError` on native Windows when `rich`
  tried to pretty-print payload JSON containing characters not representable in
  `gbk`

Updated file:

- `src/specdec/cli.py`

Current behavior:

- prefer pretty Unicode JSON when the active console encoding supports it
- otherwise fall back to ASCII-safe JSON output via plain `print(...)`

This does not change benchmark logic; it only prevents successful commands from
failing during the final print stage.

## Recommended Next Step

There are now two separate follow-up tracks:

1. correctness track
   - separate "exact baseline mismatch" from "decoder drift" in benchmark
     reporting
   - add an explicit diagnostic mode that records:
     - exact full-forward
     - fresh cached-batched
     - incremental cached
     - maintained speculative
     on the same culprit round
2. runtime track
   - continue using the prompt-set compare runner for wall-clock ranking
   - keep `gain_vs_stop` as the current best runtime controller on this stack

If the next goal is correctness-first, the highest-leverage next step is to make
the benchmark report both:

- exact-baseline correctness
- cached-baseline correctness

so controller work and kernel-alignment work stop being conflated.
