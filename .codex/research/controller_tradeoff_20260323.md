# Controller Tradeoff Follow-Up (2026-03-23)

## Goal

Answer a narrower question than the earlier controller sweeps:

> On the maintained SmolLM2 HF-native path, when a guardrail reduces draft
> proposal work but increases target verify frequency, which side is actually
> more expensive in wall-clock terms?

This note continues from:

- `.codex/research/cost_model_controller_and_joint_search_20260322.md`
- `.codex/research/proposal_policy_joint_search_20260322.md`
- `.codex/research/optimization_opportunities_20260322.md`

## Maintained setup

- Draft: `HuggingFaceTB/SmolLM2-135M`
- Target: `HuggingFaceTB/SmolLM2-1.7B`
- Runtime:
  - draft: `static cache + torch.compile(..., backend='cudagraphs')`
  - target: `dynamic cache + cached_batched`
- Decoding:
  - `greedy`
  - `gamma = 2`

## Configs used

- Heuristic baseline:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- Round controller, `best_total_score`:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv40_20260323.yaml`
- Round controller, `greedy_marginal`:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_greedy_marginal_fv40_20260323.yaml`
- Round controller, `greedy_marginal + after_full_accept guardrail(1.0)`:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_greedy_marginal_guardrail_1_0_fv40_20260323.yaml`

## Experiment 1: real-model shared-process controller compare

Artifact:

- `outputs/analysis/controller_compare/controller_compare_20260323_014716_426207.json`

Method:

- shared loaded models
- interleaved scenarios in one process
- `1` warmup run
- `7` measured runs

Mean results:

| Scenario | Wall Time (s) | Tok/s | Target Calls | Draft Calls | Acceptance |
|----------|---------------|-------|--------------|-------------|------------|
| target_only | 1.5083 | 42.48 | 64 | 0 | N/A |
| heuristic | 1.7207 | 37.20 | 29 | 41 | 0.9024 |
| best_total_score | 1.7700 | 36.17 | 31 | 41 | 0.8293 |
| greedy_marginal | 1.7658 | 36.26 | 31 | 41 | 0.8293 |
| greedy_marginal + guardrail 1.0 | 1.7373 | 36.84 | 35 | 37 | 0.8378 |

Key observations:

1. `heuristic` remained the fastest speculative variant.
2. `best_total_score` and `greedy_marginal` were effectively tied on this path.
3. `greedy_marginal + guardrail(1.0)` improved over bare `greedy_marginal`:
   - wall-clock:
     - `1.7658 s -> 1.7373 s`
     - about `28.5 ms` faster
   - draft calls:
     - `41 -> 37`
     - saved `4`
   - target calls:
     - `31 -> 35`
     - added `4`
4. Even after that improvement, the guardrail line still trailed heuristic:
   - `1.7373 s` vs `1.7207 s`
   - about `16.6 ms` slower

## Experiment 2: first-gap readback on the real `after_full_accept` rounds

Method:

- one traced real-model run on the `greedy_marginal` line
- collected the first draft gap for rounds where:
  - `proposal_round_state == "after_full_accept"`

Observed first-gap values:

- count: `24`
- min: `0.0625`
- max: `5.5`
- mean: `1.3177`

Representative values:

- low bucket:
  - `0.0625`
  - `0.125`
  - `0.25`
  - `0.375`
  - `0.5`
  - `0.625`
  - `0.75`
  - `0.875`
- medium / high bucket:
  - `1.0`
  - `1.125`
  - `1.5625`
  - `1.625`
  - `2.5`
  - `2.625`
  - `4.375`
  - `5.25`
  - `5.5`

Interpretation:

- a guardrail threshold near `1.0` is not arbitrary on this prompt
- it cuts into a real low-gap cluster rather than acting on only a few extreme outliers

## Experiment 3: traced guardrail behavior

Method:

- one traced real-model run for:
  - `greedy_marginal`
  - `greedy_marginal + guardrail(1.0)`

Observed:

- without guardrail:
  - `draft_model_calls = 41`
  - `target_model_calls = 31`
  - `guardrail_hits = 0`
- with guardrail:
  - `draft_model_calls = 37`
  - `target_model_calls = 35`
  - `guardrail_hits = 15`
  - all `15` hits occurred in:
    - `proposal_round_state == "after_full_accept"`

Representative hit gaps under threshold `1.0`:

- `0.0`
- `0.125`
- `0.25`
- `0.375`
- `0.5`
- `0.625`
- `0.75`
- `0.875`

Interpretation:

- the guardrail is active in the intended state, not accidentally elsewhere
- it really is replacing draft continuation work with more frequent target verifies

## Experiment 4: draft-vs-target microcost readback

Artifacts:

- `outputs/analysis/controller_tradeoff_20260323/decode_runtime_probe_20260323_015826.json`
- `outputs/analysis/controller_tradeoff_20260323/target_verify_forward_breakdown_probe_20260323_015831.json`
- `outputs/analysis/controller_tradeoff_20260323/target_verify_forward_breakdown_probe_20260323_015836.json`

Measured probe values:

- Draft runtime:
  - `session_fork`:
    - about `5.924 ms`
  - `append_token_from_fork`:
    - about `32.938 ms`
  - `append_token_sequence_from_fork` for 2 tokens:
    - about `60.974 ms`
  - `append_tokens_from_fork` for 2 tokens:
    - about `34.162 ms`
- Target verify wrapper:
  - proposal length `1`:
    - about `25.744 ms`
  - proposal length `2`:
    - about `40.994 ms`

Target verify module composition:

- length `1`:
  - `decoder_layers_total` dominated:
    - about `96.2%`
- length `2`:
  - `decoder_layers_total` dominated:
    - about `97.9%`

Interpretation:

1. The microcost ranking matches the benchmark tradeoff direction:
   - one draft single-token append is more expensive than one 1-token target verify
   - roughly:
     - `32.94 ms` vs `25.74 ms`
     - spread:
       - about `7.19 ms`
2. That spread is strikingly close to the real guardrail exchange result:
   - `4` fewer draft calls
   - `4` more target calls
   - wall-clock improvement:
     - about `28.5 ms`
   - implied net gain per exchanged call:
     - about `7.1 ms`
3. So the guardrail’s improvement is not accidental noise.
   - It is consistent with the measured kernel-level cost asymmetry.

## Experiment 5: guardrail threshold sweep

Artifact:

- `outputs/analysis/controller_tradeoff_20260323/guardrail_threshold_sweep_20260323_020700_578871.json`

Method:

- shared loaded models
- interleaved scenarios in one process
- `1` warmup run
- `5` measured runs
- compared:
  - `heuristic`
  - `greedy_marginal`
  - `guardrail_0.25`
  - `guardrail_0.5`
  - `guardrail_1.0`
  - `guardrail_1.5`

Ranking by wall-clock:

| Scenario | Wall Time (s) | Target Calls | Draft Calls | Acceptance |
|----------|---------------|--------------|-------------|------------|
| heuristic | 1.7211 | 29 | 41 | 0.9024 |
| guardrail_1.0 | 1.7356 | 35 | 37 | 0.8378 |
| guardrail_0.5 | 1.7383 | 35 | 37 | 0.8378 |
| guardrail_1.5 | 1.7448 | 35 | 37 | 0.8378 |
| greedy_marginal | 1.7630 | 31 | 41 | 0.8293 |
| guardrail_0.25 | 1.7995 | 34 | 40 | 0.7750 |

Additional traced single-run readback:

- threshold `0.25`
  - guardrail hits: `4`
  - draft calls: `40`
  - target calls: `34`
- threshold `0.5`
  - guardrail hits: `8`
  - draft calls: `37`
  - target calls: `35`
- threshold `1.0`
  - guardrail hits: `15`
  - draft calls: `37`
  - target calls: `35`
- threshold `1.5`
  - guardrail hits: `18`
  - draft calls: `37`
  - target calls: `35`

Interpretation:

1. There is a real plateau between `0.5` and `1.5`.
2. Even though `1.0` and `1.5` hit more rounds than `0.5`, they do not change the
   final call counts further on this prompt.
3. That means many additional guardrail hits in that band land on rounds whose
   downstream decode accounting ends up equivalent at the run-summary level.
4. Threshold `0.25` is too conservative:
   - it does not save enough draft work
   - and it also damages acceptance more sharply

## Current conclusion

The strongest current read is:

1. `heuristic gap 1.0` is still the best maintained policy on wall-clock.
2. `greedy_marginal` by itself does not currently outperform `best_total_score`.
3. `after_full_accept` guardrails are real and useful:
   - they improve the `greedy_marginal` line
   - and they do so for understandable cost reasons
4. But they are not yet enough to beat heuristic.

## What this changes about the next step

The next best move is no longer “just keep tuning thresholds.”

The more promising next questions are:

1. Can we reduce target cached-batched verify runtime itself?
   - because guardrails improve when a target verify is still cheaper than a draft append
   - but heuristic wins partly because it avoids too many extra target verifies
2. Can we make the controller choose guardrails only when the expected replacement
   really is favorable?
   - not just from a threshold
   - but from a direct expected-cost decision using:
     - observed gap
     - current round state
     - maybe remaining budget / recent acceptance
3. Can we cut draft proposal cost further without hurting acceptance?
   - if draft single-token append drops meaningfully, the guardrail advantage will shrink
   - and the best controller strategy may change again

## Short version

This round resolved an important ambiguity:

- The guardrail does not help because of luck.
- It helps because, on this stack, one draft single-token append is indeed more
  expensive than one short target verify.
- The remaining problem is that the current guardrail still buys that saving too
  often at the cost of extra target verifies, so the total policy remains slightly
  worse than the simpler heuristic baseline.
