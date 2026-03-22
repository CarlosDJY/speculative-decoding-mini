# Prompt-Set Mismatch Root Cause 2026-03-23

## Question

After the prompt-set compare surfaced a `6 / 10` correctness match rate, we
wanted to determine where the mismatch actually lives:

- the compare runner
- the target-only reference path
- or the maintained greedy speculative path itself

## Scope

Investigated the four prompts that mismatch across all speculative variants:

- `prompt_3`
  - `In a production Python service, the most important reliability practice is`
- `prompt_6`
  - `A concise explanation of gradient descent is`
- `prompt_9`
  - `An effective software engineering workflow usually includes`
- `prompt_10`
  - `In natural language processing, tokenization matters because`

The first pass used the heuristic speculative path because the same four prompts
were already known to mismatch for:

- `heuristic`
- `gain_vs_stop`
- `runtime_aligned`

That makes the heuristic path the smallest reproduction.

## Artifacts

- direct mismatch reproduction:
  - `outputs/analysis/mismatch_diagnostics_20260323.json`
- incremental-vs-exact root-cause probe:
  - `outputs/analysis/mismatch_root_cause_probe_20260323.json`
- fresh round alignment probe:
  - `outputs/analysis/mismatch_round_alignment_probe_20260323.json`
- live-prefix probe:
  - `outputs/analysis/mismatch_live_prefix_probe_20260323.json`
- live-round argmax probe:
  - `outputs/analysis/mismatch_live_round_argmax_probe_20260323.json`
- follow-up compare:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_followup/benchmark_proposal_policy_prompt_set_compare_20260323_090658_881900.json`

## Step 1: Reproduce Outside the Compare Runner

I ran the four mismatch prompts directly with:

- target-only exact baseline
- heuristic speculative decoder

without going through the prompt-set compare runner.

Result:

- all four prompts still mismatched
- the first mismatch index matched the prompt-set benchmark result
- the mismatch landed inside a concrete round event:
  - either `correction_token_id`
  - or `extra_token_id`

Examples:

- `prompt_3`
  - first mismatch at generated token `34`
  - exact token:
    - `,`
  - speculative token:
    - ` to`
  - mismatch landed on:
    - `correction_token_id`
- `prompt_6`
  - first mismatch at generated token `8`
  - exact token:
    - `##`
  - speculative token:
    - `Grad`
  - mismatch landed on:
    - `extra_token_id`
- `prompt_9`
  - first mismatch at generated token `27`
  - exact token:
    - ` Documentation`
  - speculative token:
    - ` De`
  - mismatch landed on:
    - `extra_token_id`
- `prompt_10`
  - first mismatch at generated token `28`
  - exact token:
    - ` then`
  - speculative token:
    - ` draw`
  - mismatch landed on:
    - `correction_token_id`

Conclusion:

- the compare runner is not manufacturing the mismatch

## Step 2: Check Target-Only Incremental Cached Against Exact Full-Forward

I compared:

- `generate_autoregressive_exact_result(...)`
- `generate_autoregressive_incremental_result(...)`

on the same four prompts.

Result:

- `prompt_3`
  - incremental cached mismatched exact at the same first mismatch index as
    speculative
- `prompt_6`
  - incremental cached also mismatched exact at the same first mismatch index
- `prompt_10`
  - incremental cached also mismatched exact at the same first mismatch index
- `prompt_9`
  - incremental cached matched exact

Interpretation:

- there is already evidence that cached target-session evolution can drift away
  from the exact full-forward baseline on this stack
- but `prompt_9` shows that the prompt-set issue is not explained by plain
  incremental cached target drift alone

## Step 3: Fresh Cached Round Probe

For the mismatch round of each prompt, I reconstructed the exact round-start
prefix from the target-only exact output and compared:

- exact per-step argmax from full forward
- fresh cached per-step argmax from:
  - `target.next_token_logits_many(prefix_before_round, proposed_ids, include_next_after_last=True)`

Result:

- `prompt_3`
  - exact:
    - `[",", "\\n"]`
  - fresh cached:
    - `[",", "\\n"]`
- `prompt_6`
  - exact:
    - `["\\n", "\\n", "##"]`
  - fresh cached:
    - `["\\n", "\\n", "##"]`
- `prompt_9`
  - exact:
    - `["\\n", "-", " Documentation"]`
  - fresh cached:
    - `["\\n", "-", " Documentation"]`
- `prompt_10`
  - exact:
    - `[" and", " then", " meaningful"]`
  - fresh cached:
    - `[" and", " draw", " meaningful"]`

Interpretation:

- `prompt_3`, `prompt_6`, and `prompt_9`:
  - fresh cached verify matches the exact baseline on the mismatch round
- `prompt_10`:
  - even fresh cached multi-token verify already disagrees with exact full-forward

This is the first hard split in the root cause.

## Step 4: Check the Live Logical Prefix

To rule out prefix-bookkeeping mistakes, I instrumented the live decoder and
captured, at the mismatch round:

- `target_session.prefix_token_ids`
- `deferred_target_token_id`
- the combined logical prefix

Then I compared that logical prefix against the exact round-start prefix.

Result:

- all four prompts had:
  - `logical_prefix_matches_exact_prefix_before_round = true`

Interpretation:

- the maintained path is not diverging because it is feeding the wrong token-id
  prefix into the target round
- the logical prefix is correct
- the problem is in the cached target state / logits, not in prefix reconstruction

## Step 5: Compare Live Cached Round Argmaxes

Finally, I compared three sequences on the mismatch round:

- exact full-forward argmaxes
- fresh cached argmaxes
- live cached argmaxes from the actual maintained speculative run

### `prompt_3`

- exact:
  - `[",", "\\n"]`
- fresh cached:
  - `[",", "\\n"]`
- live cached:
  - `[" to", "\\n"]`

### `prompt_6`

- exact:
  - `["\\n", "\\n", "##"]`
- fresh cached:
  - `["\\n", "\\n", "##"]`
- live cached:
  - `["\\n", "\\n", "Grad"]`

### `prompt_9`

- exact:
  - `["\\n", "-", " Documentation"]`
- fresh cached:
  - `["\\n", "-", " Documentation"]`
- live cached:
  - `["\\n", "-", " De"]`

### `prompt_10`

- exact:
  - `[" and", " then", " meaningful"]`
- fresh cached:
  - `[" and", " draw", " meaningful"]`
- live cached:
  - `[" and", " draw", " meaningful"]`

## Root-Cause Conclusion

The mismatch is not coming from the compare runner.

The exact target-only full-forward baseline is also not the culprit.

The maintained greedy speculative path is the source of the mismatch, with two
distinct failure modes:

### Failure mode A: live target-session drift

Applies to:

- `prompt_3`
- `prompt_6`
- `prompt_9`

Evidence:

- logical prefix matches exact
- fresh cached verify matches exact
- live cached verify does not match exact

Interpretation:

- the cached target session state has drifted away from the logits that should
  correspond to that logical prefix
- this drift is introduced by the maintained cross-round target-state evolution
  logic, not by the compare layer

### Failure mode B: fresh multi-token cached verify mismatch

Applies to:

- `prompt_10`

Evidence:

- logical prefix matches exact
- fresh cached verify already disagrees with exact
- live cached verify matches the same wrong fresh cached answer

Interpretation:

- on this prompt, the mismatch is already present in the fresh multi-token
  cached verify path itself
- so even without accumulated live-session drift, the current
  `append_tokens(...)`-based batched verify path is not fully exact against the
  full-forward baseline

## What This Means for the Repository

The prompt-set mismatch should now be attributed to:

- the maintained HF-native greedy cached-batched speculative path

It should not be attributed to:

- the prompt-set compare runner
- the prompt-file machinery
- the target-only exact/full-forward baseline

## Follow-Up Real-Model Compare

I also ran a new three-way prompt-set compare on current HEAD:

- heuristic
- gain-vs-stop
- runtime-aligned

Artifact:

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_followup/benchmark_proposal_policy_prompt_set_compare_20260323_090658_881900.json`

Aggregate result:

- target-only:
  - `1.770343 s`
  - `36.351377 tok/s`
- heuristic:
  - `1.786247 s`
  - `36.155813 tok/s`
- gain-vs-stop:
  - `1.552796 s`
  - `41.540722 tok/s`
- runtime-aligned:
  - `1.634519 s`
  - `39.462840 tok/s`

Ranking:

1. `gain_vs_stop`
2. `runtime_aligned`
3. `heuristic`

Prompt-level winner counts in this follow-up run:

- `gain_vs_stop`
  - `9 / 10`
- `runtime_aligned`
  - `1 / 10`

Correctness remained unchanged:

- each speculative variant matched target-only on only `6 / 10` prompts
- the same mismatch set persisted:
  - `prompt_3`
  - `prompt_6`
  - `prompt_9`
  - `prompt_10`

## Small Engineering Fix Done During This Pass

The prompt-set compare CLI hit a Windows console encoding failure after the
benchmark had already completed and saved JSON.

Fix:

- hardened `src/specdec/cli.py::_print_json_payload(...)`
- it now falls back to ASCII-safe plain printing even if `console.print_json(...)`
  itself raises `UnicodeEncodeError`

Regression test:

- `tests/test_cli.py`

## Practical Next Step

The next high-leverage direction is not controller tuning.

It is to repair the maintained greedy cached-batched target path, most likely by
separating and validating these two subproblems independently:

1. cross-round live target-session drift
2. fresh multi-token cached verify mismatch against exact full-forward

Only after that should prompt-set wall-clock comparisons be treated as
fully trustworthy optimization signals.
