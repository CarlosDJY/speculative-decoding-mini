# Live Target Extra Refresh Follow-Up 2026-03-23

## Goal

Try one last narrow repair for the reference-unambiguous live cache corruption
cases on the maintained HF-native greedy cached-batched path, without bringing
back the broad regressions from the earlier “refresh when deferred token exists”
spike.

The key constraint was:

- if the repair still looked broad, fragile, or expensive, stop

## Starting Point

Before this follow-up:

- prompt-set exact correctness was:
  - `6 / 10`
- the four mismatch prompts were:
  - `prompt_3`
  - `prompt_6`
  - `prompt_9`
  - `prompt_10`
- the earlier selective-refresh spike was already rejected because it:
  - repaired some prompts
  - introduced new regressions
  - and pushed target work too high

The cleanest confirmed live-drift cases remained:

- `prompt_6`
  - `A concise explanation of gradient descent is`
- `prompt_9`
  - `An effective software engineering workflow usually includes`

## Key Probe Read-Back

### `prompt_9`

The deeper round probe showed:

- fresh batched last-row top-1 stayed aligned with fresh full-prefix top-1
- live cached state drifted away from both
- the visible mismatch landed on the extra-token row
- the decisive mismatch round had:
  - live extra-row gap:
    - `0.0`
  - live extra-row top-1:
    - `1413`
  - fresh batched/full extra-row top-1:
    - `37140`

### `prompt_6`

The same kind of probe showed the failure is structurally similar, but slightly
less knife-edge:

- the first live-vs-fresh extra-row top-1 divergence happened on round `4`
- it also landed on the extra-token row
- the critical round had:
  - live extra-row gap:
    - `0.125`
  - live extra-row top-1:
    - `39844`
  - fresh batched/full extra-row top-1:
    - `712`

### Important negative probe

I also spiked a more “root-cause-ish” idea:

- always pass explicit `cache_position` on the dynamic HF path

Result:

- no meaningful change to the `prompt_9` drift signature
- so that path was not kept

## New Repair Rule

Implemented a much narrower helper in:

- `src/specdec/decoder.py`
  - `_maybe_refresh_live_target_extra_logits(...)`

It only fires when all of the following are true:

- deterministic greedy verify is active
- `target_verify_mode == "cached_batched"`
- the target path is the maintained HF session path
- there is a deferred target token
- the live extra-row top-1 / top-2 logit gap is small:
  - `<= 0.125`
- fresh batched and fresh full references agree on the extra-row top-1
- live disagrees with that shared top-1

When it fires, it does **not** refresh the whole round logic. It only:

1. rebuilds a fresh batched target session from the pre-round prefix
2. replaces the extra-token logits row with the fresh batched row
3. swaps the live target session state to that same fresh batched session

This keeps the repair tightly focused on the extra-token live-drift case and
avoids touching correction-row semantics.

## Why This Version Was Acceptable

This is still a workaround, but it is meaningfully safer than the earlier broad
refresh attempt because:

- it is triggered by a specific observed failure signature
- it requires fresh batched and fresh full to already agree
  - so it avoids stepping into prompt-set cases that are reference-ambiguous
- on the 10-prompt file it fired only twice

Those two refresh events were:

- `prompt_6`
  - prefix length:
    - `15`
  - deferred token:
    - `30`
  - proposed ids:
    - `[198, 198]`
  - top-1:
    - `39844 -> 712`
- `prompt_9`
  - prefix length:
    - `34`
  - deferred token:
    - `20931`
  - proposed ids:
    - `[198, 29]`
  - top-1:
    - `1413 -> 37140`

## Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest tests/test_decoder_greedy.py -q`
  - `45 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `164 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

Added focused unit coverage for the new helper:

- refresh applies when:
  - live extra row disagrees
  - fresh batched and fresh full agree
- refresh is skipped when:
  - fresh batched and fresh full disagree

## Real-Model Result

Artifact:

- `outputs/analysis/live_target_extra_refresh_followup_20260323/live_target_extra_refresh_followup_summary.json`

Read-back:

- exact prompt-set correctness improved:
  - `6 / 10 -> 8 / 10`
- repaired:
  - `prompt_6`
  - `prompt_9`
- still unresolved:
  - `prompt_3`
    - live drift, but not covered by this extra-row-only repair
  - `prompt_10`
    - fresh cached-batched verify mismatch against exact full-forward

Additional read-back from the same artifact:

- refresh event count:
  - `2`
- total exact wall-clock over the 10 prompts:
  - `17.339 s`
- total speculative wall-clock over the 10 prompts:
  - `20.284 s`

So this repair meaningfully improves correctness, but does **not** solve the
separate wall-clock problem.

## Honest Conclusion

This was worth keeping because:

- it materially improves exact correctness
- it avoids the earlier regression pattern
- and it does so with a very small trigger surface

But this is also the right place to stop stretching the workaround family too
far.

The remaining two failures are different enough that they should be treated as
separate follow-up tracks:

1. `prompt_3`
   - likely needs a broader correction-row / non-extra-row live-drift diagnosis
2. `prompt_10`
   - still belongs to the fresh batched verify mismatch bucket, not the live
     reuse bucket
