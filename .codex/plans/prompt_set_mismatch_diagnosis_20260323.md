# Prompt-Set Mismatch Diagnosis 2026-03-23

## Goal

Diagnose the four prompt-set correctness mismatches precisely enough to answer:

- compare runner bug?
- target-only reference issue?
- or maintained decoder bug?

Then rerun the real-model three-way prompt-set compare and record the latest
ranking.

## Status

- diagnosis: complete
- rerun compare: complete
- validation: complete
- git sync: complete

## Completed Work

1. Traced the prompt-set correctness path from:
   - `benchmark_transformers_proposal_policy_prompt_set_compare_configs(...)`
   - to:
     - `_build_correctness(...)`
2. Confirmed the compare runner itself only performs direct equality checks.
3. Reproduced token-level first mismatch points for:
   - `prompt_3`
   - `prompt_6`
   - `prompt_9`
   - `prompt_10`
4. Compared four kernels on culprit prefixes:
   - exact full-forward
   - fresh cached-batched verify
   - incremental cached target-only
   - maintained speculative path
5. Confirmed the root cause is mixed:
   - reference-kernel mismatch on some prompts
   - decoder target-session drift on others
6. Reran the real-model three-way prompt-set compare.
7. Fixed the Windows CLI JSON-print encoding failure in `src/specdec/cli.py`.

## Key Read-Back

- compare runner is not the root cause
- `prompt_3` and the first mismatch on `prompt_10` are primarily
  exact-vs-cached reference disagreements
- `prompt_6` and `prompt_9` show real maintained target-session drift
- latest rerun artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_rerun/benchmark_proposal_policy_prompt_set_compare_20260323_090212_368735.json`
- latest ranking:
  1. `gain_vs_stop`
  2. `runtime_aligned`
  3. `heuristic`
- latest correctness:
  - still `6 / 10` prompts matched for all speculative variants

## Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - passed
  - `161 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

## Git Sync

- `1ad3d44`
  - `Diagnose prompt-set mismatches and harden CLI JSON output`
