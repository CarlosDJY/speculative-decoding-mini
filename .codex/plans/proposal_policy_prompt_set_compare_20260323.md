# Proposal-Policy Prompt-Set Compare 2026-03-23

## Goal

Upgrade the proposal-policy compare from a single-prompt check to a shared
prompt-set runner so we can judge controller quality on aggregate wall-clock,
not just one hand-picked prompt.

## Plan

1. Implement a prompt-set compare runner in benchmarking.
2. Add a CLI command that loads:
   - one heuristic config
   - multiple controller configs
   - one prompt file
3. Aggregate:
   - target-only results
   - per-variant speculative results
   - prompt-level correctness
   - prompt-level and aggregate rankings
4. Add regression coverage for payload construction.
5. Run a real-model prompt-set compare on the maintained SmolLM2 path.
6. Write down the read-back and sync the iteration to git.

## Status

- implementation: complete
- tests: complete
- documentation: complete
- git sync: complete

## Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - passed
  - `161 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

## Git Sync

- `1a75aa9`
  - `Add prompt-set proposal policy compare runner`
- `bbf61e1`
  - `Update findings with prompt-set compare results`
- `95e5a96`
  - `Record validation for prompt-set compare iteration`

## Key Outcome

- New runner implemented:
  - `benchmark_transformers_proposal_policy_prompt_set_compare_configs(...)`
- New CLI command implemented:
  - `benchmark-proposal-policy-prompt-set-compare-config`
- Real-model artifact produced:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323/benchmark_proposal_policy_prompt_set_compare_20260323_081004_437876.json`

Aggregate ranking:

1. `gain_vs_stop`
2. `runtime_aligned`
3. `heuristic`

Current caution:

- prompt-set correctness only matches target-only on `6 / 10` prompts for all
  three speculative variants
- treat the runtime win as promising but not final until this is understood
