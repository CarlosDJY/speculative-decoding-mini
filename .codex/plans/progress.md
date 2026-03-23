# Progress Log

## 2026-03-23

### Proposal-policy prompt-set compare follow-up

- Read back the new prompt-set compare artifact instead of rerunning the full
  benchmark.
- Confirmed the aggregate result:
  - `gain_vs_stop` is currently the fastest speculative variant on the
    maintained SmolLM2 prompt set.
- Confirmed the prompt-level winner distribution:
  - `gain_vs_stop`: `8 / 10`
  - `runtime_aligned`: `2 / 10`
- Confirmed the broader correctness caveat:
  - all speculative variants match target-only on only `6 / 10` prompts
  - the same four prompts mismatch across all variants
- Wrote:
  - `.codex/research/proposal_policy_prompt_set_compare_20260323.md`
  - `.codex/plans/proposal_policy_prompt_set_compare_20260323.md`
- Validation:
  - `pytest -q`
    - passed
    - `161 passed`
  - `ruff check src/specdec tests`
    - passed
- Git sync:
  - `1ad3d44`
    - `Diagnose prompt-set mismatches and harden CLI JSON output`
- Git sync:
  - `1a75aa9`
    - `Add prompt-set proposal policy compare runner`
  - `bbf61e1`
    - `Update findings with prompt-set compare results`
  - `95e5a96`
    - `Record validation for prompt-set compare iteration`

### Prompt-set mismatch root-cause investigation

- Reproduced the same four mismatch prompts directly outside the compare runner.
- Confirmed the mismatch is not in:
  - compare payload aggregation
  - prompt-file handling
  - the target-only exact/full-forward baseline
- Confirmed two distinct maintained-path failures:
  - live target-session drift on `prompt_3`, `prompt_6`, `prompt_9`
  - fresh multi-token cached verify mismatch on `prompt_10`
- Wrote:
  - `.codex/research/prompt_set_mismatch_root_cause_20260323.md`
- Ran a fresh real-model three-way prompt-set compare:
  - artifact:
    - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_followup/benchmark_proposal_policy_prompt_set_compare_20260323_090658_881900.json`
  - ranking:
    - `gain_vs_stop`
    - `runtime_aligned`
    - `heuristic`
  - correctness stayed at:
    - `6 / 10`
- Fixed a Windows CLI output bug:
  - hardened `src/specdec/cli.py::_print_json_payload(...)`
  - added `tests/test_cli.py`

### Prompt-set mismatch diagnosis and rerun

- Diagnosed the four mismatch prompts with token-level diff and culprit
  round-trace inspection.
- Confirmed the compare runner is not the primary bug source.
- Split the mismatch causes into two buckets:
  - exact full-forward reference mismatch
  - maintained decoder target-session drift
- Wrote:
  - `.codex/research/prompt_set_mismatch_diagnosis_20260323.md`
  - `.codex/plans/prompt_set_mismatch_diagnosis_20260323.md`
- Reran the real-model three-way prompt-set compare:
  - artifact:
    - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_rerun/benchmark_proposal_policy_prompt_set_compare_20260323_090212_368735.json`
  - ranking:
    - `gain_vs_stop`
    - `runtime_aligned`
    - `heuristic`
  - correctness stayed at:
    - `6 / 10` prompts matched
- Fixed the CLI's Windows JSON-print encoding failure in:
  - `src/specdec/cli.py`
- Validation:
  - `pytest -q`
    - passed
    - `161 passed`
  - `ruff check src/specdec tests`
    - passed
## 2026-03-23 Action-selector work

- Started the design pass for replacing the learned total-length regressor with
  a decision-level discrete action selector.
- Read:
  - `.codex/plans/task_plan.md`
  - `.codex/research/findings.md`
  - `.codex/plans/progress.md`
- Current focus:
  - artifact shape
  - training-label construction from grouped decisions
  - runtime selection API changes
  - test impact

### Action-selector implementation complete

- Finished the learned total-length controller refactor so it can now train and
  run as a true decision-level selector over candidate actions.
- Kept the existing per-candidate feature representation, but changed the new
  selector path to optimize grouped cross-entropy over each decision's
  candidate set.
- Added a new artifact prediction mode:
  - `candidate_action_logit`
- Preserved backward compatibility:
  - runtime still accepts old `candidate_utility_ms` artifacts
  - both artifact styles now flow through the same
    `score_total_length_candidate(...)` / `select_total_length_candidate(...)`
    runtime API
- Updated:
  - `src/specdec/learned_controller.py`
  - `src/specdec/decoder.py`
  - `src/specdec/benchmarking.py`
  - `src/specdec/cli.py`
- Added regression coverage for:
  - action-selector artifact fit/save/load
  - round-level learned total-length runtime with
    `candidate_action_logit`
  - round-start `target_only` gating with
    `candidate_action_logit`
  - margin-guardrail bypass for selector logits
  - fit-config plumbing of `total_length_training_style`
- Validation:
  - `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m py_compile src/specdec/learned_controller.py src/specdec/decoder.py src/specdec/benchmarking.py src/specdec/cli.py tests/test_learned_controller.py tests/test_decoder_greedy.py tests/test_benchmarking.py`
  - `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_learned_controller.py tests/test_decoder_greedy.py tests/test_benchmarking.py tests/test_config_loader.py -q`
    - `124 passed`

### Real-model action-selector smoke fit and compare

- Trained a new real-model learned total-length artifact with:
  - `target_mode = runtime_aligned`
  - `training_style = action_selector`
  - `model_type = mlp`
  - large 48-prompt training file:
    - `.codex/prompts/learned_round_controller_train_prompts_20260323_large.txt`
- New artifact:
  - `outputs/analysis/learned_round_controller_action_selector_20260323/learned_round_controller_artifact_20260323_185256_070225.json`
- New maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_round_start_gate_20260323.yaml`
- Key fit read-back:
  - `validation_selection_accuracy = 0.710526`
  - `validation_policy_gain_ms = 0.631156`
  - `prediction_mode = candidate_action_logit`
- Ran a held-out 24-prompt compare against:
  - gap-heuristic baseline
  - current `best_total_quality` controller
  - old runtime-aligned learned regressor
- Compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_action_selector_with_best_total/benchmark_proposal_policy_prompt_set_compare_20260323_191219_535983.json`
- Aggregate wall time ranking:
  1. `runtime_aligned_action_selector`
  2. `best_total_quality`
  3. `heuristic`
  4. `runtime_aligned_regressor`
- Aggregate wall times:
  - `target_only = 1.7182 s`
  - `runtime_aligned_action_selector = 1.9450 s`
  - `best_total_quality = 1.9534 s`
  - `heuristic = 1.9703 s`
  - `runtime_aligned_regressor = 1.9894 s`
- Aggregate call pattern:
  - action selector:
    - `41` target calls
    - `44` draft calls
    - `74.89%` acceptance
  - old regressor:
    - `44` target calls
    - `44` draft calls
    - `73.24%` acceptance
- Main conclusion:
  - the new selector is a real improvement over the old learned regressor
  - it also slightly edges out the maintained `best_total_quality` controller on
    this smoke run
  - but it still does not beat `target_only`
