# Hybrid Action-Selector Follow-up

Date: 2026-03-24

## Goal

Test the next controller iteration after the negative `action_selector_cost_sensitive`
result:

- keep grouped action-selection cross-entropy as the main objective
- add a smaller expected-regret regularizer
- keep the same runtime artifact shape:
  - `prediction_mode = candidate_action_logit`

## Code Changes

Added a new learned total-length training style:

- `action_selector_hybrid`

Implementation details:

- controller loss:
  - `cross_entropy + selector_regret_weight * expected_regret`
- new default:
  - `selector_regret_weight = 0.05`
- threaded through:
  - `src/specdec/learned_controller.py`
  - `src/specdec/benchmarking.py`
  - `src/specdec/cli.py`
- validation:
  - targeted tests
  - full `pytest`
  - `ruff check`

## Validation

- Focused tests:
  - `C:\Users\1\.conda\envs\specdec\python.exe -m pytest tests/test_learned_controller.py tests/test_benchmarking.py -q`
  - `40 passed`
- Full suite:
  - `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `179 passed`
- Lint:
  - `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

## Real-Model Fit

Command shape:

- base config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_round_start_gate_20260323.yaml`
- prompt file:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323_large.txt`
- target mode:
  - `runtime_aligned`
- training style:
  - `action_selector_hybrid`
- regret weight:
  - `0.05`

Artifacts:

- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_fit_20260324_004455_842194.json`
- learned artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_artifact_20260324_004455_842194.json`
- dataset:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_dataset_20260324_004455_842194.json`
- maintained runtime config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_hybrid_regret_0_05_large_train_round_start_gate_20260324.yaml`

Fit read-back:

- `validation_selection_accuracy = 1.0`
- `validation_policy_gain_ms = 0.0`
- `validation_regret_ms = 0.0`
- `selector_regret_weight = 0.05`

## Important Diagnosis

The training set is extremely imbalanced for this runtime-aligned two-action setup.

From the dataset payload:

- `candidate_count_histogram`:
  - `{2: 1331}`
- `best_total_length_histogram`:
  - `{1: 1328, 2: 3}`

Interpretation:

- almost every decision is labeled `target_only` / stop
- a hybrid loss cannot recover a useful speculative policy if the supervision
  itself almost never rewards the speculative action
- adding a regret term on top of grouped cross-entropy reinforces the same
  conservative direction instead of fixing it

This explains why the fit metrics looked "perfect" while still carrying no
decision-level gain.

## Prompt-Set Compare

Command shape:

- heuristic config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- controller variants:
  - `runtime_aligned_action_selector`
  - `best_total_quality`
  - `runtime_aligned_action_selector_hybrid_0_05`
- prompt file:
  - `.codex/prompts/compiled_static_eval_prompts_20260323_large.txt`
- warmup:
  - `1`
- repeats:
  - `2`

Compare artifact:

- `outputs/analysis/proposal_policy_prompt_set_compare_20260324_runtime_aligned_hybrid_0_05/benchmark_proposal_policy_prompt_set_compare_20260324_010451_520871.json`

Aggregate wall time:

- `target_only = 2.320 s`
- `runtime_aligned_action_selector = 3.069 s`
- `runtime_aligned_action_selector_hybrid_0_05 = 3.070 s`
- `heuristic = 3.078 s`
- `best_total_quality = 3.102 s`

Aggregate call pattern:

- `runtime_aligned_action_selector`
  - `41` target calls
  - `44` draft calls
  - `74.89%` acceptance
- `runtime_aligned_action_selector_hybrid_0_05`
  - `46` target calls
  - `37` draft calls
  - `75.02%` acceptance

Correctness against `exact_full_forward`:

- `runtime_aligned_action_selector`
  - `15 / 24`
- `runtime_aligned_action_selector_hybrid_0_05`
  - `13 / 24`

## Conclusion

This hybrid variant did not move the controller onto a better Pareto point.

What improved:

- it slightly reduced draft continuation
- it landed near the heuristic wall time

What did not improve:

- it did not beat the maintained `runtime_aligned_action_selector`
- it increased target verify frequency
- it reduced correctness on the maintained prompt set
- it remained far slower than `target_only`

## Recommended Next Step

Do not spend more time sweeping small `selector_regret_weight` values until the
labeling problem is addressed.

Higher-value follow-up directions:

- change the supervision so the model can explicitly choose among:
  - `target_only`
  - `single_step`
  - `speculative_len_k`
  with labels tied to measured wall-clock rather than a nearly degenerate
  runtime-aligned proxy
- rebalance or reweight the action dataset
  - class weighting
  - focal loss
  - over-sampling rare speculative-positive decisions
- train on richer candidate sets than the current mostly binary stop-vs-len2
  decisions

## Current Workspace Rerun

The same `runtime_aligned + action_selector_hybrid(weight=0.05)` experiment was
rerun from the clean current workspace after the code landed, and the conclusion
did not change.

Updated artifacts:

- rerun fit report:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_fit_20260324_004646_323555.json`
- rerun learned artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_artifact_20260324_004646_323555.json`
- rerun compare report:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_runtime_aligned_hybrid/benchmark_proposal_policy_prompt_set_compare_20260324_011559_602649.json`

Rerun aggregate wall time:

- `target_only = 1.923 s`
- `runtime_aligned_action_selector = 2.395 s`
- `runtime_aligned_action_selector_hybrid_0_05 = 2.401 s`
- `best_total_quality = 2.431 s`
- `heuristic = 2.458 s`

Rerun call pattern:

- `runtime_aligned_action_selector`
  - `41` target calls
  - `44` draft calls
  - `74.89%` acceptance
- `runtime_aligned_action_selector_hybrid_0_05`
  - `46` target calls
  - `37` draft calls
  - `75.02%` acceptance

Rerun correctness against `exact_full_forward`:

- `runtime_aligned_action_selector`
  - `15 / 24`
- `runtime_aligned_action_selector_hybrid_0_05`
  - `13 / 24`

Additional lightweight sweep:

- `weight = 0.01`
  - fit report:
    - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_weight001_20260324/learned_round_controller_fit_20260324_005501_606362.json`
  - artifact:
    - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_weight001_20260324/learned_round_controller_artifact_20260324_005501_606362.json`
  - read-back:
    - `validation_selection_accuracy = 0.990964`
    - `validation_policy_gain_ms = 0.0`
    - `validation_regret_ms = 0.011591`

Interpretation of the rerun:

- absolute wall-clock improved relative to the earlier run, but the ranking stayed
  effectively the same
- the hybrid controller still trades fewer draft calls for more target calls
- lighter regret weight did not rescue the supervision collapse
