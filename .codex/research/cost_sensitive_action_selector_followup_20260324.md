# Cost-Sensitive Action Selector Follow-up

Date: 2026-03-24

## Goal

Test whether replacing plain grouped cross-entropy with a more direct
cost-sensitive decision loss improves the learned total-length controller.

## Implementation

- Added a new learned total-length training style:
  - `action_selector_cost_sensitive`
- Artifact/runtime shape stays the same:
  - `prediction_mode = candidate_action_logit`
- Only the offline training loss changed.

### New loss

- For each decision group:
  - compute candidate target values under the selected `target_mode`
  - compute regrets:
    - `oracle_value - candidate_value`
  - compute selector probabilities from model logits
  - minimize expected regret:
    - `sum(probability_i * regret_i)`

## Why This Was Worth Testing

- The existing `action_selector` path trains with grouped cross-entropy.
- That means runtime is evaluated on wall-clock-style gain/regret metrics, but the
  training objective itself still only asks the model to match a discrete argmax
  label.
- A cost-sensitive loss looked like the smallest plausible step toward
  decision-level expected-cost training without changing runtime or artifact format.

## Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `177 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

## Experiment 1: `wall_clock_aligned + action_selector_cost_sensitive`

### Fit artifact

- artifact:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_cost_sensitive_20260323/learned_round_controller_artifact_20260323_233132_983906.json`
- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_cost_sensitive_20260323/learned_round_controller_fit_20260323_233132_983906.json`
- maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_wall_clock_aligned_cost_sensitive_large_train_round_start_gate_20260323.yaml`

### Fit read-back

- `validation_selection_accuracy = 0.996988`
- `validation_policy_gain_ms = 0.0`
- `validation_regret_ms = 0.012501`

### Compare artifact

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_cost_sensitive_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_234757_499723.json`

### Compare read-back

- `heuristic = 2.731 s`
- `runtime_aligned_action_selector = 2.783 s`
- `wall_clock_aligned_action_selector = 2.823 s`
- `wall_clock_cost_sensitive_action_selector = 3.719 s`
- `best_total_quality = 2.723 s`

### Structural failure mode

- `wall_clock_cost_sensitive_action_selector`
  - `64` target calls
  - `64` draft calls
  - `75.00%` acceptance
  - `0.996` tokens per target call

Practical interpretation:

- this path collapsed toward an almost single-step policy
- it kept paying draft cost
- but also gave back nearly all target-call savings
- so it became the worst of both worlds

## Experiment 2: `runtime_aligned + action_selector_cost_sensitive`

### Fit artifact

- artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_cost_sensitive_20260323/learned_round_controller_artifact_20260323_235451_617007.json`
- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_cost_sensitive_20260323/learned_round_controller_fit_20260323_235451_617007.json`
- maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_cost_sensitive_large_train_round_start_gate_20260323.yaml`

### Fit read-back

- `validation_selection_accuracy = 0.683735`
- `validation_policy_gain_ms = 0.0`
- `validation_regret_ms = 3.069432`
- `validation_selected_target_ms = 0.0`

This is a strong hint that the model again learned to prefer a near-zero-gain action.

### Compare artifact

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_runtime_aligned_cost_sensitive_action_selector/benchmark_proposal_policy_prompt_set_compare_20260324_000753_011667.json`

### Compare read-back

- `heuristic = 2.572 s`
- `runtime_aligned_action_selector = 2.651 s`
- `runtime_aligned_cost_sensitive_action_selector = 3.077 s`
- `best_total_quality = 2.544 s`

### Structural failure mode

- `runtime_aligned_cost_sensitive_action_selector`
  - `57` target calls
  - `53` draft calls
  - `76.50%` acceptance

Again, the policy becomes much too conservative and pays back too much target work.

## Stable Conclusion

- The new training style is a useful negative result.
- Pure expected-regret optimization is not enough on this dataset and action space.
- In both:
  - `wall_clock_aligned`
  - `runtime_aligned`
  settings,
  it pushes the controller toward over-conservative decisions.

## Most Likely Next Step

- Do not keep iterating on pure expected-regret loss by itself.
- A better next move is a hybrid objective, for example:
  - grouped cross-entropy anchor
  - plus a smaller regret-aware regularizer
- That would preserve discrete action separability while still telling the model
  that some mistakes are much more expensive than others.
