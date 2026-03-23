# Action Selector Controller Plan

Date: 2026-03-23

## Goal

Replace the current learned total-length controller from a per-candidate utility regressor
with a true decision-level action selector over discrete round actions such as:

- `target_only`
- `single_step`
- `speculative_len_2`
- `speculative_len_k`

## Why

- The current learned controller predicts per-candidate utility and then selects the max.
- That works, but it still frames training as independent candidate scoring rather than
  a direct "pick one action for this round" problem.
- We want the training objective and runtime API to match the actual control problem
  more directly.

## Work Phases

### Phase 1: Inspect and design
- [x] confirm the minimal artifact shape for decision-level action selection
- [x] confirm how to map existing grouped-by-decision examples into one label per decision
- [x] decide whether to preserve backward compatibility with candidate-utility artifacts

### Phase 2: Training path
- [x] add an action-selector training function for learned total-length decisions
- [x] define label encoding from best candidate total length per decision
- [x] persist enough metadata in the artifact to decode action classes at runtime

### Phase 3: Runtime path
- [x] add action-selector inference API on the artifact
- [x] route `learned_total_length` runtime selection through the selector when present
- [x] keep `target_only` / `single_step` / speculative length dispatch explicit

### Phase 4: Validation
- [x] update unit tests for artifact loading, training, and runtime selection
- [x] run targeted tests
- [x] run at least one real-model smoke compare if the path is stable

## Risks

- Existing artifacts use `prediction_mode="candidate_utility_ms"`, so runtime and loader
  changes must be backward compatible.
- Decision-level labels collapse candidate-level supervision, so some useful signal may be
  lost unless we preserve action metadata carefully.
- The current real-model correctness limitations on the maintained HF path remain separate
  from this controller refactor.

## Implementation Notes

- Chosen implementation:
  - keep the current "one candidate action = one feature row" representation
  - switch the total-length learner from per-row regression to grouped
    cross-entropy over each decision's candidate set
- New artifact mode:
  - `prediction_mode = "candidate_action_logit"`
- Backward compatibility:
  - runtime still accepts old `candidate_utility_ms` artifacts
  - `LearnedRoundControllerArtifact.score_total_length_candidate(...)` and
    `select_total_length_candidate(...)` now provide a shared runtime path for both
    artifact types
- Margin handling:
- `proposal_cost_model_margin_ms` is kept only for utility-calibrated
  `candidate_utility_ms` artifacts
- it is bypassed for `candidate_action_logit` artifacts because logits are
  relative preferences, not millisecond-valued gains

## Real-Model Smoke Result

- Fit command:
  - `fit-learned-round-controller-config`
  - base config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_runtime_aligned_large_train_round_start_gate_20260323.yaml`
  - prompt file:
    - `.codex/prompts/learned_round_controller_train_prompts_20260323_large.txt`
  - target mode:
    - `runtime_aligned`
  - training style:
    - `action_selector`
- Output artifact:
  - `outputs/analysis/learned_round_controller_action_selector_20260323/learned_round_controller_artifact_20260323_185256_070225.json`
- Training summary:
  - `validation_selection_accuracy = 0.710526`
  - `validation_policy_gain_ms = 0.631156`
  - `validation_regret_ms = 7.045379`
  - `prediction_mode = candidate_action_logit`
- Held-out 24-prompt compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_action_selector_with_best_total/benchmark_proposal_policy_prompt_set_compare_20260323_191219_535983.json`
- Aggregate ranking on that smoke compare:
  1. `runtime_aligned_action_selector`
  2. `best_total_quality`
  3. `heuristic`
  4. `runtime_aligned_regressor`
- Aggregate wall time:
  - `target_only = 1.7182 s`
  - `runtime_aligned_action_selector = 1.9450 s`
  - `best_total_quality = 1.9534 s`
  - `heuristic = 1.9703 s`
  - `runtime_aligned_regressor = 1.9894 s`
- Interpretation:
  - the new selector improved over the old learned regressor
  - it also edged out the current `best_total_quality` controller on this held-out
    smoke run
  - but it is still clearly slower than `target_only`
  - correctness also did not improve enough to change the broader maintained-path
    diagnosis

## Wall-Clock-Aligned Follow-up

- Follow-up fit:
  - target mode:
    - `wall_clock_aligned`
  - training style:
    - `action_selector`
- New fit artifact:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323/learned_round_controller_artifact_20260323_211410_230811.json`
- New maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_wall_clock_aligned_large_train_round_start_gate_20260323.yaml`
- Measured target-only step carried into runtime config:
  - `34.642247 ms/token`
- Compare artifact:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_212949_356853.json`
- Aggregate result:
  - `runtime_aligned_action_selector = 3.4325 s`
  - `heuristic = 3.4484 s`
  - `wall_clock_aligned_action_selector = 3.4515 s`
  - `best_total_quality = 3.4916 s`
- Read-back:
  - the wall-clock-aligned selector did become more conservative
  - it cut draft calls:
    - `44 -> 37`
  - but increased target calls:
    - `41 -> 46`
  - and ended slightly slower overall
- Conclusion:
  - the wall-clock baseline is useful supervision, but plain grouped
    action-selection on that target currently collapses toward a low-upside policy
  - the next controller step should be more cost-sensitive than a simple discrete
    cross-entropy fit

## Cost-Sensitive Follow-up

- Implemented:
  - `training_style = action_selector_cost_sensitive`
- Loss design:
  - expected regret over the action probabilities inside each decision group
- Real-model outcome:
  - negative for both tested target modes

### `wall_clock_aligned + action_selector_cost_sensitive`

- fit summary:
  - `validation_selection_accuracy = 0.996988`
  - `validation_policy_gain_ms = 0.0`
- compare summary:
  - `3.719 s`
  - `64` target calls
  - `64` draft calls

### `runtime_aligned + action_selector_cost_sensitive`

- fit summary:
  - `validation_selection_accuracy = 0.683735`
  - `validation_policy_gain_ms = 0.0`
- compare summary:
  - `3.077 s`
  - `57` target calls
  - `53` draft calls

### Interpretation

- The cost-sensitive loss made the selector too conservative in both settings.
- It amplified the tendency to avoid expensive mistakes by overusing low-upside
  actions, especially near single-step behavior.
- Next direction:
  - hybrid objective
  - not pure expected-regret by itself

## Hybrid Follow-up Status

- Implemented:
  - `training_style = action_selector_hybrid`
- Result on maintained `runtime_aligned` line:
  - no material wall-clock improvement over the existing
    `runtime_aligned_action_selector`
- Most important new diagnosis:
  - the runtime-aligned two-action dataset is almost entirely stop-dominated
  - `best_total_length_histogram = {1: 1328, 2: 3}`
- Updated next step:
  - fix supervision / class imbalance / richer action set
  - do not spend the next iteration only sweeping small hybrid weights
