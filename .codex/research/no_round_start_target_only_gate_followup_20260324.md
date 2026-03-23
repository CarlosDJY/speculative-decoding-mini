# No Round-Start Target-Only Gate Follow-up

Date: 2026-03-24

## Goal

Test the user's hypothesis that the maintained learned total-length controller is
being hurt by the dedicated round-start `target_only` candidate path.

Important implementation clarification:

- the main `learned_total_length` runtime selector does **not** include
  `target_only = 0`
- the explicit `target_only` candidate exists only in the
  `proposal_cost_model_round_start_target_only_gate` branch

So the cleanest experiment is:

- keep the learned total-length controller itself unchanged
- disable `proposal_cost_model_round_start_target_only_gate`
- retrain the maintained `runtime_aligned + action_selector` controller
- compare against the current maintained baselines

## Config

New maintained config:

- `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_no_round_start_gate_20260324.yaml`

Key change:

- `proposal_cost_model_round_start_target_only_gate: false`

## Real-Model Fit

Command shape:

- base config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_no_round_start_gate_20260324.yaml`
- prompt file:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323_large.txt`
- target mode:
  - `runtime_aligned`
- training style:
  - `action_selector`

Artifacts:

- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_no_round_start_gate_20260324/learned_round_controller_fit_20260324_013159_246927.json`
- learned artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_no_round_start_gate_20260324/learned_round_controller_artifact_20260324_013159_246927.json`
- dataset:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_no_round_start_gate_20260324/learned_round_controller_dataset_20260324_013159_246927.json`

Fit read-back:

- `validation_selection_accuracy = 0.692771`
- `validation_policy_gain_ms = 0.419780`
- `validation_regret_ms = 7.424613`

## Dataset Diagnosis

This is the most important read-back from the no-gate dataset:

- `best_total_length_histogram = {1: 669, 2: 662}`

This is dramatically healthier than the stop-dominated distributions we were
worried about on the round-start-target-only-gated line.

Interpretation:

- removing the explicit round-start `target_only` branch makes the selector's
  actual learned choice much closer to a balanced `stop-at-1` vs `continue-to-2`
  decision
- the controller is no longer being trained around a separate abstain action at
  round start

## Prompt-Set Compare

Compare artifact:

- `outputs/analysis/proposal_policy_prompt_set_compare_20260324_no_round_start_target_only_gate/benchmark_proposal_policy_prompt_set_compare_20260324_014922_148542.json`

Variants:

- `heuristic`
- `runtime_aligned_action_selector_gate_on`
- `runtime_aligned_action_selector_no_target_only_gate`
- `best_total_quality`

Aggregate wall time:

- `target_only = 1.649 s`
- `runtime_aligned_action_selector_no_target_only_gate = 1.964 s`
- `runtime_aligned_action_selector_gate_on = 2.017 s`
- `best_total_quality = 2.018 s`
- `heuristic = 2.025 s`

Aggregate call pattern:

- gate-on maintained selector:
  - `39` target calls
  - `47` draft calls
  - `63.83%` acceptance
- no-target-only-gate selector:
  - `37` target calls
  - `48` draft calls
  - `66.67%` acceptance

Correctness against `exact_full_forward`:

- gate-on maintained selector:
  - `15 / 24`
- no-target-only-gate selector:
  - `16 / 24`

## Conclusion

This was a real improvement.

What improved:

- best aggregate wall time among the maintained speculative variants
- fewer target calls than the gate-on maintained selector
- slightly higher acceptance
- slightly better correctness

What did not improve:

- speculative decoding is still clearly slower than `target_only`
- the gain is meaningful but not enough to close the remaining runtime gap

## Stable Lesson

The user's hypothesis was directionally right, with one correction:

- the harmful part was not the main learned-total-length candidate list
- the harmful part was the **extra round-start abstain path**
  introduced by `proposal_cost_model_round_start_target_only_gate`

Disabling that gate produces the current best maintained learned-selector line.

## Recommended Next Step

Use this no-target-only-gate selector as the new maintained learned baseline.

Then optimize the remaining gap from there, with highest priority on:

1. richer action space
   - current `gamma = 2` still limits the controller to a very small choice set
2. no-gate-line cost-model retuning
   - `future_token_value_ms`
   - verify-cost schedule
   - quality weight
3. only after that, revisit more complex learned objectives
   - hybrid / regret-style losses are lower value than this cleaner control
     surface
