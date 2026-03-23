# Wall-Clock-Aligned Action Selector Follow-up

Date: 2026-03-23

## Goal

Check whether the new `wall_clock_aligned` learned total-length objective produces a
better real-model controller than the maintained `runtime_aligned` action selector on
the HF-native SmolLM2 path.

## Setup

- Base model pair:
  - draft:
    - `HuggingFaceTB/SmolLM2-135M`
  - target:
    - `HuggingFaceTB/SmolLM2-1.7B`
- Runtime line:
  - draft:
    - static cache + `cudagraphs`
  - target:
    - dynamic cache + `cached_batched`
- Training prompt file:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323_large.txt`
- Held-out compare prompt file:
  - `.codex/prompts/compiled_static_eval_prompts_20260323_large.txt`

## What Was Run

### 1. Fit a new wall-clock-aligned selector

- Command family:
  - `fit-learned-round-controller-config`
- Base config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_round_start_gate_20260323.yaml`
- New target mode:
  - `wall_clock_aligned`
- Training style:
  - `action_selector`
- Output dir:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323`

### 2. Materialize a maintained config for runtime use

- New config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_wall_clock_aligned_large_train_round_start_gate_20260323.yaml`
- Important detail:
  - it carries forward the measured
    `proposal_cost_model_target_only_step_ms = 34.642247`
  - that keeps runtime round-start `target_only` gating consistent with the fit

### 3. Run a real-model prompt-set compare

- Command family:
  - `benchmark-proposal-policy-prompt-set-compare-config`
- Compared variants:
  - `heuristic`
  - `runtime_aligned_action_selector`
  - `wall_clock_aligned_action_selector`
  - `best_total_quality`
- Output dir:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_action_selector`

## Key Artifacts

- Fit report:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323/learned_round_controller_fit_20260323_211410_230811.json`
- Learned artifact:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323/learned_round_controller_artifact_20260323_211410_230811.json`
- Compare report:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_212949_356853.json`

## Read-back

### Fit result

- `validation_selection_accuracy = 0.873494`
- `validation_policy_gain_ms = 0.0`
- `validation_regret_ms = 1.451379`
- measured target-only step for fit:
  - `34.642247 ms/token`

### Prompt-set compare result

- `target_only = 2.5720 s`
- `heuristic = 3.4484 s`
- `runtime_aligned_action_selector = 3.4325 s`
- `wall_clock_aligned_action_selector = 3.4515 s`
- `best_total_quality = 3.4916 s`

### Aggregate call pattern

- heuristic:
  - `41` target calls
  - `48` draft calls
  - `71.62%` acceptance
- runtime-aligned action selector:
  - `41` target calls
  - `44` draft calls
  - `74.89%` acceptance
- wall-clock-aligned action selector:
  - `46` target calls
  - `37` draft calls
  - `75.02%` acceptance

### Correctness against exact/full-forward

- heuristic:
  - `17 / 24`
- runtime-aligned action selector:
  - `15 / 24`
- wall-clock-aligned action selector:
  - `13 / 24`
- best-total-quality:
  - `14 / 24`

## Interpretation

- The new objective did change behavior in the expected direction:
  - fewer draft continuations
  - more conservative proposal depth
- But that change did not translate into a better end-to-end policy.
- The strongest clue is the fit summary:
  - `validation_policy_gain_ms = 0.0`
- Practical reading:
  - the selector is learning a low-regret but low-upside policy
  - it is effectively over-valuing safety / abstention
  - it gives back too much target-side work
- On this maintained runtime, that means:
  - draft work goes down
  - but target verify frequency rises enough to erase the benefit

## Stable Conclusion

- `wall_clock_aligned` is a useful supervision primitive, because it grounds the
  dataset against a real target-only wall-clock baseline.
- But in its current action-selector form, it is not better than the maintained
  `runtime_aligned` selector on real-model prompt-set compare.
- The next controller iteration should not simply swap target mode again.
- A better next step is to keep richer wall-clock alignment while avoiding the current
  collapse toward over-conservative decisions, for example:
  - direct expected total-cost selection over a larger action set
  - cost-sensitive decision loss instead of plain grouped cross-entropy
  - explicit abstain / `target_only` modeling only where it is semantically valid
