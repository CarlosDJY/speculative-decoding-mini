# Learned Total-Length Round Controller 2026-03-23

## Goal

Upgrade the learned round-level controller from a binary `k` vs `k + 1`
continue/stop classifier into a true round-level selector that chooses the best
`total_length` for the current proposal round.

## What Changed

- Added a new learned round-selection mode: `learned_total_length`.
- Kept `learned_binary` intact for backward compatibility.
- Expanded learned features to include direct round-level acceptance and quality
  signals:
  - observed cumulative acceptance summaries
  - observed marginal acceptance summaries
  - `quality_adjustment`
  - candidate verify cost
  - candidate expected emitted tokens
  - candidate baseline score and gain-vs-stop
- Reworked the learned-controller artifact format so it can represent two
  prediction modes:
  - `binary_continue_probability`
  - `candidate_utility_ms`
- Added an offline total-length dataset / trainer path:
  - one training row per `(decision_id, candidate_total_length)`
  - one group label per `decision_id`
  - regression target is realized candidate utility in milliseconds
- Wired decoder runtime to score all candidate `total_length` values and select
  the best one with the learned artifact.
- Added artifact-mode validation so binary artifacts cannot be accidentally used
  for `learned_total_length`, and vice versa.

## Engineering Notes

- The shared candidate enumeration logic now lives in
  `build_learned_round_controller_total_length_candidate_infos(...)`, so offline
  training and runtime inference use the same candidate construction semantics.
- Runtime still uses the existing proposal-step trace fields, so analysis tools
  do not need a schema rewrite.
- The learned total-length path keeps the existing margin logic in `_propose()`:
  it only continues when the selected length is longer than the observed prefix
  and the predicted gain beats `proposal_cost_model_margin_ms`.

## Validation

- `pytest`: `159 passed`
- `ruff check src/specdec tests`: passed

## Real-Model Training

- Training prompts:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`
- Output directory:
  - `outputs/analysis/learned_round_controller_total_length_20260323`
- Artifact:
  - `outputs/analysis/learned_round_controller_total_length_20260323/learned_round_controller_artifact_20260323_065610_267614.json`
- Fit report:
  - `outputs/analysis/learned_round_controller_total_length_20260323/learned_round_controller_fit_20260323_065610_267614.json`

### Training Summary

- Objective: `total_length_utility`
- Example count: `576`
- Decision count: `288`
- Train / validation decisions: `216 / 72`
- Validation selection accuracy: `0.527778`
- Validation policy gain over stop: `0.09875 ms`
- Validation oracle policy gain over stop: `3.45625 ms`
- Validation regret: `3.3575 ms`

## Real-Model Compare Result

- Compare report:
  - `outputs/analysis/learned_round_controller_total_length_20260323/benchmark_proposal_policy_compare_20260323_065635_941756.json`
- Summary:
  - heuristic:
    - wall time `1.4961 s`
    - `42.79 tok/s`
    - target calls `29`
    - draft calls `41`
  - learned total-length:
    - wall time `1.4515 s`
    - `44.10 tok/s`
    - target calls `36`
    - draft calls `35`

## Interpretation

- The new controller is now behaving as a true round-level selector, not as a
  disguised binary continue/stop model.
- On this SmolLM2 setup it improved wall-clock versus the heuristic by about
  `44.6 ms` across the paired interleaved benchmark cycles.
- The speedup came from reducing draft work more aggressively.
- The tradeoff is that target verify frequency went up:
  - heuristic target calls: `29`
  - learned total-length target calls: `36`
- This means the new controller found a slightly faster operating point on this
  runtime, but it still does not solve the deeper objective of reducing target
  work itself.

## Open Questions

- The learned total-length model currently has only modest validation selection
  accuracy. That suggests there is still room to improve:
  - richer candidate features
  - better calibration of acceptance / quality signals
  - a more expressive model than the current small MLP
- The current label space only covers candidate lengths observed within the
  traced proposal rounds. It does not learn beyond the collected proposal cap.
- The speedup here likely comes from runtime tradeoffs specific to the maintained
  HF path, not from a fundamental improvement in theoretical speculative
  efficiency.

## Recommended Next Step

Use the new `learned_total_length` mode as the base for the next controller
iteration, and then focus on making the learned score more aligned with actual
wall-clock cost, not just the current utility proxy.
