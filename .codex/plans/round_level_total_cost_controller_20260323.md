# Round-Level Total-Cost Controller 2026-03-23

## Goal

Upgrade the learned round-level controller so that it:

- uses acceptance / quality signals more directly in the feature set
- no longer makes only a binary `k` vs `k + 1` decision
- instead selects an expected-best round `total_length` across the whole remaining
  proposal budget

## Context

- The current `learned_binary` controller is end-to-end wired and benchmarked.
- Real-model result:
  - slightly better wall-clock than the heuristic baseline
  - still slower than target-only
- Current weakness:
  - it mostly reduces draft continuation
  - it does not yet act like a true round-level expected-total-cost selector

## Plan

1. Inspect the current learned-controller pipeline and identify which acceptance /
   quality / schedule signals are already available at runtime and in traces.
2. Design a new training target:
   - for each observed prefix, choose the best `total_length` in
     `[observed_count, proposal_length_cap]`
   - using a richer realized utility / expected-cost target than the current
     one-step delta
3. Expand learned features with direct acceptance / quality signals.
4. Upgrade runtime inference from binary continue/stop to round-level
   `selected_total_length`.
5. Add and update tests for:
   - dataset generation
   - artifact prediction
   - decoder integration
6. Run validation:
   - `pytest`
   - `ruff`
7. Train at least one real artifact and run a compare benchmark.
8. Update docs / progress and commit to git.

## Status

- Step 1: complete
- Step 2: complete
- Step 3: complete
- Step 4: complete
- Step 5: complete
- Step 6: complete
- Step 7: complete
- Step 8: complete

## Completed Work

- Added a new learned round-selection mode:
  - `learned_total_length`
- Reworked `src/specdec/learned_controller.py` so it now supports:
  - legacy binary examples / trainer
  - candidate-level total-length examples / trainer
  - shared artifact loading for binary and candidate-utility modes
- Added shared candidate construction so offline fitting and runtime inference
  use the same total-length candidate semantics.
- Upgraded decoder runtime to:
  - load total-length artifacts
  - validate artifact prediction mode
  - score all candidate `total_length` values per round
  - select the best candidate via learned expected utility
- Updated benchmarking / CLI entrypoints to fit either:
  - `learned_binary`
  - `learned_total_length`
- Added tests for:
  - total-length feature encoding
  - total-length fitting
  - config loading for `learned_total_length`
  - decoder stop / continue behavior for learned total-length artifacts

## Validation

- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest -q`
  - passed
  - `159 passed`
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m ruff check src/specdec tests`
  - passed

## Real-Model Result

- Output directory:
  - `outputs/analysis/learned_round_controller_total_length_20260323`
- Learned total-length fit report:
  - `learned_round_controller_fit_20260323_065610_267614.json`
- Learned total-length artifact:
  - `learned_round_controller_artifact_20260323_065610_267614.json`
- Proposal-policy compare:
  - `benchmark_proposal_policy_compare_20260323_065635_941756.json`
- Compare headline:
  - heuristic wall time:
    - `1.4961 s`
  - learned total-length wall time:
    - `1.4515 s`
  - heuristic target calls:
    - `29`
  - learned total-length target calls:
    - `36`

## Errors Encountered

- `apply_patch` failed on Windows with:
  - `Io(Os { code: 206, kind: InvalidFilename, message: "文件名或扩展名太长。" })`
- Resolution:
  - rewrote `src/specdec/learned_controller.py` in smaller apply-patch chunks
    instead of one large full-file replacement.

## Initial Findings

- Runtime already has access to:
  - observed proposal logit gaps
  - observed cumulative acceptance estimates
  - quality adjustment
  - verify-cost schedule
  - previous-round state label
- The current learned path fails to use most of these directly as features.
- The current learned target is only:
  - utility difference between `observed_count` and `observed_count + 1`
- That target is likely too weak for the user’s stated goal.

## Success Criteria

- The learned controller can select full round `total_length`, not just stop/continue.
- The feature set includes direct acceptance / quality information.
- Runtime traces still expose controller internals for inspection.
- Tests pass and at least one real-model compare completes.

## Final Readout

- Requested upgrade completed:
  - direct acceptance / quality signals now enter the learned feature set
  - runtime no longer performs only a local `k` vs `k + 1` binary choice
  - runtime now scores all available candidate `total_length` values for the round
- Maintained validation at completion:
  - `pytest -q`: `159 passed`
  - `ruff check src/specdec tests`: passed
- Real-model outcome on the maintained SmolLM2 setup:
  - slightly faster wall-clock than heuristic
  - lower draft calls
  - higher target calls
- Practical conclusion:
  - this is a correctness-safe controller upgrade and a useful new base
  - but additional work is still needed if the next goal is specifically to push
    target verify frequency back down
