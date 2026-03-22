# Wall-Clock Aligned Learned Controller Plan 2026-03-23

## Goal

Advance the learned total-length round controller in two concrete ways:

- align the training target more closely with real wall-clock behavior instead of
  relying only on the current utility proxy
- strengthen acceptance / quality modeling so the selector can better decide
  round length without giving back gains through extra target verify work

## Constraints

- keep the HF-native maintained path
- avoid a large runtime interface rewrite
- preserve backward compatibility for existing learned controller artifacts when
  practical
- keep the change testable with unit tests first

## Implementation Direction

1. Revisit the total-length training target:
   - keep the existing utility target available
   - add a more wall-clock-aligned target that uses:
     - realized emitted tokens
     - verify cost schedule / realized verify runtime when available
     - future draft append cost aligned to the observed decision point
2. Expand feature construction with a small set of stronger acceptance / quality
   signals:
   - observed acceptance residual summaries vs prior
   - future acceptance drop / marginal quality features for candidate tails
   - a target-verify-efficiency feature to discourage candidates that buy too
     little acceptance for their verify cost
3. Wire the new objective through:
   - learned controller training
   - dataset payloads
   - benchmarking / CLI fit entrypoints
4. Add focused tests for:
   - feature encoding
   - total-length example targets
   - config / fit behavior

## Notes

- There is a likely correctness gap in the old realized utility helper for
  `observed_count > 1`: future draft append cost should be counted from the
  current observed prefix, not from the start of the round. If confirmed during
  implementation, fix it as part of this pass.

## Status

- context review: complete
- implementation: complete
- validation: complete
- git sync: in progress

## Outcome

- Added the wall-clock-aware target mode on top of the learned total-length
  controller line without breaking the existing `utility_proxy` and
  `gain_vs_stop` paths.
- Confirmed the earlier helper bug suspicion:
  future draft append cost is now counted from the current observed prefix
  rather than from the start of the round.
- The follow-up real-model fitting and compare work is captured in:
  - `.codex/research/wallclock_aligned_round_controller_followup_20260323.md`
