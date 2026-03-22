# Learned Round Controller Follow-up

## Goal

Build a more data-driven round-level expected-cost controller for the HF-native
SmolLM2 speculative path, with a practical first version that:

- reuses existing round traces and benchmark infrastructure
- supports offline fitting
- keeps runtime inference lightweight
- allows a tiny neural network experiment without making it the default

## Scope

This phase focuses on a first learned binary controller:

- input:
  - current round prefix features after observing `k` proposal gaps
- decision:
  - stop at `k` or continue to `k + 1`
- training target:
  - data-driven one-step utility comparison derived from real round traces

## Plan

1. Add a dataset builder that converts full speculative round traces into learned
   controller training examples.
2. Add an offline trainer that supports:
   - `linear`
   - `mlp`
3. Add a lightweight artifact format plus runtime inference loader.
4. Integrate a learned round-controller mode into `SpeculativeDecoder`.
5. Run targeted tests and at least one real-model compare.

## Constraints

- Prefer offline training over online adaptation.
- Keep runtime overhead negligible relative to draft/target work.
- Reuse existing calibration and compare runners wherever possible.
- Do not replace the maintained calibrated controller unless the learned variant
  earns that change in benchmark results.

## Success Criteria

- We can generate a learned-controller artifact from existing configs.
- The decoder can load and use that artifact safely.
- Correctness remains intact on the greedy path.
- We obtain at least one apples-to-apples benchmark against the current
  heuristic/controller baselines.

## Outcome

- Completed:
  - dataset extraction
  - offline fitting
  - runtime integration
  - CLI wiring
  - tests
  - real-model compare
- Selected real-model artifact:
  - `outputs/analysis/learned_round_controller_20260323/learned_round_controller_artifact_20260323_050959_342154.json`
- Current status:
  - the learned MLP controller slightly improved wall-clock versus the heuristic
    baseline on the maintained SmolLM2 config
  - it still does not beat target-only
