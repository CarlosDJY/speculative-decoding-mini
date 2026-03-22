# Wall-Clock Aligned Round Controller Follow-Up 2026-03-23

## Goal

Continue the learned round-controller line in two directions:

- align the learned total-length training target more closely with real
  wall-clock tradeoffs
- enrich acceptance / quality features so the selector can better avoid
  trading draft savings back into target verify overhead

## Constraints

- keep the HF-native runtime path as the maintained mainline
- avoid changing runtime artifact consumption more than necessary
- preserve the existing `learned_binary` path
- keep the current `learned_total_length` runtime selection semantics

## Planned implementation

1. Add a new total-length fitting objective alongside the current utility proxy:
   - use a more wall-clock-aligned target
   - prefer actual observed draft continuation runtime from traces where
     available
   - keep verify-cost inputs compatible with the existing schedule / config path
2. Extend total-length features with stronger acceptance / quality signals:
   - observed-vs-prior acceptance residual features
   - candidate future acceptance drop / tail-risk features
   - direct future-step acceptance features
3. Thread the new objective through:
   - `learned_controller.py`
   - `benchmarking.py`
   - `cli.py`
4. Add tests for:
   - new feature fields
   - new objective selection
   - dataset payload / training summary behavior
5. Add a short research note / config artifact for the new training mode.
6. Sync progress and commit to git.

## Status

- code inspection: complete
- design: complete
- implementation: complete
- validation: complete
- git sync: in progress

## Completed This Iteration

1. Added a new `runtime_aligned` learned total-length target mode.
2. Collected per-round training timings from the decoder:
   - draft continuation append runtime
   - target cached-batched verify runtime
3. Extended learned total-length features with more direct acceptance / quality
   signals and candidate efficiency fields.
4. Threaded the new target mode through:
   - offline fitting
   - benchmarking fit entrypoints
   - CLI surface
5. Added unit coverage for:
   - new feature fields
   - runtime-aligned example targets
   - artifact training summary behavior
6. Ran full validation:
   - `pytest -q`
   - `ruff check src/specdec tests`
7. Ran real-model fitting and a policy compare on the maintained SmolLM2 path.

## Key Outcome

- On the same 10-prompt SmolLM2 fitting set:
  - `gain_vs_stop` validation selection accuracy: `0.577465`
  - `runtime_aligned` validation selection accuracy: `0.661972`
  - `gain_vs_stop` validation policy gain: `-0.673099 ms`
  - `runtime_aligned` validation policy gain: `1.249841 ms`
- On a 5-run interleaved real-model compare for
  `prompt="Speculative decoding is"`:
  - heuristic wall time: `1.712834 s`
  - runtime-aligned controller wall time: `1.667994 s`
  - controller saved about `0.044839 s`
  - tokens/s ratio controller vs heuristic: `1.027384`
