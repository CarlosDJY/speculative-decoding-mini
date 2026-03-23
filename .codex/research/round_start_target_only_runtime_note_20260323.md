# Round-Start Target-Only Runtime Note

Date: 2026-03-23

## What changed

- Unified the round-start learned gating path onto the existing `proposal_cost_model_round_start_target_only_gate`.
- Removed the temporary `proposal_cost_model_round_start_single_step_gate` config/runtime path.
- Fixed the real-model learned total-length runtime bug where `build_learned_round_controller_total_length_feature_dict(...)` was called without `stop_candidate_total_length`.
- Implemented a real greedy runtime branch for `round_mode="target_only"`:
  - emit one token directly from `target_session.current_logits`
  - keep draft and target sessions in sync for the next round
  - record `target_only_rounds` and `target_only_tokens`
  - expose `trace.target_only_token_id`
- Updated trace accounting so target-only rounds contribute to emitted-token counting and draft catch-up profiling.

## Validation

- Targeted test suite:
  - `pytest tests/test_config_loader.py tests/test_benchmarking.py tests/test_decoder_greedy.py tests/test_learned_controller.py -q`
  - Result: `118 passed`

## Real-model compare

Prompt set:
- `.codex/prompts/compiled_static_eval_prompts_20260323_large.txt`
- 24 prompts

Configs:
- Heuristic:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- Maintained round controller:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv42_schedule3_quality_0_5_20260323.yaml`
- New learned round-start target-only controller:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_runtime_aligned_large_train_round_start_gate_20260323.yaml`

Run settings:
- `warmup_runs=1`
- `repeat_runs=1`
- `local_files_only=True` forced for both models

Output artifact:
- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_round_start_target_only/benchmark_proposal_policy_prompt_set_compare_20260323_122505_847566.json`

### Aggregate result

Target-only baseline:
- wall time: `1.6648 s`
- target model calls: `64`
- throughput: `38.50 tok/s`

Heuristic speculative:
- wall time: `2.0220 s`
- target model calls: `41`
- draft model calls: `48`
- throughput: `31.90 tok/s`

Maintained quality-aware best-total:
- wall time: `2.0039 s`
- target model calls: `40`
- draft model calls: `49`
- throughput: `32.17 tok/s`

Learned round-start target-only:
- wall time: `2.0354 s`
- target model calls: `44`
- draft model calls: `44`
- throughput: `31.56 tok/s`

### Immediate interpretation

- The new action space is live: the learned controller is no longer just pretending to have a target-only candidate.
- However, this first learned target-only runtime is not yet a performance win.
- Compared with the maintained round controller, it reduced draft calls a bit (`49 -> 44`) but increased target calls (`40 -> 44`), and overall wall-clock regressed slightly (`2.0039 s -> 2.0354 s`).

## Did target-only actually trigger?

Direct learned-config decode sweep across the same 24 prompts showed:

- total `target_only_rounds`: `60`
- total `target_only_tokens`: `60`
- prompts with at least one target-only round: `23 / 24`
- average target-only rounds per prompt: `2.5`
- max target-only rounds on one prompt: `8`

Aggregate metrics for that direct sweep:

- average target model calls per prompt: `44.08`
- average draft model calls per prompt: `43.67`
- emitted tokens per prompt: `64`

## What this means

- The problem is not "the new branch never fires."
- The problem is "it fires, but the controller is not choosing it in a way that improves total wall-clock."
- In practice, the learned controller is likely giving up too much verify amortization / extra-token benefit in exchange for avoiding a few speculative continuation calls.

## Correctness status

Large prompt-set compare still shows the same broad correctness issue on the compiled/static maintained HF path:

- Heuristic matches exact full-forward on `17 / 24` prompts.
- Maintained quality-aware best-total matches exact full-forward on `14 / 24` prompts.
- Learned round-start target-only matches exact full-forward on `15 / 24` prompts.

So this change improved runtime functionality, but it did not resolve the existing large-prompt correctness mismatches.

## Practical next step

The next optimization step should not be "make target-only fire more often" blindly.

Instead:

1. Add target-only-aware features into the learned controller training target so it learns when target-only really helps wall-clock, not just utility proxy.
2. Compare learned controller choices against realized per-round outcomes:
   - when target-only was selected
   - how many target calls were saved or lost
   - whether the lost speculative extra token outweighed the draft savings
3. Consider allowing the controller to choose among:
   - target-only
   - normal speculative
   - explicit no-speculation / single-step style behavior
   but only after the round-level wall-clock target is calibrated around the real runtime costs.
