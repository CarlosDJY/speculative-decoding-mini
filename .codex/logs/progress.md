# Progress Log

> Note:
> This file was accidentally truncated on `2026-03-22` during documentation work and
> has been reconstructed in condensed form from:
> - `.codex/research/findings.md`
> - `.codex/logs/kv_cache_progress.md`
> - `.codex/research/development_retrospective_20260321.md`
> - `.codex/research/development_retrospective_20260321_performance_followup.md`
> - `.codex/research/development_retrospective_20260322_runtime_deep_dive.md`
>
> The goal of this rebuilt file is to restore a usable session-level map of the
> project. The most detailed primary research history remains in `findings.md` and
> the retrospective documents.

## Session: 2026-03-20 / 2026-03-21 Planning, Requirements, And Scaffold

### Actions taken
- Established the project goal:
  - build a maintainable, testable, learning-oriented Speculative Decoding Mini
    implementation
- Chose a file-based working style under `.codex/`:
  - `.codex/plans/task_plan.md`
  - `.codex/research/findings.md`
  - `.codex/logs/progress.md`
- Set the initial engineering direction:
  - correctness first
  - software engineering quality first
  - keep the implementation modular rather than notebook-style
- Designed the initial module layout:
  - `adapters`
  - `sampling`
  - `decoder`
  - `metrics`
  - `autoregressive`
  - `cli`

### Outcome
- The repo stopped being an empty placeholder and gained a stable engineering frame.
- The persistent planning/research/progress workflow was established from the start.

## Session: 2026-03-21 Conda Environment And CUDA Baseline

### Actions taken
- Created the `specdec` conda environment.
- Installed CUDA PyTorch rather than CPU-only PyTorch.
- Added reproducible env files:
  - `environment.yml`
  - `scripts/create_env.ps1`
- Validated that CUDA was visible from the environment.

### Issues encountered
- Fresh conda runs were polluted by user-site packages.
- The fix was to use:
  - `PYTHONNOUSERSITE=1`
  - and later prefer direct env executables over `conda run` for repeated commands

### Outcome
- A stable Windows development environment was established.

## Session: 2026-03-21 Core Algorithm And Toy Backend

### Actions taken
- Implemented the core speculative decoding loop:
  - draft propose
  - target verify
  - accept / reject
  - correction
  - all-accept continuation
- Added unified sampling handling for:
  - `greedy`
  - `multinomial`
- Added a toy adapter path:
  - `BigramModelAdapter`
- Added early tests to lock correctness on the toy path.

### Outcome
- The algorithm was validated in a controllable environment before real-model
  complexity was introduced.

## Session: 2026-03-21 Hugging Face Real-Model Path And Qwen First Pass

### Actions taken
- Added `HFModelAdapter`.
- Added YAML-driven real-model config loading.
- Added CLI support for config-based runs.
- Downloaded and ran the first real Qwen pair:
  - draft:
    - `Qwen/Qwen3.5-0.8B-Base`
  - target:
    - `Qwen/Qwen3.5-2B-Base`

### Outcome
- The project reached a real-model speculative decoding run end-to-end.
- The first benchmark showed:
  - target calls were reduced
  - but speculative wall-clock was still slower than target-only

### Key lesson
- Reducing target calls alone was not enough without a better runtime path.

## Session: 2026-03-21 Session-Based KV Cache Foundation

### Actions taken
- Reworked the adapter layer around persistent sessions.
- Added session abstractions for:
  - toy backend
  - Hugging Face backend
- Switched target-only generation to a persistent session.
- Switched speculative decoding to:
  - keep a committed target session
  - use forked draft sessions for lookahead

### Verification
- `ruff check src/specdec tests`
  - passed
- `pytest tests`
  - passed

### Outcome
- Full-prefix recomputation was eliminated from the maintained real-model path.
- This became the base for all later cache-aware work.

## Session: 2026-03-21 Qwen Cache Probe And SmolLM2 Pivot

### Actions taken
- Probed cache-alignment behavior on Qwen and SmolLM2.
- Added reusable cache probing utilities and CLI support.
- Added SmolLM2 pair configs:
  - `HuggingFaceTB/SmolLM2-135M`
  - `HuggingFaceTB/SmolLM2-1.7B`

### Main finding
- On the tested `transformers` route:
  - Qwen did not hold the required cached multi-token verify alignment
  - SmolLM2 did

### Outcome
- The maintained real-model line pivoted from Qwen to SmolLM2 for the
  attention-only cached-batched verification track.

## Session: 2026-03-21 Cached-Batched Verify, Exact Baseline, And Greedy Recovery

### Actions taken
- Added `decode.target_verify_mode` with:
  - `incremental`
  - `cached_batched`
- Added session rewind support where available.
- Switched the target-only reference for cached-batched comparisons to:
  - `exact_full_forward`
- Separated greedy into a deterministic verify/correct path:
  - accept iff `draft_token == argmax(target_logits)`
  - reject by emitting `argmax(target_logits)`

### Outcome
- Exact correctness was restored on the maintained SmolLM2 path.
- A correctness-safe comparison framework for benchmark work was established.

### Landmark artifact
- `outputs/benchmarks/benchmark_20260321_174354.json`

## Session: 2026-03-21 Profiling Infrastructure And First Runtime Attribution

### Actions taken
- Added decorator-based profiling instrumentation.
- Recorded:
  - call counts
  - total wall time
  - self wall time
- Added profiling hooks across:
  - decoder
  - autoregressive path
  - HF forward/session hot paths
- Added CLI profiling entrypoints.

### Main finding
- Wall-clock was overwhelmingly dominated by model forward time.
- The bottleneck was not trace bookkeeping or generic Python control flow.

### Outcome
- Performance work became evidence-driven rather than guess-driven.

## Session: 2026-03-21 Draft Replay Optimization

### Actions taken
- Removed unnecessary committed-draft replay after rejection where proposal-side
  cached state could be reused.
- Reused proposal session state more aggressively on rejection recovery.

### Outcome
- Draft calls and total forwards dropped materially.
- Rejection recovery stopped being a major avoidable tax.

## Session: 2026-03-21 Deferred Target Token

### Actions taken
- Changed target commit handling so the final committed target token is deferred into
  the next batched verify round instead of being materialized immediately at round end.

### Main measured effect
- `target_model_calls` dropped:
  - `32 -> 17`
- The target refresh bucket largely disappeared from the hot-path profile.

### Outcome
- Target refresh stopped being the main performance problem.
- The dominant remaining problem shifted even more clearly to draft proposal runtime.

### Representative artifacts
- `outputs/benchmarks/benchmark_20260321_183847.json`
- `outputs/benchmarks/benchmark_20260321_184026.json`
- `outputs/profiles/profile_20260321_184159.json`

## Session: 2026-03-21 / 2026-03-22 Compile And HF-Native Runtime Deep Dive

### Actions taken
- Connected compile-related config surface into the HF adapter.
- Investigated:
  - `cudagraphs`
  - `aot_eager`

## Session: 2026-03-23 Decision-Level Action Selector Refactor

### Actions planned
- Replace the current learned total-length candidate regressor with a true
  decision-level action selector.
- Preserve backward compatibility for existing candidate-utility artifacts while
  adding a new decision-level prediction path.
- Reuse the existing grouped-by-decision learned-controller dataset flow rather than
  inventing a second disconnected pipeline.

### Current status
- Planning and design inspection started.
- Dedicated plan file added:
  - `.codex/plans/action_selector_controller_20260323.md`
  - `inductor`
- Added `torch.compiler.cudagraph_mark_step_begin()` where needed.
- Verified the current native Windows environment behavior carefully.

### Main findings
- On this machine, the maintained compiled draft path became:
  - `static cache + cudagraphs`
- `inductor + Triton` on native Windows remained blocked.
- Compile-path behavior needed to be treated as a real engineering compatibility
  problem, not just a benchmark switch.

### Outcome
- The maintained HF-native compiled draft line stabilized around `cudagraphs`.

## Session: 2026-03-22 Target And Draft Runtime Decomposition

### Actions taken
- Extended profiling from whole wrapper calls down into:
  - `prepare`
  - `cache_position`

## Session: 2026-03-23 Learned Round Controller First End-To-End Pass

### Actions taken
- Added a new round-level controller mode:
  - `proposal_cost_model_round_selection_mode = learned_binary`
- Added learned-controller artifact support:
  - runtime loading
  - offline fitting
  - JSON save/load
- Added a new training/data-collection path:
  - `fit_transformers_learned_round_controller_config(...)`
  - CLI command:
    - `fit-learned-round-controller-config`
- Added a reusable prompt bank:
  - `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`
- Added richer trace fields for controller introspection:
  - `draft_token_cost_model_continue_probabilities`

### Issues encountered
- Real greedy traces can contain `inf` logit gaps.
- Feeding raw `inf` gaps into learned features caused a subtle failure:
  - zero-weight linear features can still produce `nan` through `0 * inf`
  - controller probabilities then silently collapsed to bad values
- The fix was to sanitize learned-controller gap inputs before feature construction:
  - `nan -> 0.0`
  - `inf / -inf -> finite clamps`

### Verification
- `python -m pytest -q`
  - passed with `153 passed`
- `python -m ruff check src/specdec tests`
  - passed

### Real-model training result
- Trained both:
  - `linear`
  - `mlp`
- Training prompt bank size:
  - `10`
- Collected learned examples:
  - `288`
- Selected model:
  - `mlp`
- Selected artifact:
  - `outputs/analysis/learned_round_controller_20260323/learned_round_controller_artifact_20260323_050959_342154.json`

### Real-model benchmark result
- Compare artifact:
  - `outputs/analysis/learned_round_controller_20260323/benchmark_proposal_policy_compare_20260323_051027_674633.json`
- Learned controller vs heuristic on the maintained SmolLM2 prompt:
  - wall time:
    - `1.7902 s -> 1.7478 s`
  - tokens/s:
    - `35.75 -> 36.63`
  - target calls:
    - `29 -> 33`
  - draft calls:
    - `41 -> 37`
- Interpretation:
  - the learned controller slightly improved wall-clock over the heuristic baseline
  - but it did so mainly by reducing draft continuation, not by reducing target verify
  - it still did not beat target-only

### Outcome
- The data-driven round-level controller route is now real, test-covered, and benchmarked.
- A small neural-network controller is feasible on this codebase.
- The next iteration should focus on:
  - richer features
  - better expected-total-cost targets
  - multi-prompt compare
  - `forward`
  - `materialize_logits`
  - `commit`
- Added deeper runtime probes for:
  - compiled draft single-token decode
  - shadow eager decode
  - direct compiled forward handles

### Main findings
- Wrapper-level overhead is negligible compared with forward time.
- The dominant cost is inside the model forward itself, especially decoder layers.
- The thin single-token cudagraphs specialization has almost no headroom left over
  the generic compiled path on this stack.

### Representative artifact
- `outputs/analyses/draft_cudagraphs_thin_vs_generic_probe_20260322_072218.json`

## Session: 2026-03-22 Call-Shape Optimization And Interleaved Benchmarking

### Actions taken
- Continued reducing unnecessary draft single-token calls.
- Added interleaved same-process compare flows to reduce benchmark noise.
- Explored proposal-policy shaping via lighter confidence signals.

### Main findings
- Some proposal-policy tuning helps, but only within a narrow band.
- Pushing thresholds harder eventually trades too much target work back in.

### Representative artifact
- `outputs/analyses/logit_gap_threshold_sweep_interleaved_20260322_072506.json`

## Session: 2026-03-22 Round-Level Gating And Draft Runtime Shaping

### Actions taken
- Added correctness-safe round-level conservative controls:
  - `round_single_step_after_correction`
  - `round_single_step_after_low_accept_rounds`
  - `round_single_step_low_accept_max_accepted_tokens`
- Added draft runtime-shaping surface:
  - `max_decoder_layers`
  - `quantization`
- Added config and benchmark metadata support for these controls.

### Main findings
- Low-accept cooldown is correctness-safe but net-negative on the maintained
  real-model path.
- A stricter logit-gap based round-level gating path is not correctness-safe enough
  on the maintained HF cached-batched real-model route and is therefore blocked there.

### Representative artifacts
- `outputs/analysis/round_trace_summary_latest.json`
- `outputs/analysis/low_accept_compare_20260322_084815.json`
- `outputs/benchmarks/round_gating_sanity_20260322_075149.json`
- `outputs/benchmarks/round_gating_sanity_postfix_20260322_075448.json`

## Session: 2026-03-22 Quantization Follow-Up

### Actions taken
- Installed and tested `bitsandbytes`.
- Probed quantized draft loading in several maintained-stack variants.
- Added a config guard against:
  - `compile_enabled=true` with non-null `quantization`

### Main findings
- Quantized draft loading can succeed on this machine.
- But on the maintained native Windows HF stack, draft-side bitsandbytes
  quantization is strongly net-negative for wall-clock.

### Representative artifacts
- `outputs/analysis/quantization_probe_latest.json`
- `outputs/analysis/quantization_compare_20260322_085258.json`

## Session: 2026-03-22 ONNX Draft Spike

### Actions taken
- Installed `onnxruntime-gpu==1.22.0`.
- Added an experimental `ONNXModelAdapter`.
- Added CLI support:
  - `python -m specdec.cli onnx-draft-spike ...`
- Added ONNX adapter tests.
- Evaluated ONNX quantized draft graphs from:
  - `onnx-community/SmolLM2-135M-ONNX`

### Main findings
- The ONNX draft route is architecturally compatible with the existing decoder core.
- Some ONNX draft graphs show attractive microbenchmark behavior.
- But end-to-end speculative wall-clock still loses because draft quality/acceptance
  degrades enough to erase the primitive-level speed win.

### Outcome
- ONNX remains a useful spike and research branch, but not the maintained mainline.

## Session: 2026-03-22 Retrospective Chain

### Actions taken
- Wrote and maintained a retrospective chain that now includes:
  - `.codex/research/development_retrospective_20260321.md`
  - `.codex/research/development_retrospective_20260321_performance_followup.md`
  - `.codex/research/development_retrospective_20260322_runtime_deep_dive.md`
  - `.codex/research/development_retrospective_20260322_system_followup.md`

### Outcome
- The project now has a learning-oriented documentary trail from:
  - initial scaffold
  - through correctness recovery
  - through runtime deep dives
  - into late-stage system-level experiments and spike evaluation

## Current Mainline Snapshot

- draft model:
  - `HuggingFaceTB/SmolLM2-135M`
- target model:
  - `HuggingFaceTB/SmolLM2-1.7B`
- draft runtime:
  - `static cache + cudagraphs`
- target runtime:
  - `dynamic cache + cached_batched`
- target-only reference kernel:
  - `exact_full_forward`
- greedy behavior:
  - deterministic verify/correct path

## Current Honest Status

- Correctness on the maintained path is clear and stable.
- Benchmark methodology is much more trustworthy than earlier in the project.
- The main bottlenecks are now well understood.
- Speculative decoding still has not yet achieved a stable, clear wall-clock win over
  target-only on the maintained HF-native line.
- The remaining problem is no longer “we do not know where time goes,” but rather:
  - how to trade off draft cost, target verify cost, acceptance quality, and
    engineering maintainability well enough to win end-to-end.

## Session: 2026-03-22 Git Initialization And Optimization-Space Review

### Actions taken
- Initialized the repository as a local Git repo on branch `main`.
- Created the first baseline commit for the current project state.
- Reviewed the latest retrospective chain and core maintained-path code to map the
  remaining optimization space.
- Wrote a focused follow-up research note:
  - `.codex/research/optimization_opportunities_20260322.md`

### Git milestone
- Root commit:
  - `9285084`
  - `Initial import of speculative decoding project`

### Main conclusions captured
- The highest-priority remaining line inside the current HF-native mainline is now:
  - real `max_decoder_layers` draft sweeps
  - followed by a simple data-driven cost model for gating / gamma decisions
  - followed by joint search over draft runtime shaping and round policy
- Medium-priority work remains around:
  - further reducing draft single-token calls
  - lighter deterministic-greedy target information flow
- Research-grade next-stage directions remain:
  - self-speculative / early-exit
  - MTP / multi-token proposal
  - more decode-native runtime/backend exploration

## Session: 2026-03-22 Draft Layer Sweep And Target Verify Read-Back

### Actions taken
- Ran a direct-Python draft `max_decoder_layers` sweep on the maintained SmolLM2
  config with:
  - `base`
  - `24`
  - `20`
  - `16`
  - `12`
  - `8`
- Ran a deeper target verify breakdown probe to separate:
  - wrapper cost
  - model-call cost
  - module-group cost
- Added a compact research note:
  - `.codex/research/layer_sweep_and_target_verify_20260322.md`

### Reliable artifacts
- `outputs/analysis/layer_sweeps/benchmark_draft_layer_sweep_20260322_191526_550705.json`
- `outputs/analysis/target_verify_breakdown/target_verify_forward_breakdown_probe_20260322_191205.json`
- `outputs/analysis/target_decode_runtime/chunk_1/decode_runtime_probe_20260322_192002.json`
- `outputs/analysis/target_decode_runtime/chunk_2/decode_runtime_probe_20260322_192008.json`
- `outputs/analysis/target_decode_runtime/chunk_3/decode_runtime_probe_20260322_192015.json`
- `outputs/analysis/target_decode_runtime/chunk_4/decode_runtime_probe_20260322_192022.json`

### Outcome
- On the current maintained path, direct draft layer cropping is strongly
  net-negative:
  - all cropped variants remained exact
  - but acceptance collapsed and target calls re-inflated badly
- The target verify read-back is now even clearer:
  - wrapper/materialization overhead is tiny
  - the real cost is still inside model forward
  - and steady-state 2-4 token batched target verify remains relatively efficient

## Session: 2026-03-22 Simple Cost Model And Combined Search

### Actions taken
- Measured steady-state draft single-token append costs for:
  - base draft
  - `layers_12`
  - `layers_8`
- Built a simple cost interpretation from:
  - draft append cost
  - target verify batched cost
- Ran a combined exploratory search over:
  - layer variant
  - `gamma`
  - `proposal_logit_gap_threshold`
- Added a compact research note:
  - `.codex/research/cost_model_and_joint_search_20260322.md`

### Reliable artifacts
- `outputs/analysis/draft_decode_runtime/base/decode_runtime_probe_20260322_191841.json`
- `outputs/analysis/draft_decode_runtime/layers_12/decode_runtime_probe_20260322_191857.json`
- `outputs/analysis/draft_decode_runtime/layers_8/decode_runtime_probe_20260322_191909.json`
- `outputs/analysis/combined_search/combined_layer_gamma_threshold_search_20260322.json`

### Outcome
- The simple cost picture is now much clearer:
  - base draft single-token proposal append is roughly as expensive as a whole
    batched target verify call
- The best tested point in the combined search remains:
  - uncut base draft
  - `gamma = 2`
  - `proposal_logit_gap_threshold = 1.0`
- Cropped drafts only become less bad when `gamma` collapses toward `1`, which is
  consistent with the interpretation that low-quality draft lookahead no longer pays
  for itself.

## Session: 2026-03-22 Cost-Model Proposal Controller And Layer/Gamma Joint Search

### Actions taken
- Added a new proposal-level cost-model controller to the maintained decoder path.
- Extended config loading, validation, trace payloads, and benchmark metadata to
  carry the new controller settings.
- Added focused unit tests for:
  - config conflicts
  - greedy-only guardrails
  - high-value continue behavior
  - low-value early-stop behavior
- Ran a shared-process real-model compare across:
  - current heuristic baseline
  - several cost-model parameter points
- Ran a small joint search across:
  - `base`
  - `layers_12`
  - `layers_8`
  - with:
    - `gamma = 1`
    - `gamma = 2` heuristic / cost-model
    - `gamma = 3` heuristic / cost-model

### Main artifacts
- `outputs/analysis/controller_compare/controller_compare_20260322_194951_499359.json`
- `outputs/analysis/controller_compare/controller_compare_high_repeat_20260322_195621_119424.json`
- `outputs/analysis/layer_gamma_controller_search/layer_gamma_controller_search_20260322_195438_580984.json`
- `.codex/research/cost_model_controller_and_joint_search_20260322.md`

### Outcome
- The new cost-model controller is now a real maintained-path feature rather than a
  note in research docs.
- On the maintained `base` draft path, it improved over the current
  `proposal_logit_gap_threshold = 1.0` heuristic.
- Under a higher-repeat compare, the best tested controller point still remained
  slightly slower than `target-only`, but it closed the gap materially.
- The joint search also made one important failure mode explicit:
  - when draft layers are cropped aggressively, a controller that only sees runtime
    cost becomes too willing to speculate
  - acceptance collapse then eats the whole gain back

### Updated next-step framing
- Continue on the data-driven controller line.
- Do not treat lower draft runtime as sufficient evidence to speculate more.
- The next controller revision should model draft quality degradation more directly,
  not just draft append cost.

## Session: 2026-03-22 Round-Controller Future-Step Prior Fix

### Actions taken
- Re-read the maintained round-controller implementation and the newest
  calibration / benchmark artifacts.
- Ran a real-model round-trace analysis on:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_20260322.yaml`
- Confirmed from trace-level fields that the controller had collapsed to:
  - proposal length `1` only
  - effective `gamma = 1`
- Identified the root cause in the acceptance calibration model:
  - missing future-step calibration was falling back to the global `default`
    prior instead of the most specific layer/state context prior
- Patched the acceptance-model fallback and added a focused regression test.
- Re-ran:
  - `pytest tests/test_acceptance.py tests/test_decoder_greedy.py tests/test_benchmarking.py`
  - `ruff check src/specdec tests`
- Re-ran real-model:
  - round-trace analysis
  - round-controller benchmark
  - heuristic benchmark for same-day directional comparison

### Main artifacts
- `outputs/analysis/round_trace_analysis_20260322_205520_976105.json`
- `outputs/analysis/round_trace_analysis_20260322_210237_870481.json`
- `outputs/benchmarks/benchmark_20260322_210250_398907.json`
- `outputs/benchmarks/benchmark_20260322_210406_083963.json`

### Outcome
- The root cause of the invariant controller sweep is now understood and fixed.
- The calibrated round-controller no longer collapses to a pure length-1 regime.
- On the post-fix real-model run:
  - proposal histogram moved to:
    - `{"1": 8, "2": 18}`
  - `target_model_calls` dropped to `27`
  - `draft_model_calls` rose to `44`
  - `acceptance_rate` rose to `88.64%`
- The post-fix round-controller benchmark produced an exact-correct run with:
  - speculative wall-clock beating target-only by about `1.086x`

### Updated next-step framing
- Add a shared-process controller-vs-heuristic compare so the relative ranking is
  measured under the same cycle order and cache state.
- Now that the controller is no longer stuck on one side of the boundary, revisit:
  - `proposal_cost_model_future_token_value_ms`
  - verify-cost inputs
  - joint search with draft-shaping knobs

## Session: 2026-03-22 Shared Proposal-Policy Compare And Retune

### Actions taken
- Added a new shared-process interleaved compare runner for:
  - `target_only`
  - `heuristic`
  - `round_controller`
- Added a matching CLI entry:
  - `benchmark-proposal-policy-compare-config`
- Added validation so the two input configs must match on shared benchmark context:
  - models
  - prompt
  - sampling
  - `gamma`
  - `max_new_tokens`
  - target verify mode
  - and related round-shape settings
- Added unit tests for:
  - compare payload construction
  - shared-setting mismatch rejection
- Ran real-model compare on:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_20260322.yaml`
- Ran a real-model sweep over:
  - `proposal_cost_model_future_token_value_ms`
  - values:
    - `40.0`
    - `45.0`
    - `50.89`
    - `55.0`
- Ran a second confirmation compare for the best sweep point.

### Main artifacts
- `outputs/benchmarks/benchmark_proposal_policy_compare_20260322_211545_468501.json`
- `outputs/analysis/proposal_policy_sweep/proposal_policy_future_value_sweep_20260322_211904.json`
- `outputs/benchmarks/benchmark_proposal_policy_compare_20260322_212033_580629.json`

### Outcome
- We now have an apples-to-apples compare harness for policy experiments.
- Under the first 5-run compare:
  - heuristic was still slightly faster than the original post-fix controller point
- The controller was then retuned with the new harness.
- Best observed point in this round:
  - `proposal_cost_model_future_token_value_ms = 40.0`
- Confirmation run at that point:
  - tuned controller was slightly faster than heuristic
  - tuned controller was also slightly faster than target-only
- Saved the tuned config to:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_tuned_fv40_20260322.yaml`

### Updated next-step framing
- The controller is now in the tuneable zone rather than the broken zone.
- Next useful work should focus on model quality vs cost rather than a single scalar:
  - calibrate richer acceptance features
  - or jointly tune:
    - `future_token_value_ms`
    - verify-cost schedule
    - draft runtime shaping knobs

## Session: 2026-03-22 Proposal-Policy Retrospective Documentation

### Actions taken
- Wrote a new standalone retrospective document that continues from the earlier
  2026-03-22 runtime and system follow-up notes.
- Focused the new document on the proposal-policy stage:
  - why heuristic tuning started to plateau
  - how the calibrated round-controller was introduced
  - which real bugs blocked it
  - how the future-step prior fallback bug was diagnosed and fixed
  - how the shared-process compare runner changed the evaluation methodology
  - how the `future_token_value_ms` retune changed the current best point

### New document
- `.codex/research/development_retrospective_20260322_proposal_policy_followup.md`

### Outcome
- The retrospective chain now covers the project through the current
  proposal-policy/controller stage, not just through the earlier runtime deep-dive
  stage.
- A future reader can now follow the project in order from:
  - project bootstrap
  - correctness recovery
  - runtime deep dive
  - system-level follow-up
  - proposal-policy/controller evolution

## Session: 2026-03-22 Proposal-Policy Joint Search

### Actions taken
- Added a new shared-process proposal-policy joint search runner for:
  - `target_only`
  - `heuristic`
  - multiple round-controller variants in one interleaved schedule
- Added:
  - `src/specdec/benchmarking.py`
    - `benchmark_transformers_proposal_policy_joint_search_configs(...)`
    - normalization helpers for:
      - `future_token_value_ms`
      - verify-cost schedules
    - variant ranking by wall-clock
- Added:
  - `src/specdec/cli.py`
    - `benchmark-proposal-policy-joint-search-config`
- Added unit tests for:
  - float search-axis normalization
  - verify schedule normalization
  - joint-search payload construction
- Validated:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests/test_benchmarking.py tests/test_config_loader.py tests/test_decoder_greedy.py`
    - pass
- Ran a real-model pilot joint search on:
  - heuristic config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
  - controller base config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_tuned_fv40_20260322.yaml`
- Pilot search space:
  - `future_token_value_ms`
    - `35.0`
    - `40.0`
    - `45.0`
  - verify-cost schedules:
    - `[16.6073, 21.5955]`
    - `[18.4525, 23.9950]`
    - `[20.2978, 26.3945]`

### Main artifacts
- `outputs/analysis/proposal_policy_joint_search/benchmark_proposal_policy_joint_search_20260322_222130_298500.json`
- `.codex/research/proposal_policy_joint_search_20260322.md`

### Outcome
- The repo now has a maintained proposal-policy joint search tool rather than a
  one-off scalar sweep flow.
- On the first real-model 3x3 pilot grid:
  - no controller variant beat the heuristic baseline on wall-clock
  - the best controller point was:
    - `future_token_value_ms = 45.0`
    - verify schedule:
      - `[16.6073, 21.5955]`
  - that point reduced target calls:
    - `27 vs 29`
  - but still lost on wall-clock:
    - about `+0.024 s` slower than heuristic
- The top controller points all clustered around:
  - `future_token_value_ms = 45.0`
- Verify-cost schedule mattered, but within this narrow bracket it was not the
  primary driver of ranking.

### Updated next-step framing
- Keep the joint-search runner and use it as the main policy-evaluation harness.
- Expand verify-cost search beyond simple uniform rescaling.
- Consider the next controller iteration as:
  - better quality / acceptance modeling
  - not just more scalar retuning

## Session: 2026-03-22 Proposal-Policy Quality-Signal And Benchmark-Stats Follow-Up

### Actions taken
- Added a new round-controller quality-signal knob:
  - `proposal_cost_model_observed_quality_weight`
- Implemented round-local quality residual logic:
  - compare observed accept-prob estimates against context priors
  - use the residual to adjust future-step acceptance priors
- Added trace fields for the new signal:
  - proposal-step quality adjustment
  - round-trace quality adjustments
- Strengthened benchmark statistics for proposal-policy experiments:
  - `run_count`
  - wall-time median / MAD / min / max
  - tokens-per-second median / MAD / min / max
  - aggregate throughput
  - paired-cycle wall-time deltas for heuristic vs controller
- Raised default `repeat_runs` for proposal-policy compare and joint-search from:
  - `3`
  - to:
    - `5`
- Added / updated unit tests for:
  - config loading and validation of the new quality-signal knob
  - toy controller behavior under observed-quality adjustment
  - benchmark payload regression for richer stats
- Validated:
  - `ruff check src/specdec tests`
    - pass
  - `pytest tests/test_acceptance.py tests/test_config_loader.py tests/test_decoder_greedy.py tests/test_benchmarking.py`
    - pass

### Main artifacts
- `outputs/analysis/quality_signal_compare/quality_signal_weight_sweep_20260322_225339.json`
- `outputs/analysis/quality_signal_compare/quality_signal_weight_sweep_fv45_20260322_225813.json`
- `.codex/research/proposal_policy_quality_signal_followup_20260322.md`

### Outcome
- The repo now has a maintained hook for injecting a direct round-local quality
  residual into the controller, but the first real-model results were negative.
- On the tuned `fv40` controller line with `repeat_runs = 7`:
  - `quality_weight = 0.0` remained the best of the tested points
  - `quality_weight = 1.0` did not help
  - `quality_weight = 2.0` was clearly worse
- On a more aggressive `fv45` controller line with `repeat_runs = 7`:
  - the quality signal still did not beat heuristic
  - and also did not improve over the no-quality-signal controller point
- The statistics side did improve materially:
  - compare payloads now expose median / MAD style read-backs
  - paired-cycle wall-time deltas are now available directly in the payload

### Updated next-step framing
- Keep the richer benchmark statistics and higher repeat counts as the new
  default way to evaluate small policy changes.
- Do not promote the current observed-quality residual as a new mainline config.
- If continuing on quality modeling, prefer:
  - richer round state
  - streak-aware calibration contexts
  - or a more expressive expected-cost controller

## Session: 2026-03-23 Controller Tradeoff And Guardrail Follow-Up

### Actions taken
- Added maintained compare configs for the current SmolLM2 controller follow-up:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv40_20260323.yaml`
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_greedy_marginal_fv40_20260323.yaml`
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_greedy_marginal_guardrail_1_0_fv40_20260323.yaml`
- Ran a real-model shared-process compare across:
  - `heuristic`
  - `best_total_score`
  - `greedy_marginal`
  - `greedy_marginal + after_full_accept guardrail`
- Probed real `after_full_accept` first-gap distribution on the maintained prompt.
- Ran traced single-run readback for guardrail hit inspection.
- Ran fresh micro-probes for:
  - draft single-token append runtime
  - target cached verify wrapper/module breakdown for length `1` and `2`
- Ran a guardrail threshold sweep on:
  - `0.25`
  - `0.5`
  - `1.0`
  - `1.5`

### Main artifacts
- `outputs/analysis/controller_compare/controller_compare_20260323_014716_426207.json`
- `outputs/analysis/controller_tradeoff_20260323/decode_runtime_probe_20260323_015826.json`
- `outputs/analysis/controller_tradeoff_20260323/target_verify_forward_breakdown_probe_20260323_015831.json`
- `outputs/analysis/controller_tradeoff_20260323/target_verify_forward_breakdown_probe_20260323_015836.json`
- `outputs/analysis/controller_tradeoff_20260323/guardrail_threshold_sweep_20260323_020700_578871.json`
- `.codex/research/controller_tradeoff_20260323.md`

### Outcome
- `heuristic gap 1.0` remained the fastest maintained speculative policy.
- `best_total_score` and `greedy_marginal` were effectively tied on real wall-clock.
- `greedy_marginal + guardrail(1.0)` improved over bare `greedy_marginal`:
  - saved about `28.5 ms`
  - reduced draft calls:
    - `41 -> 37`
  - increased target calls:
    - `31 -> 35`
- Fresh micro-probes showed why this direction helps:
  - draft `append_token_from_fork`:
    - about `32.94 ms`
  - target verify wrapper, length `1`:
    - about `25.74 ms`
  - target verify wrapper, length `2`:
    - about `40.99 ms`
- The benchmark delta and the probe delta were directionally consistent:
  - replacing one draft single-token append with one short target verify can be a win
  - but not enough, in the current controller form, to beat heuristic overall
- Guardrail sweep result:
  - best of the tested guardrail thresholds was around `1.0`
  - `0.5`, `1.0`, and `1.5` formed a near-plateau
  - `0.25` was clearly too conservative and worse

### Updated next-step framing
- Do not keep blindly sweeping guardrail thresholds.
- Higher-value next steps are:
  - reduce target cached-batched verify runtime further
  - or make the controller’s replacement decision more directly expected-cost aware
  - while checking whether draft runtime reductions change the controller optimum

## Session: 2026-03-23 Expected-Cost Controller Semantics Alignment

### Actions taken
- Re-read the round-level controller and acceptance calibration semantics together.
- Identified that the acceptance calibration artifact is cumulative / joint by step,
  while the controller scoring path had been treating those probabilities as if they
  were conditional survival probabilities.
- Patched `src/specdec/decoder.py` so the maintained round controller now:
  - interprets observed and forecast step probabilities as cumulative
  - clamps future cumulative probabilities against the previously reached step
  - computes expected emitted tokens from cumulative rejection mass directly
- Added focused regression tests in:
  - `tests/test_decoder_greedy.py`
    - cumulative expected-emitted-token math
    - cumulative-probability clamp behavior
- Re-ran:
  - `pytest`
  - `ruff check src/specdec tests`
- Ran a fresh real-model shared-process compare on:
  - heuristic config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
  - upgraded controller config:
    - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv40_20260323.yaml`

### Main artifact
- `outputs/analysis/controller_compare/benchmark_proposal_policy_compare_20260323_022748_249484.json`

### Outcome
- Correctness and regression coverage are green after the semantics change:
  - `145 passed`
- On the maintained SmolLM2 real-model path, the upgraded controller is now more
  directly aligned with the expected-cost formulation, and it further reduces:
  - `target_model_calls`
    - `29 -> 27`
- But it also increases:
  - `draft_model_calls`
    - `41 -> 43`
- Net result on this run:
  - heuristic:
    - `~2.3651 s`
  - upgraded `best_total_score` controller:
    - `~2.3773 s`
- So the semantics fix improved controller fidelity and target-call efficiency, but
  it still does not produce a stable wall-clock win over heuristic on the current
  HF-native SmolLM2 stack.

### Updated next-step framing
- Keep this semantics fix as the new maintained controller baseline.
- Next work should focus on:
  - making target-verify savings more valuable
  - or preventing the controller from buying those savings with too many extra
    draft single-token calls
- A good next concrete branch is:
  - controller features that explicitly price draft continuation cost against
    acceptance quality
  - without jumping to a heavier learned model too early

## Session: 2026-03-23 Logit-Space Quality Signal Follow-Up

### Actions taken
- Continued on the interpretable-controller line instead of introducing a learned
  neural controller.
- Upgraded the round-level observed-quality signal inside `src/specdec/decoder.py`:
  - from additive probability residuals
  - to logit-space quality shifts applied to future acceptance priors
- Kept the existing public knob:
  - `proposal_cost_model_observed_quality_weight`
- Added / updated focused regression coverage in:
  - `tests/test_decoder_greedy.py`
    - direct logit-space shift identity
    - round-level quality-signal discount behavior under the new math
- Added a maintained config for the promising real-model point:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv40_quality_0_5_20260323.yaml`
- Ran:
  - targeted pytest set
  - full `pytest`
  - `ruff check src/specdec tests`
- Ran a real-model quality-weight sweep with:
  - `0.5`
  - `1.0`
  - `2.0`
- Saved sweep summary:
  - `outputs/analysis/quality_signal_compare_20260323/quality_weight_compare_summary.json`
- Ran a higher-repeat shared-process confirmation compare on the new `0.5` config.

### Main artifacts
- `outputs/analysis/quality_signal_compare_20260323/quality_weight_compare_summary.json`
- `outputs/analysis/quality_signal_compare_20260323/benchmark_proposal_policy_compare_20260323_024816_729585.json`

### Outcome
- The logit-space quality signal is meaningfully better behaved than the earlier
  additive residual version.
- On the maintained SmolLM2 speculative path:
  - `quality_weight = 0.5`
    - improved wall-clock over heuristic
  - `quality_weight = 1.0`
    - too aggressive and worse
  - `quality_weight = 2.0`
    - also worse
- Confirmed 7-run compare:
  - heuristic:
    - `~1.7110 s`
    - `29` target calls
    - `41` draft calls
  - logit-shift quality controller (`weight = 0.5`):
    - `~1.6807 s`
    - `27` target calls
    - `43` draft calls
- So the controller now has a new maintained speculative baseline that beats the
  heuristic baseline on wall-clock in this compare.
- Honest status:
  - target-only still remains faster:
    - `~1.5431 s`
  - therefore the project has improved the speculative controller, but has not yet
    crossed the final end-to-end wall-clock boundary versus target-only

### Updated next-step framing
- Keep the `quality_weight = 0.5` logit-shift controller as the new controller-side
  reference point.
- The next high-value question is no longer "can quality signals help at all?"
  but rather:
  - how to turn this controller-side gain into an actual win over target-only
- The most promising next branch from here is:
  - revisit runtime-side cost terms using this stronger controller baseline
  - especially whether target verify and draft append costs should be refreshed and
    retuned around the new quality-aware operating point

## Session: 2026-03-23 Quality-Aware Cost Retune

### Actions taken
- Re-probed microcosts on top of the new quality-aware controller baseline instead
  of relying on older controller-era cost inputs.
- Measured:
  - draft decode runtime
  - target verify wrapper/module breakdown for length `1`
  - target verify wrapper/module breakdown for length `2`
- Saved reprobe summary:
  - `outputs/analysis/quality_signal_reprobe_20260323/quality_signal_reprobe_summary.json`
- Main reprobe read-back:
  - draft `session_append_token_from_fork`
    - `~30.43 ms`
  - draft `session_append_tokens_from_fork` with 4 tokens
    - `~31.31 ms`
  - target verify wrapper:
    - length `1`
      - `~22.08 ms`
    - length `2`
      - `~23.06 ms`
- Used the stronger quality-aware controller as the new base config and ran a small
  joint search over:
  - `future_token_value_ms`
    - `36`
    - `38`
    - `40`
    - `42`
  - verify schedules:
    - `[18.4525, 22.4525]`
    - `[18.4525, 23.9950]`
    - `[18.4525, 25.9525]`
- Joint-search artifact:
  - `outputs/analysis/quality_aware_joint_search_20260323/benchmark_proposal_policy_joint_search_20260323_030559_515889.json`
- Promoted the best point from that grid into a maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv42_schedule3_quality_0_5_20260323.yaml`
- Ran a focused 7-run shared-process confirmation compare for that config.

### Main artifact
- `outputs/analysis/quality_aware_joint_search_20260323/benchmark_proposal_policy_compare_20260323_030807_458652.json`

### Outcome
- The quality-aware controller continues to beat heuristic after retuning.
- Confirmed compare:
  - heuristic:
    - `~1.9449 s`
    - `29` target calls
    - `41` draft calls
  - retuned quality-aware controller:
    - `~1.9246 s`
    - `27` target calls
    - `43` draft calls
- So the retuned controller buys about:
  - `20.2 ms`
    - against heuristic
- Honest status:
  - target-only is still faster:
    - `~1.8443 s`
- The reprobe and retune together sharpen the remaining diagnosis:
  - controller quality is no longer the main blocker
  - draft single-token runtime is still expensive enough that even improved target
    verify reduction does not close the full end-to-end gap

### Updated next-step framing
- Keep the retuned `fv42 + schedule3 + quality_weight 0.5` controller as the new
  maintained speculative-controller reference point.
- The next highest-value work should now move back toward runtime structure:
  - reduce draft single-token continuation count
  - or reduce its per-call cost
  - while preserving the now-better controller decisions

## 2026-03-23: rejected `after_full_accept_margin_ms` follow-up

- Prototyped an extra round-controller guardrail:
  - `proposal_cost_model_after_full_accept_margin_ms`
- Goal:
  - after a fully accepted round, avoid continuing past the currently observed
    accepted count unless the modeled continuation gain clears a minimum margin
- Initial sweep artifact:
  - `outputs/analysis/after_full_accept_margin_guardrail_20260323/after_full_accept_margin_guardrail_summary.json`
- Stronger confirmation compare:
  - `warmup_runs = 1`
  - `repeat_runs = 7`
  - artifact:
    - `outputs/analysis/after_full_accept_margin_guardrail_confirm_20260323/benchmark_proposal_policy_compare_20260323_034347_988192.json`
- Confirmation read-back:
  - heuristic:
    - `~1.9412 s`
    - `29` target calls
    - `41` draft calls
  - `margin = 1.0 ms` controller:
    - `~1.9737 s`
    - `31` target calls
    - `41` draft calls
- Outcome:
  - mean paired slowdown vs heuristic:
    - `~32.5 ms`
  - correctness stayed intact
  - but extra target verify calls dominated the saved draft work
- Decision:
  - removed this experiment from the working tree
  - did not create a maintained config for it
  - kept the previously confirmed `fv42 + schedule3 + quality_weight 0.5`
    controller as the active speculative baseline

## 2026-03-23: `after_full_accept_draft_append_ms` follow-up also looked negative

- Continued the same controller objective:
  - reduce draft single-token continuation after an `after_full_accept` round
    state
- Reused the existing round-controller knob:
  - `proposal_cost_model_after_full_accept_draft_append_ms`
- Intended semantics:
  - keep the controller fully inside the expected-cost objective
  - but charge a higher draft continuation cost only for
    `after_full_accept -> next round` transitions
- This was meant to be a softer, more principled alternative to the rejected
  `after_full_accept_margin_ms` guardrail

### Earlier coarse and narrow sweeps

- Artifacts:
  - `outputs/analysis/after_full_accept_draft_append_cost_20260323/after_full_accept_draft_append_sweep_summary.json`
  - `outputs/analysis/after_full_accept_draft_append_cost_20260323/after_full_accept_draft_append_narrow_sweep_summary.json`
- Main read-back from that earlier pass:
  - maintained baseline controller:
    - `27` target calls
    - `43` draft calls
  - a representative inflated-price point such as `29.5`:
    - `31` target calls
    - `41` draft calls
  - larger values were worse
- Caveat:
  - the narrow sweep already showed obvious timing distortion, so it was not good
    enough to serve as a final ranking source

### Additional wide sweep

- Artifact:
  - `outputs/analysis/after_full_accept_draft_append_ms_sweep_20260323/after_full_accept_draft_append_ms_sweep_20260323_035959_325429.json`
- Tried:
  - `30.43`
  - `32.0`
  - `34.0`
  - `36.0`
- Main read-back:
  - base controller in this sweep:
    - `27` target calls
    - `43` draft calls
    - `88.37%` acceptance
  - `30.43`:
    - `31` target calls
    - `41` draft calls
    - `82.93%` acceptance
  - `32.0+`:
    - `36` target calls
    - `35` draft calls
    - `82.86%` acceptance

### Additional near-base sweep

- Artifact:
  - `outputs/analysis/after_full_accept_draft_append_ms_near_base_sweep_20260323/after_full_accept_draft_append_ms_near_base_sweep_20260323_041441_467474.json`
- Tried:
  - `28.0`
  - `28.5`
  - `29.0`
  - `29.5`
- Main read-back:
  - `28.0`:
    - kept the same call counts as the base controller
    - but still ran slower in the paired sweep
  - `28.5+`:
    - again moved to `31` target calls and `41` draft calls
    - and stayed worse than the base controller

### Combined interpretation

- Raising the after-full-accept continuation price does reduce some draft work.
- But it repeatedly does so by increasing target verify frequency and lowering
  acceptance.
- That is the same structural failure mode we already saw from the rejected
  `after_full_accept_margin_ms` guardrail.
- Important measurement caveat:
  - these multi-variant sweeps had badly inflated absolute wall-clock numbers
    compared with the cleaner 3-way shared-process compare runner
  - so their absolute seconds should not replace the maintained benchmark
    baseline
  - the directional conclusion is still useful because every tested value was
    neutral-to-worse

### Decision

- Do not promote `proposal_cost_model_after_full_accept_draft_append_ms` into a
  maintained config.
- Treat scalar after-full-accept continuation inflation as another negative
  result.
- Better next-step framing:
  - stop pushing on scalar after-full-accept penalties
  - look for a more selective controller feature that only suppresses truly
    low-value continuation cases

## 2026-03-23: align `best_total_score` with observed-gap first-future-step logic

- Found a controller inconsistency in the working tree:
  - `greedy_marginal` already used the last observed proposal gap to estimate the
    first unobserved future-step acceptance
  - but `best_total_score` had still been using the unconditional future prior for
    that same first future step
- Fixed [decoder.py](d:/Code/python/Speculative%20Decoding/src/specdec/decoder.py):
  - `best_total_score` now also routes its first future-step acceptance estimate
    through the observed-gap calibration path
- Why this matters:
  - this is exactly the controller decision boundary we keep caring about when the
    live choice is effectively `stop at 1` vs `continue to 2`
  - so even if the macro benchmark win is small, this makes the controller logic
    internally more consistent and better aligned with the calibration artifact
- Validation:
  - `C:\Users\1\.conda\envs\specdec\python.exe -m pytest tests/test_decoder_greedy.py tests/test_config_loader.py tests/test_benchmarking.py`
  - `97 passed`
  - `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
- Real-model follow-up compares:
  - artifacts:
    - `outputs/analysis/best_total_observed_gap_followup_20260323/benchmark_proposal_policy_compare_20260323_042146_287608.json`
    - `outputs/analysis/best_total_observed_gap_followup_20260323/benchmark_proposal_policy_compare_20260323_043200_341510.json`
  - read-back:
    - both compares kept the same macro controller structure:
      - `27` target calls
      - `43` draft calls
    - both compares also kept the controller ahead of heuristic
  - paired delta:
    - observed controller win vs heuristic:
      - about `20 - 27 ms` mean across the two 7-run confirms
    - correctness stayed intact
- Honest interpretation:
  - this fix did not obviously change the maintained prompt-level macro call counts
  - but it preserves the controller's heuristic lead while removing a modeling
    inconsistency

## 2026-03-23: learned total-length round-level controller

### Actions taken

- Upgraded the learned round controller from:
  - a binary `k` vs `k + 1` continue / stop classifier
  - to a true round-level `total_length` selector
- Expanded the feature set with more direct acceptance / quality signals:
  - observed cumulative acceptance summaries
  - observed marginal acceptance summaries
  - `quality_adjustment`
  - candidate verify cost
  - candidate expected emitted tokens
  - candidate baseline score and gain-vs-stop
- Added a new artifact prediction mode:
  - `candidate_utility_ms`
- Added candidate-level dataset construction and fitting:
  - one row per `(decision_id, candidate_total_length)`
- Wired decoder runtime to:
  - enumerate round candidates
  - score each candidate with the learned artifact
  - select the best `total_length` across the whole round
- Preserved backward compatibility:
  - existing `learned_binary` mode still works

### Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `159 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

### Real-model outputs

- Config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_mlp_20260323.yaml`
- Research note:
  - `.codex/research/learned_total_length_round_controller_20260323.md`
- Output summary:
  - `outputs/analysis/learned_round_controller_total_length_20260323/learned_total_length_real_model_summary.json`

### Result

- Heuristic controller:
  - `1.4961 s`
  - `42.79 tok/s`
  - `29` target calls
  - `41` draft calls
- Learned total-length controller:
  - `1.4515 s`
  - `44.10 tok/s`
  - `36` target calls
  - `35` draft calls

### Interpretation

- This completed the requested modeling upgrade:
  - acceptance / quality signals are now directly encoded into learned features
  - runtime is now selecting among full-round candidate lengths
- On the maintained SmolLM2 path, the learned controller found a slightly faster
  operating point than the heuristic baseline.
- The speedup currently comes from reducing draft continuation more aggressively.
- The remaining limitation is still important:
  - target verify frequency increased rather than decreased
  - so this is a real controller upgrade, but not yet the final answer to
    reducing target-side runtime

## 2026-03-23: round-controller retrospective continuation document

### Actions taken

- Wrote a new continuation retrospective:
  - `.codex/research/development_retrospective_20260323_round_controller_learning.md`
- Added a task-specific documentation plan:
  - `.codex/plans/development_retrospective_20260323_round_controller_doc_plan.md`

### Scope of the new document

- explains how the project moved from:
  - heuristic proposal policy
  - to calibrated round controller
  - to learned binary controller
  - to learned total-length round controller
- summarizes:
  - what was built
  - how each stage was implemented
  - which bugs were fixed
  - which conclusions are now stable
  - which performance questions are still open

### Outcome

- The retrospective chain now has a dedicated document for the 2026-03-22 /
  2026-03-23 controller-learning phase.
- Later study should be easier because the controller line is now separated from:
  - the earlier correctness recovery phase
  - the earlier runtime deep-dive phase

## 2026-03-23: prompt-set dual correctness reporting

### Actions taken

- Finished the previously half-complete benchmark correctness refactor.
- Upgraded prompt-set compare correctness from a single flattened result to a
  dual-reference report:
  - `exact_full_forward`
  - `incremental_cached`
- Kept the primary-reference alias fields for compatibility with existing JSON
  consumers.
- Updated the prompt-set compare CLI table so both reference kernels are shown.
- Extended regression coverage in:
  - `tests/test_benchmarking.py`

### Files touched

- `src/specdec/benchmarking.py`
- `src/specdec/cli.py`
- `src/specdec/schemas.py`
- `tests/test_benchmarking.py`
- `.codex/research/findings.md`

### Validation

- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_benchmarking.py tests/test_cli.py -q`
  - `28 passed`
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m ruff check src/specdec tests`
  - passed
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest -q`
  - `162 passed`

### Outcome

- We can now read benchmark correctness in a semantically clean way:
  - top-level correctness answers: “does it match the configured primary
    reference kernel?”
  - nested correctness answers: “how does it compare against each kernel?”
- This does not fix the speculative mismatch itself, but it removes an important
  source of ambiguity before deeper runtime or correctness work continues.

## 2026-03-23: dual-correctness follow-up and live-drift deep dive

### Actions taken

- Re-ran the real-model prompt-set compare after landing dual-reference
  correctness reporting.
- Produced a new artifact with both:
  - `exact_full_forward`
  - `incremental_cached`
  correctness summaries.
- Ran a direct target-only `exact` vs `incremental` prompt-by-prompt comparison
  on the same 10 prompts.
- Deepened the cleanest live-drift case (`prompt_9`) by wrapping
  `_prepare_target_cached_batched_round(...)` and comparing:
  - live cached-batched verify
  - fresh recomputation from the same prefix
- Tried two repair spikes:
  - fork-first verification session on rewindable cached-batched greedy target
  - refresh target session from prefix before verify

### Key artifacts

- dual-correctness compare:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_dual_correctness/benchmark_proposal_policy_prompt_set_compare_20260323_093811_651432.json`

### Main conclusions

- The proposal-policy wall-clock ranking stayed stable:
  - `gain_vs_stop`
  - `runtime_aligned`
  - `heuristic`
- The new dual correctness report clarified that:
  - all three speculative variants still match `exact_full_forward` on only
    `6 / 10` prompts
  - but they match `incremental_cached` on only `3 / 10` or `4 / 10` prompts
- `prompt_9` remains the cleanest live-drift target because:
  - target-only `exact` and `incremental` agree there
  - speculative mismatches both
- The `prompt_9` deep-dive showed:
  - the first live/fresh divergence appears exactly at round `12`
  - earlier rounds remain aligned
  - this points to a late cache-state corruption event, not a prompt-prefix bug
- The fork-first verification-session spike did not help and was reverted.
- The refresh-from-prefix experiment is promising but incomplete:
  - it repaired `prompt_6` and `prompt_9`
  - it did not repair `prompt_3` or `prompt_10`

### Validation

- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_decoder_greedy.py -q`
  - `43 passed`
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m ruff check src/specdec tests`
  - passed

### Outcome

- No repository code change was kept from the repair spikes in this pass.
- The durable output of this iteration is a sharper diagnosis:
  - the mismatch set should now be split into:
    - target-only reference divergence
    - live cached-state corruption
    - fresh cached-batched verify mismatch

## 2026-03-23: selective refresh spike and rollback

### Actions taken

- Implemented a narrower live-drift repair spike in `src/specdec/decoder.py`:
  - refresh target verification session from prefix only when:
    - deterministic greedy cached-batched verify is active
    - target session supports rewind
    - `deferred_target_token_id is not None`
- Verified that for a refresh to matter, the refreshed verification session must
  also be allowed to replace the maintained live target session after verify.
- Ran:
  - targeted real-model spot checks on `prompt_3`, `prompt_6`, `prompt_9`,
    `prompt_10`
  - a real-model prompt-set compare with the same 10-prompt file

### Key artifact

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_selective_refresh/benchmark_proposal_policy_prompt_set_compare_20260323_100940_165894.json`

### Outcome

- The spike did repair some cases:
  - `prompt_6`
  - `prompt_9`
- But it did not repair:
  - `prompt_3`
  - `prompt_10`
- Worse, it introduced new exact-baseline regressions on:
  - `prompt_1`
  - `prompt_7`
- It also pushed target work too high:
  - aggregate speculative target calls rose to around target-only levels or above
  - wall-clock remained clearly worse than target-only

### Decision

- Reverted the selective-refresh spike from code.
- Kept only the documentation of the result.

### Validation after rollback

- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_decoder_greedy.py -q`
  - `43 passed`
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m ruff check src/specdec tests`
  - passed

## 2026-03-23: narrow extra-row live refresh follow-up

### Actions taken

- Re-probed the clean live-drift prompts more precisely and split the signal into:
  - live pre-round logits vs fresh full-prefix logits
  - fresh batched extra-row logits vs fresh full-prefix logits
  - live extra-row logits vs fresh batched extra-row logits
- Confirmed on `prompt_9` that:
  - fresh batched and fresh full still agreed on the extra-row top-1
  - but live cached state drifted away from both
- Confirmed on `prompt_6` that the same failure mode exists, but with a slightly
  larger live extra-row gap:
  - `0.125`
- Spiked and rejected one more root-cause-ish idea:
  - always pass explicit `cache_position` on the dynamic HF path
  - this did not change the observed drift pattern
- Landed a narrow code-path repair in:
  - `src/specdec/decoder.py`
  - helper:
    - `_maybe_refresh_live_target_extra_logits(...)`
- Added focused unit tests in:
  - `tests/test_decoder_greedy.py`

### Final trigger rule kept in code

- only on the maintained HF greedy cached-batched path
- only when there is a deferred target token
- only for the extra-token logits row
- only when:
  - live extra-row gap is `<= 0.125`
  - fresh batched and fresh full references agree on the top-1
  - live disagrees with that shared top-1

### Validation

- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_decoder_greedy.py -q`
  - `45 passed`
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest -q`
  - `164 passed`
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m ruff check src/specdec tests`
  - passed

### Real-model result

- Artifact:
  - `outputs/analysis/live_target_extra_refresh_followup_20260323/live_target_extra_refresh_followup_summary.json`
- Exact prompt-set correctness improved:
  - `6 / 10 -> 8 / 10`
- Repaired:
  - `prompt_6`
  - `prompt_9`
- Remaining mismatches:
  - `prompt_3`
  - `prompt_10`
- Refresh events on the 10-prompt file:
  - `2`
- Total prompt-set wall-clock in the follow-up script:
  - exact:
    - `17.339 s`
  - speculative:
    - `20.284 s`

### Outcome

- This is the first refresh-style repair that improved exact correctness without
  reintroducing the earlier broad regression pattern.
- It is still intentionally narrow:
  - it only addresses the live extra-token drift bucket
  - it does not fix:
    - correction-row live drift on `prompt_3`
    - fresh cached-batched verify mismatch on `prompt_10`

## 2026-03-23: compiled/static large prompt-set benchmark and analysis

### Actions taken

- Added a larger compiled/static evaluation prompt file:
  - `.codex/prompts/compiled_static_eval_prompts_20260323_large.txt`
- Re-ran the maintained compiled/static prompt-set compare on:
  - heuristic
  - `quality_aware_best_total`
- Wrote a dedicated analysis note:
  - `.codex/research/compiled_static_large_prompt_set_analysis_20260323.md`

### Artifact

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_large_compiled_static/benchmark_proposal_policy_prompt_set_compare_20260323_112916_291472.json`

### Main read-back

- target-only:
  - `1.724624 s`
- compiled/static heuristic:
  - `1.966655 s`
  - exact correctness:
    - `17 / 24`
- compiled/static `quality_aware_best_total`:
  - `1.958420 s`
  - exact correctness:
    - `14 / 24`

### Main interpretation

- The controller still beats compiled/static heuristic, but only very narrowly:
  - about `8.23 ms`
- Target-only still dominates the larger prompt set:
  - it wins `21 / 24` prompts
- Prompt-level shape is now clearer:
  - controller faster on `11 / 24`
  - controller slower on `13 / 24`
  - median prompt-level delta is slightly positive for the controller
- The larger set strengthens the runtime diagnosis:
  - prompt length is not the main issue
  - the main issue is still decode-side decision quality and draft continuation
    cost

## 2026-03-23: decision-level action selector implementation

### Actions taken

- Completed the planned refactor from learned total-length regression to a true
  decision-level action selector.
- Kept the existing grouped candidate dataset shape and changed the new training
  path to:
  - score candidate actions inside each decision
  - train with grouped cross-entropy against the oracle total-length label
- Added a new learned-controller artifact mode:
  - `prediction_mode = "candidate_action_logit"`
- Extended artifact/runtime APIs so both old and new learned total-length
  artifacts share one inference path:
  - `score_total_length_candidate(...)`
  - `select_total_length_candidate(...)`
- Updated decoder runtime so:
  - `learned_total_length` accepts both
    `candidate_utility_ms` and `candidate_action_logit`
  - round-level selection and round-start `target_only` gating both route
    through the shared candidate-selection API
- Added one important semantic fix:
  - `proposal_cost_model_margin_ms` now only applies to
    `candidate_utility_ms` artifacts
  - it is bypassed for `candidate_action_logit` artifacts because selector
    logits are preference scores, not millisecond-valued gains
- Added CLI / benchmarking surface for:
  - `total_length_training_style`
  - current public default on the fit entrypoint:
    - `action_selector`

### Validation

- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m py_compile src/specdec/learned_controller.py src/specdec/decoder.py src/specdec/benchmarking.py src/specdec/cli.py tests/test_learned_controller.py tests/test_decoder_greedy.py tests/test_benchmarking.py`
  - passed
- `C:\\Users\\1\\.conda\\envs\\specdec\\python.exe -m pytest tests/test_learned_controller.py tests/test_decoder_greedy.py tests/test_benchmarking.py tests/test_config_loader.py -q`
  - `124 passed`

### Outcome

- The learned round controller is now aligned with the actual runtime control
  problem:
  - pick one action from the round's discrete candidate set
  - rather than regress each candidate independently and take the max later
- Backward compatibility was preserved, so existing
  `candidate_utility_ms` artifacts remain usable while we start training and
  evaluating the new selector artifacts.
- A real-model smoke fit / compare still remains to be run on top of this code
  path.

## 2026-03-23: real-model action-selector smoke

### Actions taken

- Trained a new real-model learned total-length selector on the maintained
  SmolLM2 line with:
  - `target_mode = runtime_aligned`
  - `training_style = action_selector`
  - `model_type = mlp`
  - training prompt file:
    - `.codex/prompts/learned_round_controller_train_prompts_20260323_large.txt`
- New artifact:
  - `outputs/analysis/learned_round_controller_action_selector_20260323/learned_round_controller_artifact_20260323_185256_070225.json`
- New config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_round_start_gate_20260323.yaml`
- Ran a held-out 24-prompt shared-process compare against:
  - gap-heuristic baseline
  - maintained `best_total_quality` round controller
  - old runtime-aligned learned regressor

### Training read-back

- `validation_selection_accuracy = 0.710526`
- `validation_policy_gain_ms = 0.631156`
- `validation_regret_ms = 7.045379`
- artifact mode:
  - `prediction_mode = candidate_action_logit`

### Compare artifacts

- first smoke:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_action_selector_smoke/benchmark_proposal_policy_prompt_set_compare_20260323_190231_026798.json`
- richer compare with maintained `best_total_quality`:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_action_selector_with_best_total/benchmark_proposal_policy_prompt_set_compare_20260323_191219_535983.json`

### Aggregate read-back from the richer compare

- `target_only = 1.7182 s`
- `runtime_aligned_action_selector = 1.9450 s`
- `best_total_quality = 1.9534 s`
- `heuristic = 1.9703 s`
- `runtime_aligned_regressor = 1.9894 s`

### Aggregate call pattern

- action selector:
  - `41` target calls
  - `44` draft calls
  - `74.89%` acceptance
- best_total_quality:
  - `40` target calls
  - `49` draft calls
  - `68.85%` acceptance
- old regressor:
  - `44` target calls
  - `44` draft calls
  - `73.24%` acceptance

### Correctness read-back

- exact-full-forward prompt matches on the 24-prompt smoke set:
  - heuristic:
    - `17 / 24`
  - best_total_quality:
    - `14 / 24`
  - old regressor:
    - `15 / 24`
  - action selector:
    - `15 / 24`
- So the selector improved runtime position, but did not materially improve the
  broader maintained-path correctness picture.

### Outcome

- The action selector is a real improvement over the old learned regressor.
- It also slightly beat the maintained `best_total_quality` controller on this
  held-out smoke compare.
- But the central open problem remains unchanged:
  - even the improved selector is still clearly slower than `target_only`

## 2026-03-23: wall-clock-aligned learned-controller objective

### Actions taken

- Added a new learned total-length target mode:
  - `wall_clock_aligned`
- Extended learned total-length examples to store:
  - `candidate_realized_target_only_baseline_ms`
  - `candidate_realized_wall_clock_runtime_ms`
  - `candidate_realized_wall_clock_gain_vs_target_only_ms`
- Updated total-length fitting so the new target mode is valid in both:
  - regression
  - action-selector
  training paths
- Updated dataset/objective reporting so this mode is explicit:
  - `objective_type = total_length_wall_clock_aligned`
- Updated the fit pipeline in `benchmarking.py` so that when
  `total_length_target_mode = wall_clock_aligned`:
  - target-only generations are measured on the same fit prompt set
  - aggregate per-token target-only step cost is estimated
  - that estimate is injected into the collection decode config as
    `proposal_cost_model_target_only_step_ms`
  - the measurement is written into the fit payload for later audit
- Updated CLI help text for the new target mode.
- Added focused regression coverage in:
  - `tests/test_learned_controller.py`
  - `tests/test_benchmarking.py`

### Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest tests/test_learned_controller.py tests/test_benchmarking.py -q`
  - `36 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed
- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `175 passed`

### Outcome

- The learned-controller training objective can now be aligned to an actual
  target-only wall-clock baseline rather than only a
  `future_token_value_ms` proxy.
- This does not yet prove a wall-clock win on real-model compare runs.
- It does remove an important modeling gap before the next controller-training
  iteration, which should now compare:
  - `runtime_aligned`
  - `wall_clock_aligned`
  on the same prompt-set benchmark.

## 2026-03-23: wall-clock-aligned action-selector real-model compare

### Actions taken

- Trained a maintained real-model learned total-length action selector with:
  - `target_mode = wall_clock_aligned`
  - `training_style = action_selector`
- Measured target-only cost on the fit prompt set and carried the resulting:
  - `proposal_cost_model_target_only_step_ms = 34.642247`
  into a new maintained runtime config.
- Ran a held-out 24-prompt compare against:
  - `heuristic`
  - `runtime_aligned_action_selector`
  - `wall_clock_aligned_action_selector`
  - `best_total_quality`

### Key artifacts

- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323/learned_round_controller_fit_20260323_211410_230811.json`
- learned artifact:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_20260323/learned_round_controller_artifact_20260323_211410_230811.json`
- maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_wall_clock_aligned_large_train_round_start_gate_20260323.yaml`
- compare report:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_212949_356853.json`

### Outcome

- The fit looked strong on selection accuracy:
  - `0.873494`
- But the decision-level gain metric collapsed:
  - `validation_policy_gain_ms = 0.0`
- Real-model compare confirmed the same pattern:
  - runtime-aligned action selector:
    - `3.4325 s`
    - `41` target calls
    - `44` draft calls
  - wall-clock-aligned action selector:
    - `3.4515 s`
    - `46` target calls
    - `37` draft calls
- Interpretation:
  - the new objective produced a more conservative selector
  - it successfully reduced draft continuation
  - but that extra conservatism increased target verify frequency enough to erase
    the runtime benefit
- Current standing:
  - `runtime_aligned_action_selector` remains the stronger learned controller on
    the maintained prompt-set benchmark
  - both are still clearly slower than `target_only`

## 2026-03-24: cost-sensitive action-selector follow-up

### Actions taken

- Added a new total-length training style:
  - `action_selector_cost_sensitive`
- Implemented a direct expected-regret decision loss while preserving:
  - the same runtime artifact shape
  - the same decoder/runtime integration
- Added and validated test coverage for the new training style.
- Trained and benchmarked two real-model variants:
  - `wall_clock_aligned + action_selector_cost_sensitive`
  - `runtime_aligned + action_selector_cost_sensitive`

### Key artifacts

- wall-clock cost-sensitive fit:
  - `outputs/analysis/learned_round_controller_action_selector_wall_clock_cost_sensitive_20260323/learned_round_controller_fit_20260323_233132_983906.json`
- wall-clock cost-sensitive compare:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_wall_clock_cost_sensitive_action_selector/benchmark_proposal_policy_prompt_set_compare_20260323_234757_499723.json`
- runtime-aligned cost-sensitive fit:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_cost_sensitive_20260323/learned_round_controller_fit_20260323_235451_617007.json`
- runtime-aligned cost-sensitive compare:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260323_runtime_aligned_cost_sensitive_action_selector/benchmark_proposal_policy_prompt_set_compare_20260324_000753_011667.json`

### Outcome

- Both cost-sensitive variants failed in the same broad way:
  - they became too conservative
  - they raised target verify frequency too much
  - they lost clearly to the maintained baselines
- Worst case:
  - `wall_clock_aligned + action_selector_cost_sensitive`
  - `64` target calls
  - `64` draft calls
  - `3.719 s`
- `runtime_aligned + action_selector_cost_sensitive` also lost badly:
  - `57` target calls
  - `53` draft calls
  - `3.077 s`
- Stable lesson:
  - pure expected-regret is not enough
  - the next controller iteration should be hybrid rather than replacing grouped
    cross-entropy outright

## 2026-03-24: hybrid action-selector follow-up

### Actions taken

- Added a new learned total-length training style:
  - `action_selector_hybrid`
- Implemented:
  - `cross_entropy + selector_regret_weight * expected_regret`
- Threaded the new weight parameter through:
  - `src/specdec/learned_controller.py`
  - `src/specdec/benchmarking.py`
  - `src/specdec/cli.py`
- Added regression coverage in:
  - `tests/test_learned_controller.py`
  - `tests/test_benchmarking.py`
- Trained and benchmarked one maintained real-model variant:
  - `runtime_aligned + action_selector_hybrid(weight=0.05)`

### Validation

- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest tests/test_learned_controller.py tests/test_benchmarking.py -q`
  - `40 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m pytest -q`
  - `179 passed`
- `C:\Users\1\.conda\envs\specdec\python.exe -m ruff check src/specdec tests`
  - passed

### Key artifacts

- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_fit_20260324_004455_842194.json`
- learned artifact:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_artifact_20260324_004455_842194.json`
- maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_hybrid_regret_0_05_large_train_round_start_gate_20260324.yaml`
- compare report:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_runtime_aligned_hybrid_0_05/benchmark_proposal_policy_prompt_set_compare_20260324_010451_520871.json`
- detailed write-up:
  - `.codex/research/hybrid_action_selector_followup_20260324.md`

### Outcome

- Fit summary looked "perfect" but non-useful:
  - `validation_selection_accuracy = 1.0`
  - `validation_policy_gain_ms = 0.0`
- Real-model compare showed no material improvement:
  - `runtime_aligned_action_selector = 3.069 s`
  - `runtime_aligned_action_selector_hybrid_0_05 = 3.070 s`
  - `heuristic = 3.078 s`
- The hybrid controller traded:
  - fewer draft calls
    - `44 -> 37`
  - for more target calls
    - `41 -> 46`
- Correctness also regressed:
  - `15 / 24 -> 13 / 24`

### Most important diagnosis

- The runtime-aligned binary action dataset is extremely imbalanced:
  - `best_total_length_histogram = {1: 1328, 2: 3}`
- Because almost every decision is labeled stop / target-only, the hybrid loss
  still collapses toward the conservative policy.
- Next higher-value follow-up:
  - fix label imbalance / action richness first
  - not just sweep `selector_regret_weight`

## 2026-03-24: hybrid action-selector rerun on current workspace

### Actions taken

- Re-ran the maintained `runtime_aligned + action_selector_hybrid(weight=0.05)`
  fit from the clean current workspace.
- Updated the maintained hybrid config to point at the rerun artifact:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_hybrid_regret_0_05_large_train_round_start_gate_20260324.yaml`
- Re-ran the shared-process prompt-set compare against:
  - heuristic
  - maintained `runtime_aligned_action_selector`
  - `best_total_quality`
  - hybrid `weight=0.05`
- Ran one additional fit-only lightweight sweep:
  - `selector_regret_weight = 0.01`

### Key artifacts

- rerun fit:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_20260324/learned_round_controller_fit_20260324_004646_323555.json`
- rerun compare:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_runtime_aligned_hybrid/benchmark_proposal_policy_prompt_set_compare_20260324_011559_602649.json`
- lightweight sweep fit:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_hybrid_weight001_20260324/learned_round_controller_fit_20260324_005501_606362.json`

### Outcome

- The rerun preserved the same ranking:
  - `target_only = 1.923 s`
  - `runtime_aligned_action_selector = 2.395 s`
  - `runtime_aligned_action_selector_hybrid_0_05 = 2.401 s`
  - `best_total_quality = 2.431 s`
  - `heuristic = 2.458 s`
- Hybrid still traded:
  - fewer draft calls:
    - `44 -> 37`
  - for more target calls:
    - `41 -> 46`
- Correctness still regressed for hybrid:
  - `15 / 24 -> 13 / 24`
- The `0.01` fit-only sweep became even more conservative:
  - `validation_policy_gain_ms = 0.0`
  - `validation_regret_ms = 0.011591`

### Stable conclusion

- The earlier hybrid negative result reproduced on the current workspace.
- Small regret-weight sweeps are lower value than fixing the stop-dominated
  supervision distribution.

## 2026-03-24: no round-start target-only gate follow-up

### Actions taken

- Created a maintained learned-selector config with:
  - `proposal_cost_model_round_start_target_only_gate = false`
- Refit the maintained `runtime_aligned + action_selector` controller on the
  large training prompt set.
- Ran a shared-process prompt-set compare against:
  - heuristic
  - maintained gate-on learned selector
  - `best_total_quality`
  - new no-target-only-gate selector

### Key artifacts

- maintained config:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_learned_total_length_action_selector_runtime_aligned_large_train_no_round_start_gate_20260324.yaml`
- fit report:
  - `outputs/analysis/learned_round_controller_action_selector_runtime_aligned_no_round_start_gate_20260324/learned_round_controller_fit_20260324_013159_246927.json`
- compare report:
  - `outputs/analysis/proposal_policy_prompt_set_compare_20260324_no_round_start_target_only_gate/benchmark_proposal_policy_prompt_set_compare_20260324_014922_148542.json`
- detailed write-up:
  - `.codex/research/no_round_start_target_only_gate_followup_20260324.md`

### Outcome

- The no-gate learned selector is now the best maintained speculative variant:
  - `runtime_aligned_action_selector_no_target_only_gate = 1.964 s`
  - `runtime_aligned_action_selector_gate_on = 2.017 s`
  - `best_total_quality = 2.018 s`
  - `heuristic = 2.025 s`
- It also improved the call pattern:
  - gate-on:
    - `39` target calls
    - `47` draft calls
  - no-gate:
    - `37` target calls
    - `48` draft calls
- Correctness also improved slightly:
  - `15 / 24 -> 16 / 24`

### Most important diagnosis

- The useful intervention was not removing `target_only` from the main selector
  candidate list.
- The useful intervention was removing the extra round-start abstain path created
  by `proposal_cost_model_round_start_target_only_gate`.
- The resulting no-gate training set is nearly balanced:
  - `best_total_length_histogram = {1: 669, 2: 662}`

### Stable conclusion

- The no-round-start-target-only-gate selector should be the new maintained
  learned baseline for subsequent optimization.
