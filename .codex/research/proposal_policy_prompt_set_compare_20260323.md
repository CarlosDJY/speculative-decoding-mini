# Proposal-Policy Prompt-Set Compare 2026-03-23

## Why This Iteration

The previous wall-clock-aligned controller work had one important limitation:
the real-model compare was still anchored on a single prompt. That was useful
for high-signal A/B checking, but not strong enough to claim that one controller
was better in aggregate across a broader prompt mix.

This iteration extends the compare path from:

- one prompt
- one heuristic baseline
- one learned controller

to:

- one shared prompt set
- one heuristic baseline
- multiple controller variants
- one interleaved shared-process measurement run

The goal was to answer a more practical question:

- across a small but non-trivial prompt set, which proposal policy is actually
  best on wall-clock?

## Code Changes

### 1. New prompt-set compare runner

Added:

- `benchmark_transformers_proposal_policy_prompt_set_compare_configs(...)`

in:

- `src/specdec/benchmarking.py`

This runner:

- loads draft and target models once
- reuses them across all prompts and variants
- runs target-only plus all speculative variants in interleaved cycles
- stores both aggregate and prompt-level metrics
- keeps the comparison inside one process to reduce measurement noise from
  repeated reloads

### 2. New CLI entrypoint

Added:

- `benchmark-proposal-policy-prompt-set-compare-config`

in:

- `src/specdec/cli.py`

The CLI accepts:

- one heuristic YAML config
- one or more controller configs
- an external prompt file
- optional variant names
- warmup and repeat counts

### 3. New payload helpers

Added support for:

- prompt-set correctness aggregation
- prompt-set variant validation
- proposal-policy config validation without requiring prompt equality between
  YAML files

This keeps the prompt source external to the YAML configs while preserving the
other cross-variant safety checks.

### 4. Regression coverage

Added unit coverage in:

- `tests/test_benchmarking.py`

The new test checks that the prompt-set compare runner builds:

- aggregate payload
- per-prompt payload
- ranking output
- correctness aggregation
- effect-vs-heuristic payloads

## Real-Model Setup

Artifact:

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323/benchmark_proposal_policy_prompt_set_compare_20260323_081004_437876.json`

Prompt source:

- `.codex/prompts/learned_round_controller_train_prompts_20260323.txt`

Model/runtime setup:

- draft:
  - `HuggingFaceTB/SmolLM2-135M`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
- runtime:
  - HF-native `transformers`
- verify path:
  - `cached_batched`
- sampling:
  - `greedy`

Measurement setup:

- prompt count:
  - `10`
- warmup runs:
  - `1`
- repeat runs:
  - `3`
- measurement style:
  - `single_process_shared_models_interleaved_proposal_policy_prompt_set_compare`

Compared variants:

- `heuristic`
- `gain_vs_stop`
- `runtime_aligned`

## Aggregate Result

Target-only aggregate:

- wall time:
  - `2.114285 s`
- tokens/s:
  - `30.303984`
- target calls:
  - `64`

Speculative aggregate:

- `heuristic`
  - wall time:
    - `2.240310 s`
  - tokens/s:
    - `28.949465`
  - target calls:
    - `32`
  - draft calls:
    - `49`
  - acceptance:
    - `0.696578`
- `gain_vs_stop`
  - wall time:
    - `1.886922 s`
  - tokens/s:
    - `34.166126`
  - target calls:
    - `36`
  - draft calls:
    - `40`
  - acceptance:
    - `0.761072`
- `runtime_aligned`
  - wall time:
    - `1.999802 s`
  - tokens/s:
    - `32.323636`
  - target calls:
    - `33`
  - draft calls:
    - `44`
  - acceptance:
    - `0.731712`

Aggregate ranking by wall-clock:

1. `gain_vs_stop`
2. `runtime_aligned`
3. `heuristic`

Best variant payload:

- variant:
  - `gain_vs_stop`
- wall time saved vs heuristic:
  - `0.353387 s`
- tokens/s ratio vs heuristic:
  - `1.180199`

## Comparison Against Target-Only

Relative to target-only:

- `heuristic`
  - speedup:
    - `0.943747x`
  - slower than target-only
- `gain_vs_stop`
  - speedup:
    - `1.120494x`
  - faster than target-only
- `runtime_aligned`
  - speedup:
    - `1.057247x`
  - also faster than target-only

This is the first multi-prompt aggregate in this repository where speculative
decoding is not just reducing target calls, but is also beating target-only in
aggregate wall-clock on the maintained HF-native SmolLM2 path.

That said, this claim must be read together with the correctness caveat below.

## Prompt-Level Read-Back

Prompt-level winner counts:

- `gain_vs_stop`
  - won `8 / 10` prompts
- `runtime_aligned`
  - won `2 / 10` prompts

Prompts won by `runtime_aligned`:

- `prompt_1`
  - `Speculative decoding is`
- `prompt_5`
  - `The capital of France is`

Prompts won by `gain_vs_stop`:

- `prompt_2`
  - `The history of machine learning shows that`
- `prompt_3`
  - `In a production Python service, the most important reliability practice is`
- `prompt_4`
  - `When designing a runtime system, one useful mental model is`
- `prompt_6`
  - `A concise explanation of gradient descent is`
- `prompt_7`
  - `To optimize GPU inference, engineers often need to`
- `prompt_8`
  - `The main tradeoff in caching is`
- `prompt_9`
  - `An effective software engineering workflow usually includes`
- `prompt_10`
  - `In natural language processing, tokenization matters because`

How often each speculative variant beat target-only at the prompt level:

- `heuristic`
  - `2 / 10`
- `gain_vs_stop`
  - `9 / 10`
- `runtime_aligned`
  - `8 / 10`

## Why `gain_vs_stop` Wins Aggregate Wall-Clock

The important point is that the fastest policy is not the one with the fewest
target calls.

Relative to the heuristic baseline:

- `gain_vs_stop`
  - uses `4` more target calls
  - uses `9` fewer draft calls
  - raises acceptance by about `0.0645`
  - saves about `0.3534 s`
- `runtime_aligned`
  - uses `1` more target call
  - uses `5` fewer draft calls
  - raises acceptance by about `0.0351`
  - saves about `0.2405 s`

That is highly consistent with what the earlier profiling work already showed:

- on this HF-native path, draft-side continuation is still expensive
- reducing draft single-token continuation can be more valuable than reducing
  target verify count

So the current prompt-set result should be read as:

- `gain_vs_stop` is more willing to verify a bit earlier
- that increases target-call count
- but it avoids enough costly draft continuation to win overall wall-clock

This also explains why the earlier single-prompt result and the new aggregate
result are not contradictory:

- `runtime_aligned` did win on the original prompt
- but across the broader prompt set, `gain_vs_stop` wins much more often

## Correctness Caveat

The prompt-set compare also surfaced a real issue:

- all three speculative variants matched target-only on only `6 / 10` prompts

Aggregate correctness payload:

- prompt count:
  - `10`
- matching token-id prompts:
  - `6`
- matching generated-text prompts:
  - `6`
- matching full-text prompts:
  - `6`

Mismatch prompts:

- `prompt_3`
  - `In a production Python service, the most important reliability practice is`
- `prompt_6`
  - `A concise explanation of gradient descent is`
- `prompt_9`
  - `An effective software engineering workflow usually includes`
- `prompt_10`
  - `In natural language processing, tokenization matters because`

Important structural observation:

- the same four prompts mismatch for:
  - `heuristic`
  - `gain_vs_stop`
  - `runtime_aligned`

That strongly suggests this is not a controller-specific problem. The likely
issue is somewhere in the maintained greedy speculative path or in how the
target-only exact/full-forward reference is being compared on this broader
prompt mix.

So the current wall-clock win is meaningful as a runtime signal, but it should
not yet be treated as a final "speculative path is fully solved" result.

## Interpretation

This iteration changed the state of the project in three important ways:

1. We now have a prompt-set compare runner that is much closer to how we should
   judge proposal-policy changes in practice.
2. The best aggregate controller on this measured prompt set is currently
   `gain_vs_stop`, not `runtime_aligned`.
3. The broader prompt set exposed a correctness gap that had not been visible in
   the earlier single-prompt A/B checks.

The second and third points are both valuable:

- the controller ranking is now more trustworthy
- and the benchmark is now strong enough to catch a correctness issue

## Recommended Next Step

The next best move is not to rerun the whole expensive compare again immediately.
Instead:

1. inspect the four mismatching prompts on the maintained greedy path
2. determine whether the divergence is:
   - a decoder correctness bug
   - a reference-comparison issue
   - or a prompt-dependent runtime / caching edge case
3. only after that, continue refining the learned controller targets

If the correctness gap is resolved, this prompt-set runner becomes the right
main benchmark for future controller work.
