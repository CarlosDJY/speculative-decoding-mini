# Compiled/Static Large Prompt-Set Analysis (2026-03-23)

## Goal

Re-evaluate the maintained compiled/static SmolLM2 path on a larger prompt set
and use the broader result to identify the most promising optimization
directions.

The immediate motivation was:

- the earlier 10-prompt compare was small enough that a few prompts could distort
  the picture
- the controller win on that small set was real but still narrow
- we wanted a larger-sample answer before deciding what to optimize next

## Setup

### Prompt set

New prompt file:

- `.codex/prompts/compiled_static_eval_prompts_20260323_large.txt`

Size:

- `24` prompts

Design intent:

- preserve the same short natural-language completion style as the earlier
  prompt-set runner
- include both technical and non-technical prompts
- keep prompt prefixes moderately short so the benchmark still reflects decode
  behavior more than long-prefill behavior

### Compared configs

- heuristic:
  - `.codex/configs/smollm2_static_draft_cudagraphs_heuristic_gap_1_0.yaml`
- controller:
  - `.codex/configs/smollm2_static_draft_cudagraphs_round_controller_best_total_fv42_schedule3_quality_0_5_20260323.yaml`

Shared runtime/model line:

- draft:
  - `HuggingFaceTB/SmolLM2-135M`
  - `static cache + cudagraphs`
- target:
  - `HuggingFaceTB/SmolLM2-1.7B`
  - `dynamic cache`
- decode:
  - `gamma = 2`
  - `target_verify_mode = cached_batched`
- sampling:
  - greedy

Benchmark settings:

- `warmup_runs = 1`
- `repeat_runs = 3`
- `local_files_only = true`

### Artifact

- `outputs/analysis/proposal_policy_prompt_set_compare_20260323_large_compiled_static/benchmark_proposal_policy_prompt_set_compare_20260323_112916_291472.json`

## Aggregate Results

### Target-only baseline

- wall time:
  - `1.724624 s`
- throughput:
  - about `37.34 tok/s`
- target calls:
  - `64`

### Compiled/static heuristic

- wall time:
  - `1.966655 s`
- throughput:
  - `32.7992 tok/s`
- target calls:
  - `41`
- draft calls:
  - `48`
- acceptance:
  - `0.7162`
- exact correctness:
  - `17 / 24`
- incremental-cached correctness:
  - `14 / 24`

### Compiled/static `quality_aware_best_total`

- wall time:
  - `1.958420 s`
- throughput:
  - `32.8802 tok/s`
- target calls:
  - `40`
- draft calls:
  - `49`
- acceptance:
  - `0.6885`
- exact correctness:
  - `14 / 24`
- incremental-cached correctness:
  - `12 / 24`

### High-level comparison

- controller vs heuristic wall-clock:
  - `1.966655 s -> 1.958420 s`
  - improvement:
    - about `8.23 ms`
- controller vs target-only:
  - still slower by about `233.8 ms`
- heuristic vs target-only:
  - still slower by about `242.0 ms`

## Prompt-Level Read-Back

## Win/Loss Shape

- controller faster on:
  - `11 / 24` prompts
- controller slower on:
  - `13 / 24` prompts
- mean per-prompt delta:
  - `-8.23 ms`
- median per-prompt delta:
  - `+0.98 ms`

This is the most important structural result from the larger prompt set:

- the controller does not produce a broad prompt-level win
- instead, it wins big on a minority of prompts and loses small-to-moderate
  amounts on a larger number of prompts

So the aggregate improvement is fragile and high-variance.

### Prompt-level winner counts across all three scenarios

- target-only won:
  - `21 / 24` prompts
- `quality_aware_best_total` won:
  - `2 / 24`
- heuristic won:
  - `1 / 24`

So on this larger set, target-only is still the dominant winner by far.

## Biggest Controller Wins

The largest wall-clock gains came from prompts where the controller reduced
target verify frequency materially:

- `prompt_15`
  - `In CUDA programming, throughput often depends on`
  - about `-275.8 ms`
  - target calls:
    - `-13`
  - draft calls:
    - `-1`

- `prompt_3`
  - `In a production Python service, the most important reliability practice is`
  - about `-219.0 ms`
  - target calls:
    - `-9`
  - draft calls:
    - `-1`

- `prompt_11`
  - `When debugging a distributed system, a reliable first step is`
  - about `-208.6 ms`
  - target calls:
    - `-12`
  - draft calls:
    - `0`

- `prompt_23`
  - `In a greedy decoding path, correctness requires that`
  - about `-167.7 ms`
  - target calls:
    - `-1`
  - draft calls:
    - `-4`

- `prompt_6`
  - `A concise explanation of gradient descent is`
  - about `-153.2 ms`
  - target calls:
    - `-6`
  - draft calls:
    - `-3`

These are the good cases:

- the controller actually buys fewer verify rounds
- and it does not pay that back with a large increase in draft continuation

## Biggest Controller Losses

The worst losses look very different:

- `prompt_22`
  - `A practical way to reduce benchmark noise is`
  - about `+186.4 ms`
  - target calls:
    - `+6`
  - draft calls:
    - `+6`

- `prompt_16`
  - `A maintainable research codebase usually separates`
  - about `+137.7 ms`
  - target calls:
    - `+5`
  - draft calls:
    - `+2`

- `prompt_13`
  - `The purpose of a KV cache in transformer decoding is`
  - about `+126.1 ms`
  - target calls:
    - `-1`
  - draft calls:
    - `+7`

- `prompt_18`
  - `During model serving, memory pressure can increase when`
  - about `+116.5 ms`
  - target calls:
    - `+7`
  - draft calls:
    - `+1`

- `prompt_14`
  - `If a controller makes decisions using noisy measurements, it should`
  - about `+115.7 ms`
  - target calls:
    - `+3`
  - draft calls:
    - `+2`

These are the bad cases:

- either the controller increases both target and draft work
- or it saves too little target work while substantially increasing draft work

That is exactly the kind of decision error that can erase speculative gains on
this stack.

## What Correlates With Prompt-Level Outcome

Using the 24-prompt prompt-level deltas:

- correlation between wall-clock delta and target-call delta:
  - about `+0.857`
- correlation between wall-clock delta and draft-call delta:
  - about `+0.592`
- correlation between wall-clock delta and acceptance delta:
  - about `-0.530`
- correlation between wall-clock delta and prompt length:
  - about `-0.019`

Interpretation:

- prompt length is basically not the story here
- the important variables are still decode-side variables:
  - target verify frequency
  - draft continuation count
  - acceptance quality

This matters because it tells us where *not* to spend time:

- prompt-length-specific tuning is unlikely to be the main win
- the real issue remains round-level decision quality and decode runtime costs

## Correctness Read-Back

The larger prompt set also sharpens the correctness picture:

- heuristic exact correctness:
  - `17 / 24`
- controller exact correctness:
  - `14 / 24`

So on the maintained compiled/static line:

- the controller is not only a narrow runtime win
- it is also currently less exact than the heuristic baseline on the larger set

That means the heuristic compiled/static config remains the cleaner local
baseline when we want:

- a more stable correctness anchor for this runtime line

## Optimization Implications

## 1. The controller needs to become more selective, not just more aggressive

The larger prompt set strongly suggests that the current controller is still
making too many "looks good locally, bad globally" continuation choices.

The most damaging cases are not subtle:

- it sometimes increases target verifies and draft continuation at the same time
- or increases draft continuation much more than the tiny target reduction it
  buys back

So the next controller improvement should focus on:

- suppressing low-value continuation cases
- especially cases where expected target savings are small and draft cost is
  likely to rise

Concretely, the best next controller-side direction looks like:

- train or calibrate directly on observed prompt/round wall-clock deltas from the
  larger prompt set
- add stronger features for:
  - recent acceptance collapse
  - previous round state
  - expected extra draft work vs expected verify reduction
- rank full-round candidates by expected total runtime, not only a proxy that can
  still underprice bad continuation

## 2. Draft continuation is still expensive enough that saving one target call is often not enough

Aggregate controller movement on this larger set is tiny:

- average target-call delta:
  - about `-0.21`
- average draft-call delta:
  - about `+0.92`
- average acceptance delta:
  - about `-0.0277`

That is a bad trade on this runtime:

- the controller saves very little target work on average
- while adding almost one extra draft call per prompt on average
- and acceptance gets worse

So runtime-side optimization still matters a lot:

- if draft single-token continuation remains expensive, controller wins will stay
  hard to realize end-to-end

## 3. The current compiled/static controller should not replace heuristic as the benchmark anchor yet

Because the current controller is:

- only a tiny runtime win on the larger set
- and a correctness regression relative to heuristic

the safer experimental setup for future optimization work is:

- keep compiled/static heuristic as the correctness/stability anchor
- continue evaluating the controller in parallel, not as the sole mainline
  reference

## Suggested Next Steps

1. Refit the controller on the larger prompt set rather than the older 10-prompt
   bank.

2. Change the training/evaluation target to be more directly wall-clock aligned
   at the prompt/round level.

3. Add an analysis pass specifically for the bad controller prompts:
   - `prompt_13`
   - `prompt_14`
   - `prompt_16`
   - `prompt_18`
   - `prompt_22`
   and inspect which candidate round lengths were chosen versus heuristic.

4. Continue runtime-side work on draft continuation cost, because the larger-set
   result still says:
   - saving a little target work is not enough if draft continuation stays this
     expensive.

## Bottom Line

The larger prompt set did exactly what we hoped:

- it reduced the chance that one or two prompts were telling us the whole story

And the answer is now clearer:

- the maintained compiled/static controller is only a very narrow aggregate win
- target-only still dominates most prompts
- the best optimization target is not prompt formatting or prompt length
- it is still:
  - better round-level expected-cost decisions
  - and lower effective cost of draft continuation
