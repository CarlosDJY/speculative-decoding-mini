# KV Cache Plan

## Goal
Add a session-based KV cache implementation for the real-model Hugging Face path while preserving correctness, benchmark comparability, and the toy adapter API.

## Scope
- Introduce a reusable decoding session abstraction in the adapter layer.
- Use persistent session state for target-only generation.
- Use persistent target sessions plus forked draft lookahead sessions for speculative decoding.
- Keep existing CLI/config entry points stable.
- Add or update tests around session semantics and generation equivalence.

## Constraints
- The current runtime is `transformers 5.3.0`.
- Qwen returns `Qwen3_5DynamicCache`.
- `Qwen3_5DynamicCache` supports `copy.deepcopy(...)`.
- `Qwen3_5DynamicCache` does not expose `crop()`.
- The implementation must remain compatible with the toy adapter.

## Chosen Design
1. Add a `ModelSession` abstraction owned by each adapter.
2. Represent a session as:
   - current committed prefix tokens
   - current next-token logits for that prefix
   - model-specific incremental state, such as HF `past_key_values`
3. For target-only generation:
   - initialize one session from the prompt
   - sample from `current_logits`
   - append the chosen token to advance the cache
4. For speculative decoding:
   - maintain one committed target session and one committed draft session
   - fork the draft session for proposal lookahead
   - keep per-step draft checkpoints so partially accepted proposals can reuse cached state
   - advance the committed target session incrementally during verification
   - on rejection, advance the committed sessions along the actual corrected path only

## Verification Plan
- Run `ruff check src/specdec tests`.
- Run `pytest tests`.
- Smoke-test the real Qwen pair.
- Re-run `benchmark-config` and compare against `outputs/benchmarks/benchmark_20260321_045435.json`.
