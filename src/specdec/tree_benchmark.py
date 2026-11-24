"""Prompt-set benchmark: target-only vs chain/tree speculative on the CUDA graph runtime."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from .adapters.hf import HFModelAdapter
from .autoregressive import (
    generate_autoregressive_exact_result,
    generate_autoregressive_incremental_result,
)
from .benchmarking import (
    BenchmarkScenarioDefinition,
    _build_unique_json_output_path,
    _run_interleaved_benchmark_scenarios,
)
from .config import TransformersRunConfig
from .decoder import SpeculativeDecoder
from .tree import TreeConfig, TreeSpeculativeDecoder

_TREE_SPEC = re.compile(r"^d(\d+)w(\d+)b(\d+)n(\d+)$")


def parse_tree_variant(spec: str) -> tuple[str, TreeConfig]:
    """`name=chain:4` or `name=tree:d5w4b4n31` (depth, level width, branch, max nodes)."""
    name, _, body = spec.partition("=")
    kind, _, args = body.partition(":")
    if not name or not args:
        raise ValueError(f"Bad variant spec {spec!r}; expected name=chain:G or name=tree:dXwXbXnX")
    if kind == "chain":
        return name, TreeConfig.chain(int(args))
    match = _TREE_SPEC.match(args)
    if kind != "tree" or match is None:
        raise ValueError(f"Bad variant spec {spec!r}; expected name=chain:G or name=tree:dXwXbXnX")
    depth, width, branch, nodes = (int(group) for group in match.groups())
    return name, TreeConfig(depth=depth, level_width=width, branch=branch, max_nodes=nodes)


def benchmark_tree_variants(
    config: TransformersRunConfig,
    *,
    variants: dict[str, TreeConfig],
    prompts: Sequence[str],
    include_maintained: bool = False,
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    output_dir: str | Path = "outputs/benchmarks",
) -> tuple[dict, Path]:
    started = time.perf_counter()
    draft = HFModelAdapter.from_pretrained(config.draft_model)
    target = HFModelAdapter.from_pretrained(config.target_model)
    model_load_sec = time.perf_counter() - started
    target_only_decode = replace(config.decode, target_only_reference_kernel="incremental_cached")
    decoders = {
        name: TreeSpeculativeDecoder(
            draft, target, decode_config=config.decode, tree_config=tree_config
        )
        for name, tree_config in variants.items()
    }
    maintained = (
        SpeculativeDecoder(
            draft,
            target,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
        )
        if include_maintained
        else None
    )

    scenario_names = ["target_only", *variants, *(["maintained"] if maintained else [])]
    totals = {
        name: {"wall_time_sec": 0.0, "generated_tokens": 0, "target_calls": 0, "draft_calls": 0}
        for name in scenario_names
    }
    tree_stats = {
        name: {"rounds": 0, "verified_nodes": 0, "accepted_tokens": 0} for name in variants
    }
    matches = {name: {"exact_full_forward": 0, "incremental_cached": 0} for name in scenario_names}
    per_prompt = []

    for prompt_index, prompt in enumerate(prompts):
        prompt_ids = target.encode(prompt)
        scenarios = [
            BenchmarkScenarioDefinition(
                name="target_only",
                mode="target_only",
                run_once=lambda ids=prompt_ids: generate_autoregressive_incremental_result(
                    target,
                    ids,
                    decode_config=target_only_decode,
                    sampling_config=config.sampling,
                    seed=config.seed,
                ),
            ),
            *(
                BenchmarkScenarioDefinition(
                    name=name,
                    mode="speculative",
                    run_once=lambda ids=prompt_ids, d=decoder: d.generate(ids),
                )
                for name, decoder in decoders.items()
            ),
        ]
        if maintained is not None:
            scenarios.append(
                BenchmarkScenarioDefinition(
                    name="maintained",
                    mode="speculative",
                    run_once=lambda ids=prompt_ids: maintained.generate(ids, collect_traces=False),
                )
            )
        result = _run_interleaved_benchmark_scenarios(
            scenarios, warmup_runs=warmup_runs, repeat_runs=repeat_runs
        )
        exact = generate_autoregressive_exact_result(
            target,
            prompt_ids,
            decode_config=config.decode,
            sampling_config=config.sampling,
            seed=config.seed,
        ).generated_token_ids
        incremental = result.first_results["target_only"].generated_token_ids
        row = {"prompt_index": prompt_index, "prompt": prompt, "scenarios": {}}
        for name in scenario_names:
            summary = result.scenarios[name].summary
            generated = result.first_results[name].generated_token_ids
            totals[name]["wall_time_sec"] += summary.wall_time_sec
            totals[name]["generated_tokens"] += summary.generated_tokens
            totals[name]["target_calls"] += summary.target_model_calls
            totals[name]["draft_calls"] += summary.draft_model_calls
            matches[name]["exact_full_forward"] += int(generated == exact)
            matches[name]["incremental_cached"] += int(generated == incremental)
            row["scenarios"][name] = {
                **asdict(summary),
                "matches_exact_full_forward": generated == exact,
                "matches_incremental_cached": generated == incremental,
            }
        for name, decoder in decoders.items():
            decoder.generate(prompt_ids)  # one extra run just to read round statistics
            for key in tree_stats[name]:
                tree_stats[name][key] += getattr(decoder.last_stats, key)
        per_prompt.append(row)

    baseline = totals["target_only"]["wall_time_sec"]
    summary = {
        name: {
            **values,
            "speedup_vs_target_only": baseline / values["wall_time_sec"],
            "matches": matches[name],
            **(
                {
                    "mean_accepted_per_round": tree_stats[name]["accepted_tokens"]
                    / max(tree_stats[name]["rounds"], 1),
                    "mean_verified_nodes_per_round": tree_stats[name]["verified_nodes"]
                    / max(tree_stats[name]["rounds"], 1),
                }
                if name in tree_stats
                else {}
            ),
        }
        for name, values in totals.items()
    }
    payload = {
        "config": {
            "draft_model": config.draft_model.model_name,
            "target_model": config.target_model.model_name,
            "draft_cuda_graph_decode": config.draft_model.cuda_graph_decode,
            "target_cuda_graph_decode": config.target_model.cuda_graph_decode,
            "max_new_tokens": config.decode.max_new_tokens,
            "maintained_gamma": config.decode.gamma,
            "prompt_count": len(prompts),
            "warmup_runs": warmup_runs,
            "repeat_runs": repeat_runs,
            "model_load_sec": model_load_sec,
            "variants": {name: asdict(tree_config) for name, tree_config in variants.items()},
            "target_only_kernel": "incremental_cached",
            "measurement_style": "per_prompt_interleaved_shared_models",
        },
        "summary": summary,
        "per_prompt": per_prompt,
    }
    output_path = _build_unique_json_output_path(
        output_dir=output_dir, filename_prefix="benchmark_tree"
    )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, output_path
