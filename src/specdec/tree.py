"""Greedy tree speculative decoding on the manual CUDA graph session runtime.

Each round:

1. Draft feeds its pending tokens (1-2) and gets root logits.
2. Draft expands a token tree level by level. Every level is ONE draft forward no matter
   how wide it is (decode is launch-bound, so width is nearly free): the `level_width`
   best nodes by cumulative draft log-prob each get their `branch` top-k children.
3. The best `max_nodes` candidates (closed under parent, since cumulative log-prob only
   decreases along a path) plus the root are verified by ONE target forward, using a
   tree attention mask and RoPE position = depth.
4. Walk from the root following the target argmax; the longest matching path is accepted
   and the target argmax after it is emitted as the bonus token. Output is therefore the
   target's greedy continuation (up to bf16 kernel numerics).
5. KV for the accepted path is compacted to contiguous slots in both models.

With `level_width = branch = 1` and `max_nodes = depth` this is ordinary chain
speculative decoding, which makes chain-vs-tree comparisons share all other code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .adapters.hf import HFModelAdapter, _CudaGraphDecodeRunner, _GraphKVState
from .config import DecodeConfig
from .metrics import MetricsTracker
from .profiling import profiled
from .schemas import GenerationResult


@dataclass(frozen=True)
class TreeConfig:
    depth: int = 5
    level_width: int = 4
    branch: int = 4
    max_nodes: int = 31

    def __post_init__(self) -> None:
        if min(self.depth, self.level_width, self.branch, self.max_nodes) <= 0:
            raise ValueError("TreeConfig fields must all be > 0.")

    @classmethod
    def chain(cls, gamma: int) -> TreeConfig:
        return cls(depth=gamma, level_width=1, branch=1, max_nodes=gamma)


@dataclass
class _Node:
    token: int
    parent: int  # index into the node list; -1 for the root
    depth: int
    cum_logprob: float
    draft_slot: int | None = None  # set once the node has been fed to the draft
    children: dict[int, int] = field(default_factory=dict)  # token -> node index


@dataclass
class TreeRoundStats:
    rounds: int = 0
    verified_nodes: int = 0
    accepted_tokens: int = 0  # excludes the bonus token


def _runner(adapter: HFModelAdapter) -> _CudaGraphDecodeRunner:
    if not isinstance(adapter, HFModelAdapter) or adapter.graph_runner is None:
        raise ValueError(
            "Tree speculative decoding requires HF adapters with `cuda_graph_decode: true`."
        )
    return adapter.graph_runner


class TreeSpeculativeDecoder:
    def __init__(
        self,
        draft_model: HFModelAdapter,
        target_model: HFModelAdapter,
        *,
        decode_config: DecodeConfig,
        tree_config: TreeConfig,
    ) -> None:
        self.draft_model = draft_model
        self.target_model = target_model
        self.decode_config = decode_config
        self.tree_config = tree_config
        self._draft = _runner(draft_model)
        self._target = _runner(target_model)
        self.last_stats = TreeRoundStats()
        # A width-1 / branch-1 tree is a chain: draft it in one fused graph replay and
        # verify it with the plain causal path (no custom mask, no KV compaction).
        self._fused_chain = (
            tree_config.level_width == 1
            and tree_config.branch == 1
            and tree_config.max_nodes >= tree_config.depth
        )

    # ----- helpers -------------------------------------------------------------

    @staticmethod
    def _prefill(runner: _CudaGraphDecodeRunner, tokens: Sequence[int]) -> _GraphKVState:
        if tokens:
            state, _ = runner.prefill(list(tokens))
            return state
        return runner.empty_state()

    def _mask(self, runner: _CudaGraphDecodeRunner, context: int, rows: list[list[int]]):
        mask = torch.zeros((len(rows), runner.max_cache_len), dtype=torch.bool)
        mask[:, :context] = True
        for row_index, slots in enumerate(rows):
            if slots:
                mask[row_index, slots] = True
        return mask

    @staticmethod
    def _ancestor_slots(nodes: list[_Node], index: int, slot_of) -> list[int]:
        slots = []
        while index > 0:  # the root (index 0) is part of the contiguous context
            slots.append(slot_of(index))
            index = nodes[index].parent
        return slots

    def _fused_chain_round(
        self,
        *,
        seq: list[int],
        draft_state: _GraphKVState,
        target_state: _GraphKVState,
        draft_len: int,
        metrics: MetricsTracker,
        stats: TreeRoundStats,
    ) -> tuple[list[int], int, int]:
        depth = self.tree_config.depth
        n = len(seq)
        root = n - 1
        drafted = self._draft.draft_chain(
            draft_state, seq[draft_len:], start=draft_len, depth=depth
        )
        metrics.record_draft_call(depth)
        logits = self._target.run(target_state, [seq[-1], *drafted], start=root)
        metrics.record_target_call()
        metrics.record_drafted_tokens(depth)
        argmax = logits.argmax(dim=-1).tolist()
        accepted_count = 0
        while accepted_count < depth and drafted[accepted_count] == argmax[accepted_count]:
            accepted_count += 1
        accepted = drafted[:accepted_count]
        bonus = int(argmax[accepted_count])
        stats.rounds += 1
        stats.verified_nodes += depth
        stats.accepted_tokens += accepted_count
        # Both caches are contiguous here, so "keeping the accepted path" is a rewind.
        target_state.length = root + 1 + accepted_count
        fed = min(accepted_count, depth - 1)  # the last drafted token was never fed
        draft_state.length = n + fed
        return accepted, bonus, n + fed

    # ----- generation ----------------------------------------------------------

    @profiled("tree.generate")
    def generate(self, prompt_token_ids: Sequence[int]) -> GenerationResult:
        cfg = self.tree_config
        prompt = [int(t) for t in prompt_token_ids]
        if not prompt:
            raise ValueError("Tree decoding needs a non-empty prompt.")
        metrics = MetricsTracker()
        stats = TreeRoundStats()
        eos = self.target_model.eos_token_id
        max_new = self.decode_config.max_new_tokens

        seq = list(prompt)
        # Invariants: target KV holds seq[:-1]; draft KV holds seq[:draft_len].
        target_state = self._prefill(self._target, seq[:-1])
        draft_state = self._prefill(self._draft, seq[:-1])
        draft_len = len(seq) - 1
        metrics.record_target_call()
        metrics.record_draft_call()
        generated: list[int] = []
        stopped_by_eos = False

        while len(generated) < max_new:
            n = len(seq)
            root = n - 1  # cache slot and RoPE position of the root token seq[-1]

            if self._fused_chain:
                accepted, bonus, draft_len = self._fused_chain_round(
                    seq=seq,
                    draft_state=draft_state,
                    target_state=target_state,
                    draft_len=draft_len,
                    metrics=metrics,
                    stats=stats,
                )
            else:
                # 1) draft: feed pending tokens as a chain, take root logits
                pending = seq[draft_len:]
                rows = [list(range(draft_len, draft_len + i + 1)) for i in range(len(pending))]
                logits = self._draft.run_masked(
                    draft_state,
                    pending,
                    list(range(draft_len, n)),
                    self._mask(self._draft, draft_len, rows),
                    start=draft_len,
                )
                metrics.record_draft_call()
                nodes = [_Node(token=seq[-1], parent=-1, depth=0, cum_logprob=0.0, draft_slot=root)]
                frontier = [0]
                frontier_logits = logits[-1:]
                next_draft_slot = n
                # The draft's own greedy chain is always kept in the frontier and the final
                # tree, so a tree never verifies less than the same-depth chain would.
                greedy_path: list[int] = []

                # 2) draft: level-by-level expansion
                for level in range(1, cfg.depth + 1):
                    logprobs = torch.log_softmax(frontier_logits.float(), dim=-1)
                    values, indices = torch.topk(logprobs, cfg.branch, dim=-1)
                    values, indices = values.tolist(), indices.tolist()
                    children: list[int] = []
                    greedy_parent = greedy_path[-1] if greedy_path else 0
                    for row, parent in enumerate(frontier):
                        for rank, (lp, token) in enumerate(
                            zip(values[row], indices[row], strict=True)
                        ):
                            nodes.append(
                                _Node(
                                    token=int(token),
                                    parent=parent,
                                    depth=level,
                                    cum_logprob=nodes[parent].cum_logprob + float(lp),
                                )
                            )
                            nodes[parent].children[int(token)] = len(nodes) - 1
                            children.append(len(nodes) - 1)
                            if parent == greedy_parent and rank == 0:
                                greedy_path.append(len(nodes) - 1)
                    if level == cfg.depth:
                        break
                    ranked = sorted(children, key=lambda i: -nodes[i].cum_logprob)
                    frontier = [greedy_path[-1]] + [i for i in ranked if i != greedy_path[-1]][
                        : cfg.level_width - 1
                    ]
                    for offset, index in enumerate(frontier):
                        nodes[index].draft_slot = next_draft_slot + offset
                    draft_slot_of = {i: node.draft_slot for i, node in enumerate(nodes)}
                    rows = [
                        self._ancestor_slots(nodes, index, draft_slot_of.__getitem__)
                        for index in frontier
                    ]
                    frontier_logits = self._draft.run_masked(
                        draft_state,
                        [nodes[i].token for i in frontier],
                        [root + nodes[i].depth for i in frontier],
                        self._mask(self._draft, n, rows),
                        start=next_draft_slot,
                    )
                    metrics.record_draft_call()
                    next_draft_slot += len(frontier)

                # 3) choose the verified tree (closed under parent) in BFS order
                # Greedy chain first, then the best remaining nodes by cumulative log-prob.
                # Both rules are closed under parent: a node's cum log-prob never exceeds its
                # parent's, and the greedy chain is a root path.
                candidates = list(greedy_path[: cfg.max_nodes])
                chosen = set(candidates)
                for index in sorted(
                    range(1, len(nodes)), key=lambda i: (-nodes[i].cum_logprob, nodes[i].depth)
                ):
                    if len(candidates) >= cfg.max_nodes:
                        break
                    parent = nodes[index].parent
                    if index not in chosen and (parent in chosen or parent == 0):
                        candidates.append(index)
                        chosen.add(index)
                order = [0] + sorted(candidates, key=lambda i: (nodes[i].depth, i))
                target_slot = {index: root + position for position, index in enumerate(order)}

                # 4) target: one forward over root + tree
                # The target context excludes the root slot, so every row also sees the root.
                rows = [
                    [root, *self._ancestor_slots(nodes, index, target_slot.__getitem__)]
                    for index in order
                ]
                target_logits = self._target.run_masked(
                    target_state,
                    [nodes[i].token for i in order],
                    [root + nodes[i].depth for i in order],
                    self._mask(self._target, root, rows),
                    start=root,
                )
                metrics.record_target_call()
                metrics.record_drafted_tokens(len(order) - 1)
                argmax = target_logits.argmax(dim=-1).tolist()
                row_of = {index: row for row, index in enumerate(order)}

                # 5) accept the longest path that follows the target argmax
                path = [0]
                while True:
                    predicted = int(argmax[row_of[path[-1]]])
                    child = nodes[path[-1]].children.get(predicted)
                    if child is None or child not in chosen:
                        bonus = predicted
                        break
                    path.append(child)
                accepted = [nodes[i].token for i in path[1:]]
                stats.rounds += 1
                stats.verified_nodes += len(order) - 1
                stats.accepted_tokens += len(accepted)

                # 6) compact KV to the accepted path
                self._target.compact(target_state, [target_slot[i] for i in path], dst_start=root)
                fed = [i for i in path[1:] if nodes[i].draft_slot is not None]
                self._draft.compact(draft_state, [nodes[i].draft_slot for i in fed], dst_start=n)
                draft_len = n + len(fed)

            # 7) emit
            for position, token in enumerate([*accepted, bonus]):
                if len(generated) >= max_new:
                    break
                generated.append(token)
                seq.append(token)
                if position < len(accepted):
                    metrics.record_accepted_token()
                else:
                    metrics.record_extra_target_token()
                if self.decode_config.stop_on_eos and eos is not None and token == eos:
                    stopped_by_eos = True
                    break
            if stopped_by_eos:
                break

        self.last_stats = stats
        return GenerationResult(
            prompt_token_ids=prompt,
            generated_token_ids=generated,
            full_token_ids=seq,
            text=self.target_model.decode(seq),
            round_traces=[],
            metrics=metrics.snapshot(stopped_by_eos=stopped_by_eos),
        )
