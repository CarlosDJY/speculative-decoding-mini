from __future__ import annotations

import copy
import hashlib
import inspect
import json
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, wraps
from types import SimpleNamespace
from typing import Any

import torch

from ..config import HFModelConfig
from ..profiling import profile_block, profiled
from .base import ModelAdapter, ModelSession

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        CompileConfig,
        StaticCache,
    )
except ImportError:  # pragma: no cover - optional until env is installed
    AutoModelForCausalLM = None
    AutoTokenizer = None
    BitsAndBytesConfig = None
    CompileConfig = None
    StaticCache = None


_MODEFUL_TORCH_COMPILE_BACKENDS = frozenset({"inductor"})


class _GraphKVState:
    """KV contents owned by one session on the manual CUDA graph decode path.

    A state is either resident in the runner's fixed-address workspace, or holds
    its own `buffer` copy. `length` is the number of valid cache positions; slots
    past it may hold stale data but are masked by the static-cache causal mask.
    """

    __slots__ = ("buffer", "length", "__weakref__")

    def __init__(self, *, length: int, buffer: torch.Tensor | None = None) -> None:
        self.buffer = buffer
        self.length = length


class _CudaGraphDecodeRunner:
    """Decode-step runner that replays manually captured `torch.cuda.CUDAGraph`s.

    All graphs are bound to one StaticCache whose layer tensors are views into a
    single contiguous workspace `kv` tensor of shape
    `[num_layers, 2, batch, kv_heads, max_cache_len, head_dim]`. Sessions swap their
    KV prefix in and out of that workspace only when the active session changes,
    so a replay never copies the cache.

    Chunks longer than `max_graph_tokens` (e.g. prompt prefill) are right-padded to the
    smallest fitting `prefill_buckets` size and replayed through that bucket's graph.
    Padding is exact under causal attention: real tokens never attend to the pad
    tokens, and the pad KV slots land past the session's valid `length`, where they
    are masked and later overwritten.
    """

    def __init__(
        self,
        *,
        model: Any,
        max_cache_len: int,
        max_graph_tokens: int,
        prefill_buckets: Sequence[int] = (16, 32, 64, 128, 256),
    ) -> None:
        if StaticCache is None:
            raise ImportError("transformers StaticCache is unavailable in this environment.")
        self.model = model
        self.max_cache_len = int(max_cache_len)
        self.max_graph_tokens = int(max_graph_tokens)
        self.prefill_buckets = sorted(
            {int(b) for b in prefill_buckets if self.max_graph_tokens < int(b) <= max_cache_len}
        )
        self.device = next(model.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("cuda_graph_decode requires the model to live on a CUDA device.")
        self._supports_logits_to_keep = _supports_logits_to_keep(type(model))
        self._graphs: dict[int, SimpleNamespace] = {}
        self._masked_graphs: dict[int, SimpleNamespace] = {}
        self._chain_graphs: dict[tuple[int, int], SimpleNamespace] = {}
        self._resident: weakref.ReferenceType[_GraphKVState] | None = None
        with torch.inference_mode():
            self.cache = StaticCache(config=model.config, max_cache_len=self.max_cache_len)
            # StaticCache allocates its layer tensors lazily on first update.
            self._forward_eager(
                torch.zeros((1, 1), dtype=torch.long, device=self.device),
                torch.zeros((1,), dtype=torch.long, device=self.device),
                keep=1,
            )
            layers = getattr(self.cache, "layers", None)
            if not layers:
                raise ValueError("cuda_graph_decode needs a layered StaticCache (cache.layers).")
            shape = tuple(layers[0].keys.shape)
            for layer in layers:
                if tuple(layer.keys.shape) != shape or tuple(layer.values.shape) != shape:
                    raise ValueError(
                        "cuda_graph_decode requires identical KV shapes across layers "
                        "(sliding-window / hybrid caches are unsupported)."
                    )
                if layer.keys.device != self.device:
                    raise ValueError("cuda_graph_decode requires all KV layers on one device.")
            self.kv = torch.zeros(
                (len(layers), 2, *shape), dtype=layers[0].keys.dtype, device=self.device
            )
            for index, layer in enumerate(layers):
                layer.keys = self.kv[index, 0]
                layer.values = self.kv[index, 1]

    # ----- state management -------------------------------------------------

    def _resident_state(self) -> _GraphKVState | None:
        return None if self._resident is None else self._resident()

    def _prefix(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        return tensor[..., :length, :]

    def _make_resident(self, state: _GraphKVState) -> None:
        current = self._resident_state()
        if current is state:
            return
        with profile_block("hf.cuda_graph_decode.swap"):
            if current is not None:
                if current.buffer is None:
                    current.buffer = torch.empty_like(self.kv)
                self._prefix(current.buffer, current.length).copy_(
                    self._prefix(self.kv, current.length)
                )
            if state.length > 0:
                if state.buffer is None:
                    raise RuntimeError("Non-resident CUDA graph KV state has no buffer.")
                self._prefix(self.kv, state.length).copy_(self._prefix(state.buffer, state.length))
            self._resident = weakref.ref(state)

    def fork_state(self, state: _GraphKVState) -> _GraphKVState:
        with torch.inference_mode():
            source = self.kv if self._resident_state() is state else state.buffer
            if source is None:
                raise RuntimeError("Cannot fork a CUDA graph KV state without contents.")
            buffer = torch.empty_like(self.kv)
            self._prefix(buffer, state.length).copy_(self._prefix(source, state.length))
        return _GraphKVState(length=state.length, buffer=buffer)

    # ----- forward ----------------------------------------------------------

    def _forward_eager(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        *,
        keep: int,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "past_key_values": self.cache,
            "use_cache": True,
            "cache_position": cache_position,
        }
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if self._supports_logits_to_keep:
            kwargs["logits_to_keep"] = keep
        return self.model(**kwargs).logits

    # ----- tree / custom-mask forward ---------------------------------------

    MASKED_GRAPH_SIZES = (1, 2, 4, 8, 16, 32, 64)

    def empty_state(self) -> _GraphKVState:
        return _GraphKVState(length=0)

    def run_masked(
        self,
        state: _GraphKVState,
        token_ids: Sequence[int],
        position_ids: Sequence[int],
        mask_rows: torch.Tensor,
        *,
        start: int,
    ) -> torch.Tensor:
        """Write `token_ids` into cache slots `start..start+T-1` with explicit RoPE
        positions and a custom boolean attention mask.

        `mask_rows` is a CPU bool tensor `[T, max_cache_len]` (True = may attend).
        Returns logits `[T, vocab]` (a copy). Used for tree drafting/verification, where
        a node's RoPE position is its depth rather than its cache slot.
        """
        token_count = len(token_ids)
        if token_count == 0 or len(position_ids) != token_count:
            raise ValueError("run_masked needs matching, non-empty token_ids/position_ids.")
        if tuple(mask_rows.shape) != (token_count, self.max_cache_len):
            raise ValueError(
                f"mask_rows must be [{token_count}, {self.max_cache_len}], "
                f"got {tuple(mask_rows.shape)}."
            )
        if start + token_count > self.max_cache_len:
            raise ValueError(
                "Static cache capacity exceeded. Increase `max_cache_len` or reduce "
                "prompt/decode length."
            )
        graph_tokens = next(
            (
                size
                for size in self.MASKED_GRAPH_SIZES
                if size >= token_count and start + size <= self.max_cache_len
            ),
            None,
        )
        with torch.inference_mode():
            self._make_resident(state)
            if graph_tokens is None:
                with profile_block("hf.cuda_graph_decode.masked_eager", synchronize_cuda=True):
                    logits = self._forward_eager(
                        torch.tensor([list(token_ids)], dtype=torch.long, device=self.device),
                        torch.arange(
                            start, start + token_count, dtype=torch.long, device=self.device
                        ),
                        keep=token_count,
                        attention_mask=mask_rows.to(self.device).view(
                            1, 1, token_count, self.max_cache_len
                        ),
                        position_ids=torch.tensor(
                            [list(position_ids)], dtype=torch.long, device=self.device
                        ),
                    )[0].clone()
            else:
                entry = self._masked_graphs.get(graph_tokens)
                if entry is None:
                    with profile_block("hf.cuda_graph_decode.capture", synchronize_cuda=True):
                        entry = self._capture_masked(graph_tokens)
                    self._masked_graphs[graph_tokens] = entry
                with profile_block("hf.cuda_graph_decode.masked_replay", synchronize_cuda=True):
                    pad = graph_tokens - token_count
                    host_ids = torch.zeros((1, graph_tokens), dtype=torch.long)
                    host_ids[0, :token_count] = torch.tensor(list(token_ids), dtype=torch.long)
                    host_pos = torch.zeros((1, graph_tokens), dtype=torch.long)
                    host_pos[0, :token_count] = torch.tensor(list(position_ids), dtype=torch.long)
                    host_mask = torch.zeros((graph_tokens, self.max_cache_len), dtype=torch.bool)
                    host_mask[:token_count] = mask_rows
                    if pad:
                        # Pad rows attend only to their own slot: never fully masked
                        # (which would produce NaN KV), and invisible to real rows.
                        pad_rows = torch.arange(token_count, graph_tokens)
                        host_mask[pad_rows, start + pad_rows] = True
                    entry.input_ids.copy_(host_ids)
                    entry.position_ids.copy_(host_pos)
                    entry.mask.copy_(host_mask.view_as(entry.mask))
                    torch.add(entry.offsets, start, out=entry.cache_position)
                    entry.graph.replay()
                    logits = entry.logits[0, :token_count].clone()
        state.length = start + token_count
        return logits

    def draft_chain(
        self,
        state: _GraphKVState,
        pending: Sequence[int],
        *,
        start: int,
        depth: int,
    ) -> list[int]:
        """Greedy-draft `depth` tokens in ONE graph replay.

        Feeds `pending` (1+ tokens, written at `start..`), then `depth - 1` more single-token
        steps whose inputs are the previous step's argmax, computed on the GPU. Returns the
        `depth` drafted tokens; the last one is not written to the cache. Removes the
        per-step host round-trip (Python, input copies, argmax sync) of stepwise drafting.
        """
        pending_count = len(pending)
        written = pending_count + depth - 1
        if pending_count == 0 or depth <= 0:
            raise ValueError("draft_chain needs pending tokens and depth > 0.")
        if start + written > self.max_cache_len:
            raise ValueError(
                "Static cache capacity exceeded. Increase `max_cache_len` or reduce "
                "prompt/decode length."
            )
        key = (pending_count, depth)
        with torch.inference_mode():
            self._make_resident(state)
            entry = self._chain_graphs.get(key)
            if entry is None:
                with profile_block("hf.cuda_graph_decode.capture", synchronize_cuda=True):
                    entry = self._capture_chain(pending_count, depth)
                self._chain_graphs[key] = entry
            with profile_block("hf.cuda_graph_decode.chain_replay", synchronize_cuda=True):
                entry.pending.copy_(
                    torch.tensor(list(pending), dtype=torch.long).view(1, pending_count)
                )
                entry.start.fill_(start)
                entry.graph.replay()
                tokens = entry.tokens.tolist()
        state.length = start + written
        return [int(token) for token in tokens]

    def _capture_chain(self, pending_count: int, depth: int) -> SimpleNamespace:
        pending = torch.zeros((1, pending_count), dtype=torch.long, device=self.device)
        start = torch.full(
            (1,), self.max_cache_len - pending_count - depth, dtype=torch.long, device=self.device
        )
        offsets = torch.arange(pending_count, dtype=torch.long, device=self.device)
        step_inputs = [
            torch.zeros((1, 1), dtype=torch.long, device=self.device) for _ in range(depth - 1)
        ]
        tokens = torch.zeros((depth,), dtype=torch.long, device=self.device)
        backup = self.kv.clone()

        def body() -> None:
            logits = self._forward_eager(pending, offsets + start, keep=1)
            token = logits[0, -1].argmax()
            tokens[0:1].copy_(token.view(1))
            for step in range(1, depth):
                step_inputs[step - 1].copy_(token.view(1, 1))
                logits = self._forward_eager(
                    step_inputs[step - 1], start + (pending_count + step - 1), keep=1
                )
                token = logits[0, -1].argmax()
                tokens[step : step + 1].copy_(token.view(1))

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        self.kv.copy_(backup)
        del backup
        # Every tensor the graph reads or writes outside its private pool must stay alive
        # with the entry; a freed buffer gets reused and the replay silently reads garbage.
        return SimpleNamespace(
            graph=graph,
            pending=pending,
            start=start,
            offsets=offsets,
            step_inputs=step_inputs,
            tokens=tokens,
        )

    def compact(self, state: _GraphKVState, src_slots: Sequence[int], *, dst_start: int) -> None:
        """Move the KV of `src_slots` (ascending) to contiguous slots from `dst_start`, and
        set the valid length to the end of that run. Used to keep only an accepted tree path."""
        slots = [int(slot) for slot in src_slots]
        with torch.inference_mode():
            self._make_resident(state)
            if slots and slots != list(range(dst_start, dst_start + len(slots))):
                with profile_block("hf.cuda_graph_decode.compact"):
                    index = torch.tensor(slots, dtype=torch.long, device=self.device)
                    self.kv[..., dst_start : dst_start + len(slots), :] = self.kv.index_select(
                        -2, index
                    )
        state.length = dst_start + len(slots)

    def _capture_masked(self, token_count: int) -> SimpleNamespace:
        input_ids = torch.zeros((1, token_count), dtype=torch.long, device=self.device)
        offsets = torch.arange(token_count, dtype=torch.long, device=self.device)
        cache_position = offsets + (self.max_cache_len - token_count)
        position_ids = cache_position.view(1, token_count).clone()
        mask = torch.zeros(
            (1, 1, token_count, self.max_cache_len), dtype=torch.bool, device=self.device
        )
        mask[0, 0, :, : self.max_cache_len - token_count] = True
        mask[0, 0, offsets, cache_position] = True
        backup = self.kv.clone()

        def step() -> torch.Tensor:
            return self._forward_eager(
                input_ids,
                cache_position,
                keep=token_count,
                attention_mask=mask,
                position_ids=position_ids,
            )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = step()
        self.kv.copy_(backup)
        del backup
        return SimpleNamespace(
            graph=graph,
            input_ids=input_ids,
            offsets=offsets,
            cache_position=cache_position,
            position_ids=position_ids,
            mask=mask,
            logits=logits,
        )

    def prefill(self, token_ids: Sequence[int]) -> tuple[_GraphKVState, torch.Tensor]:
        state = _GraphKVState(length=0)
        with torch.inference_mode():
            self._make_resident(state)
            logits = self.run(state, token_ids, start=0, keep=1)
        return state, logits

    def run(
        self,
        state: _GraphKVState,
        token_ids: Sequence[int],
        *,
        start: int,
        keep: int | None = None,
    ) -> torch.Tensor:
        """Append `token_ids` at `start`; return logits of shape [keep, vocab] (a copy)."""
        token_count = len(token_ids)
        keep = token_count if keep is None else keep
        if start + token_count > self.max_cache_len:
            raise ValueError(
                "Static cache capacity exceeded. Increase `max_cache_len` or reduce "
                "prompt/decode length."
            )
        if not 0 < keep <= token_count:
            raise ValueError(f"keep must be in (0, {token_count}], got {keep}.")
        graph_tokens = self._graph_token_count(token_count, start=start)
        with torch.inference_mode():
            self._make_resident(state)
            if graph_tokens is None:
                with profile_block("hf.cuda_graph_decode.eager", synchronize_cuda=True):
                    logits = self._forward_eager(
                        torch.tensor([list(token_ids)], dtype=torch.long, device=self.device),
                        torch.arange(
                            start, start + token_count, dtype=torch.long, device=self.device
                        ),
                        keep=keep,
                    )[0, -keep:].clone()
            else:
                entry = self._graphs.get(graph_tokens)
                if entry is None:
                    with profile_block("hf.cuda_graph_decode.capture", synchronize_cuda=True):
                        entry = self._capture(graph_tokens)
                    self._graphs[graph_tokens] = entry
                block = (
                    "hf.cuda_graph_decode.replay"
                    if graph_tokens == token_count
                    else "hf.cuda_graph_decode.bucket_replay"
                )
                with profile_block(block, synchronize_cuda=True):
                    padded = list(token_ids) + [0] * (graph_tokens - token_count)
                    entry.input_ids.copy_(
                        torch.tensor(padded, dtype=torch.long).view(1, graph_tokens)
                    )
                    torch.add(entry.offsets, start, out=entry.cache_position)
                    entry.graph.replay()
                    logits = entry.logits[0, token_count - keep : token_count].clone()
        state.length = start + token_count
        return logits

    def _graph_token_count(self, token_count: int, *, start: int) -> int | None:
        """Graph size to replay for a chunk, or None to run it eagerly."""
        if token_count <= self.max_graph_tokens:
            return token_count
        for bucket in self.prefill_buckets:
            if bucket >= token_count:
                return bucket if start + bucket <= self.max_cache_len else None
        return None

    def _capture(self, token_count: int) -> SimpleNamespace:
        input_ids = torch.zeros((1, token_count), dtype=torch.long, device=self.device)
        offsets = torch.arange(token_count, dtype=torch.long, device=self.device)
        # Warm-up / capture writes land in the cache tail; back up and restore so the
        # resident session's KV is untouched.
        cache_position = offsets + (self.max_cache_len - token_count)
        backup = self.kv.clone()

        def step() -> torch.Tensor:
            return self._forward_eager(input_ids, cache_position, keep=token_count)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = step()
        self.kv.copy_(backup)
        del backup
        return SimpleNamespace(
            graph=graph,
            input_ids=input_ids,
            offsets=offsets,
            cache_position=cache_position,
            logits=logits,
        )


class _CudagraphsSingleTokenDecodeForward:
    def __init__(self, *, model: Any, generic_forward: Any, thin_forward: Any) -> None:
        self._model = model
        self._generic_forward = generic_forward
        self._thin_forward = thin_forward
        self._mark_step_begin = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
        self._thin_forward_failed = False
        self._multi_token_forward_by_token_count: dict[int, Any] = {}
        self._multi_token_forward_failed_token_counts: set[int] = set()

    def __call__(self, **kwargs: Any) -> Any:
        with profile_block("hf.cudagraphs_decode.check_fast_path"):
            can_use_thin_path = not self._thin_forward_failed and _can_use_thin_cudagraphs_kwargs(
                kwargs
            )
            multi_token_count = _resolve_static_cudagraphs_multi_token_count(kwargs)
        if not can_use_thin_path:
            if (
                multi_token_count is None
                or multi_token_count in self._multi_token_forward_failed_token_counts
            ):
                return self._call_generic_or_eager(**kwargs)
            return self._call_multi_token_forward(
                token_count=multi_token_count,
                kwargs=kwargs,
            )

        if self._mark_step_begin is not None:
            with profile_block("hf.cudagraphs_decode.mark_step_begin"):
                self._mark_step_begin()
        try:
            with profile_block("hf.cudagraphs_decode.thin_forward", synchronize_cuda=True):
                logits, past_key_values = self._thin_forward(
                    kwargs["input_ids"],
                    kwargs["past_key_values"],
                    kwargs["cache_position"],
                )
        except Exception:
            # This fast path is an optimization only. If a model/runtime combo rejects
            # the narrower compiled decode-step callable, fall back to the already
            # validated generic cudagraphs wrapper.
            self._thin_forward_failed = True
            with profile_block("hf.cudagraphs_decode.generic_forward", synchronize_cuda=True):
                return self._generic_forward(**kwargs)

        with profile_block("hf.cudagraphs_decode.wrap_outputs"):
            return SimpleNamespace(
                logits=logits,
                past_key_values=past_key_values,
            )

    def _call_multi_token_forward(self, *, token_count: int, kwargs: dict[str, Any]) -> Any:
        thin_forward = self._multi_token_forward_by_token_count.get(token_count)
        if thin_forward is None:
            with profile_block("hf.cudagraphs_decode.build_multi_token_forward"):
                thin_forward = _build_multi_token_cudagraphs_decode_forward(
                    self._model,
                    token_count=token_count,
                )
            self._multi_token_forward_by_token_count[token_count] = thin_forward

        if self._mark_step_begin is not None:
            with profile_block("hf.cudagraphs_decode.mark_step_begin"):
                self._mark_step_begin()
        try:
            with profile_block("hf.cudagraphs_decode.multi_token_forward", synchronize_cuda=True):
                logits, past_key_values = thin_forward(
                    kwargs["input_ids"],
                    kwargs["past_key_values"],
                    kwargs["cache_position"],
                    kwargs.get("logits_to_keep"),
                )
        except Exception:
            self._multi_token_forward_failed_token_counts.add(token_count)
            return self._call_generic_or_eager(**kwargs)

        with profile_block("hf.cudagraphs_decode.wrap_outputs"):
            return SimpleNamespace(
                logits=logits,
                past_key_values=past_key_values,
            )

    def _call_generic_or_eager(self, **kwargs: Any) -> Any:
        try:
            with profile_block("hf.cudagraphs_decode.generic_forward", synchronize_cuda=True):
                return self._generic_forward(**kwargs)
        except Exception:
            with profile_block("hf.cudagraphs_decode.eager_forward", synchronize_cuda=True):
                return self._model(**kwargs)


def resolve_cudagraphs_decode_probe_handles(forward_call: Any) -> dict[str, Any] | None:
    if not isinstance(forward_call, _CudagraphsSingleTokenDecodeForward):
        return None
    return {
        "generic_forward": forward_call._generic_forward,
        "thin_forward": forward_call._thin_forward,
        "mark_step_begin": forward_call._mark_step_begin,
    }


@dataclass
class HFModelSession(ModelSession):
    model: Any
    _device: torch.device
    _prefix_token_ids: list[int]
    _past_key_values: Any
    _current_logits: torch.Tensor
    _cache_implementation: str
    _max_cache_len: int | None
    _next_cache_position: int
    _compiled_forward: Any | None
    # Set on the manual CUDA graph path; `_past_key_values` then holds a _GraphKVState.
    _graph_runner: _CudaGraphDecodeRunner | None = None

    @property
    def prefix_token_ids(self) -> Sequence[int]:
        return self._prefix_token_ids

    @property
    def current_logits(self) -> torch.Tensor:
        return self._current_logits

    @property
    def supports_rewind(self) -> bool:
        if self._graph_runner is not None:
            # Positions past `length` are masked by the static-cache causal mask, so
            # rewinding only needs to move the write cursor back.
            return True
        return hasattr(self._past_key_values, "crop") and not _is_static_cache(
            self._past_key_values
        )

    @profiled("hf.session.fork")
    def fork(self) -> HFModelSession:
        past_key_values = (
            self._graph_runner.fork_state(self._past_key_values)
            if self._graph_runner is not None
            else copy.deepcopy(self._past_key_values)
        )
        return HFModelSession(
            model=self.model,
            _device=self._device,
            _prefix_token_ids=list(self._prefix_token_ids),
            _past_key_values=past_key_values,
            _current_logits=self._current_logits.clone(),
            _cache_implementation=self._cache_implementation,
            _max_cache_len=self._max_cache_len,
            _next_cache_position=self._next_cache_position,
            _compiled_forward=self._compiled_forward,
            _graph_runner=self._graph_runner,
        )

    def _graph_append(self, tokens: list[int]) -> torch.Tensor:
        assert self._graph_runner is not None
        logits = self._graph_runner.run(
            self._past_key_values, tokens, start=self._next_cache_position
        )
        self._prefix_token_ids.extend(tokens)
        self._next_cache_position += len(tokens)
        self._current_logits = logits[-1]
        return logits

    @profiled("hf.session.append_token")
    def append_token(self, token_id: int) -> torch.Tensor:
        if self._graph_runner is not None:
            return self._graph_append([int(token_id)])[-1]
        with profile_block("hf.session.append_token.prepare"):
            normalized_token_id = int(token_id)
            input_ids = prepare_input_ids(self._device, [normalized_token_id])
        with profile_block("hf.session.append_token.cache_position"):
            cache_position = self._build_cache_position(1)
        with profile_block("hf.session.append_token.forward"):
            outputs = forward_causal_lm(
                self.model,
                input_ids=input_ids,
                past_key_values=self._past_key_values,
                keep_last_only=True,
                cache_position=cache_position,
                forward_call=self._compiled_forward,
            )
        with profile_block("hf.session.append_token.commit"):
            self._past_key_values = outputs.past_key_values
            self._prefix_token_ids.append(normalized_token_id)
            self._next_cache_position += 1
            self._current_logits = _extract_next_token_logits(outputs.logits)
            return self._current_logits

    @profiled("hf.session.append_tokens")
    def append_tokens(self, token_ids: Sequence[int]) -> list[torch.Tensor]:
        with profile_block("hf.session.append_tokens.normalize"):
            tokens = [int(token_id) for token_id in token_ids]
        if not tokens:
            return []
        if self._graph_runner is not None:
            return list(self._graph_append(tokens).unbind(0))

        with profile_block("hf.session.append_tokens.prepare"):
            input_ids = prepare_input_ids(self._device, tokens)
        with profile_block("hf.session.append_tokens.cache_position"):
            cache_position = self._build_cache_position(len(tokens))
        with profile_block("hf.session.append_tokens.forward"):
            outputs = forward_causal_lm(
                self.model,
                input_ids=input_ids,
                past_key_values=self._past_key_values,
                keep_last_only=False,
                cache_position=cache_position,
                forward_call=self._compiled_forward,
            )
        with profile_block("hf.session.append_tokens.materialize_logits"):
            with profile_block("hf.session.append_tokens.materialize_logits.slice_detach"):
                logits = outputs.logits[0].detach()
            with profile_block("hf.session.append_tokens.materialize_logits.unbind_rows"):
                output_rows = list(logits.unbind(0))
        with profile_block("hf.session.append_tokens.commit"):
            self._past_key_values = outputs.past_key_values
            self._prefix_token_ids.extend(tokens)
            self._next_cache_position += len(tokens)
            self._current_logits = logits[-1]
            return output_rows

    def append_tokens_call_count(self, token_ids: Sequence[int]) -> int:
        return int(bool(token_ids))

    @profiled("hf.session.rewind")
    def rewind(self, *, prefix_length: int, current_logits: torch.Tensor) -> None:
        if not self.supports_rewind:
            raise NotImplementedError(
                f"{type(self).__name__} cannot rewind because its cache does not support crop()."
            )
        if self._graph_runner is not None:
            if not 0 < prefix_length <= self._next_cache_position:
                raise ValueError(
                    f"rewind prefix_length={prefix_length} outside "
                    f"(0, {self._next_cache_position}]."
                )
            self._past_key_values.length = prefix_length
        else:
            self._past_key_values.crop(prefix_length)
        self._prefix_token_ids = self._prefix_token_ids[:prefix_length]
        self._next_cache_position = prefix_length
        self._current_logits = current_logits

    @profiled("hf.session.build_cache_position")
    def _build_cache_position(self, token_count: int) -> torch.Tensor | None:
        if self._cache_implementation != "static":
            return None
        with profile_block("hf.session.build_cache_position.bounds_check"):
            if (
                self._max_cache_len is not None
                and self._next_cache_position + token_count > self._max_cache_len
            ):
                raise ValueError(
                    "Static cache capacity exceeded. Increase `max_cache_len` or reduce "
                    "prompt/decode length."
                )
        with profile_block("hf.session.build_cache_position.prepare"):
            return prepare_cache_position(
                self._device,
                start=self._next_cache_position,
                token_count=token_count,
            )


@dataclass
class HFModelAdapter(ModelAdapter):
    model: Any
    tokenizer: Any
    name: str
    device: torch.device
    cache_implementation: str
    max_cache_len: int | None
    compiled_forward: Any | None
    max_decoder_layers: int | None = None
    graph_runner: _CudaGraphDecodeRunner | None = None

    @classmethod
    @profiled("hf.adapter.from_pretrained", synchronize_cuda=True)
    def from_pretrained(cls, config: HFModelConfig) -> HFModelAdapter:
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            raise ImportError(
                "transformers is not installed. Install project dependencies with "
                "`python -m pip install -e .[dev]` inside the specdec conda environment."
            )
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=config.trust_remote_code,
            local_files_only=config.local_files_only,
        )
        dtype = _resolve_torch_dtype(config.torch_dtype)
        model_load_kwargs: dict[str, Any] = {
            "device_map": config.device_map,
            "dtype": dtype,
            "trust_remote_code": config.trust_remote_code,
            "local_files_only": config.local_files_only,
        }
        quantization_config = _build_quantization_config(config=config)
        if quantization_config is not None:
            model_load_kwargs["quantization_config"] = quantization_config
        model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_load_kwargs)
        _maybe_crop_decoder_layers(model=model, max_decoder_layers=config.max_decoder_layers)
        model.eval()
        max_cache_len = _resolve_max_cache_len(
            model=model,
            requested_max_cache_len=config.max_cache_len,
            cache_implementation=config.cache_implementation,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            name=config.model_name,
            device=next(model.parameters()).device,
            cache_implementation=config.cache_implementation,
            max_cache_len=max_cache_len,
            compiled_forward=_build_compiled_forward(model=model, config=config),
            max_decoder_layers=config.max_decoder_layers,
            graph_runner=(
                _CudaGraphDecodeRunner(
                    model=model,
                    max_cache_len=max_cache_len,
                    max_graph_tokens=config.cuda_graph_max_tokens,
                    prefill_buckets=config.cuda_graph_prefill_buckets,
                )
                if config.cuda_graph_decode
                else None
            ),
        )

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def tokenizer_signature(self) -> str:
        vocab = self.tokenizer.get_vocab()
        payload = json.dumps(vocab, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def eos_token_id(self) -> int | None:
        return self.tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=False)

    @profiled("hf.adapter.start_session")
    def start_session(self, prefix_token_ids: Sequence[int]) -> HFModelSession:
        prefix = [int(token_id) for token_id in prefix_token_ids]
        if self.cache_implementation == "static" and self.max_cache_len is not None:
            if len(prefix) > self.max_cache_len:
                raise ValueError("Static cache max_cache_len is smaller than the prefix length.")
        if self.graph_runner is not None:
            if not prefix:
                raise ValueError("HFModelAdapter requires at least one token in the prefix.")
            state, logits = self.graph_runner.prefill(prefix)
            return HFModelSession(
                model=self.model,
                _device=self.device,
                _prefix_token_ids=prefix,
                _past_key_values=state,
                _current_logits=logits[-1],
                _cache_implementation=self.cache_implementation,
                _max_cache_len=self.max_cache_len,
                _next_cache_position=len(prefix),
                _compiled_forward=None,
                _graph_runner=self.graph_runner,
            )
        input_ids = prepare_input_ids(self.device, prefix)
        past_key_values = (
            _build_static_cache(self.model, max_cache_len=self.max_cache_len)
            if self.cache_implementation == "static"
            else None
        )
        outputs = forward_causal_lm(
            self.model,
            input_ids=input_ids,
            past_key_values=past_key_values,
            cache_position=prepare_cache_position(
                self.device,
                start=0,
                token_count=len(prefix),
            )
            if self.cache_implementation == "static"
            else None,
            keep_last_only=True,
        )
        return HFModelSession(
            model=self.model,
            _device=self.device,
            _prefix_token_ids=prefix,
            _past_key_values=outputs.past_key_values,
            _current_logits=_extract_next_token_logits(outputs.logits),
            _cache_implementation=self.cache_implementation,
            _max_cache_len=self.max_cache_len,
            _next_cache_position=len(prefix),
            _compiled_forward=self.compiled_forward,
        )

    @profiled("hf.adapter.next_token_logits")
    def next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        input_ids = prepare_input_ids(self.device, prefix_token_ids)
        outputs = forward_causal_lm(
            self.model,
            input_ids=input_ids,
            keep_last_only=True,
        )
        return _extract_next_token_logits(outputs.logits)

    @profiled("hf.adapter.full_forward_next_token_logits")
    def full_forward_next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        input_ids = prepare_input_ids(self.device, prefix_token_ids)
        outputs = forward_causal_lm(
            self.model,
            input_ids=input_ids,
            keep_last_only=False,
        )
        return _extract_next_token_logits(outputs.logits)


def _resolve_torch_dtype(value: str) -> str | torch.dtype:
    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if value not in mapping:
        raise ValueError(f"Unsupported torch dtype: {value}")
    return mapping[value]


def _build_quantization_config(*, config: HFModelConfig) -> Any | None:
    if config.quantization is None:
        return None
    if BitsAndBytesConfig is None:
        raise ImportError(
            "transformers BitsAndBytesConfig is unavailable in this environment. "
            "Leave `quantization: null` or install a compatible bitsandbytes stack."
        )
    if not _is_module_available("bitsandbytes"):
        raise ImportError(
            "HF draft quantization currently requires `bitsandbytes`, but it is not "
            "installed in the active specdec environment. On the current native Windows "
            "stack, keep `quantization: null` and prefer `max_decoder_layers` first."
        )
    if config.quantization == "bitsandbytes_8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    if config.quantization == "bitsandbytes_4bit":
        return BitsAndBytesConfig(load_in_4bit=True)
    raise ValueError(f"Unsupported quantization mode: {config.quantization}")


@profiled("hf.crop_decoder_layers")
def _maybe_crop_decoder_layers(*, model: Any, max_decoder_layers: int | None) -> None:
    if max_decoder_layers is None:
        return
    parent_module, attr_name, layers = _resolve_decoder_layers_container(model)
    total_layers = len(layers)
    if max_decoder_layers > total_layers:
        raise ValueError(
            "max_decoder_layers exceeds the model's available decoder layers: "
            f"requested={max_decoder_layers}, available={total_layers}."
        )
    if max_decoder_layers == total_layers:
        return
    cropped_layers = torch.nn.ModuleList(list(layers[:max_decoder_layers]))
    setattr(parent_module, attr_name, cropped_layers)
    if hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = max_decoder_layers
    if hasattr(model.config, "num_layers"):
        model.config.num_layers = max_decoder_layers


def _resolve_decoder_layers_container(
    model: Any,
) -> tuple[Any, str, torch.nn.ModuleList]:
    candidate_paths = (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("backbone", "layers"),
    )
    for path in candidate_paths:
        parent_module = model
        for attr_name in path[:-1]:
            parent_module = getattr(parent_module, attr_name, None)
            if parent_module is None:
                break
        if parent_module is None:
            continue
        layers = getattr(parent_module, path[-1], None)
        if isinstance(layers, torch.nn.ModuleList):
            return parent_module, path[-1], layers
    raise ValueError(
        f"Model {type(model).__name__} does not expose a supported decoder layer container."
    )


def _is_module_available(module_name: str) -> bool:
    try:
        __import__(module_name)
    except ImportError:
        return False
    return True


@profiled("hf.prepare_input_ids")
def prepare_input_ids(device: torch.device, token_ids: Sequence[int]) -> torch.Tensor:
    if not token_ids:
        raise ValueError("HFModelAdapter requires at least one token in the prefix.")
    with profile_block("hf.prepare_input_ids.normalize"):
        normalized_token_ids = list(token_ids)
    with profile_block("hf.prepare_input_ids.tensor_alloc"):
        return torch.tensor([normalized_token_ids], device=device, dtype=torch.long)


@profiled("hf.prepare_cache_position")
def prepare_cache_position(
    device: torch.device,
    *,
    start: int,
    token_count: int,
) -> torch.Tensor:
    if token_count <= 0:
        raise ValueError("token_count must be > 0 for cache_position.")
    return torch.arange(start, start + token_count, device=device, dtype=torch.long)


@profiled("hf.forward_causal_lm")
def forward_causal_lm(
    model: Any,
    *,
    input_ids: torch.Tensor,
    past_key_values: Any | None = None,
    keep_last_only: bool = False,
    cache_position: torch.Tensor | None = None,
    forward_call: Any | None = None,
) -> Any:
    with profile_block("hf.forward_causal_lm.build_kwargs"):
        with profile_block("hf.forward_causal_lm.build_kwargs.base"):
            kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "use_cache": True,
            }
            if past_key_values is not None:
                kwargs["past_key_values"] = past_key_values
            if cache_position is not None:
                kwargs["cache_position"] = cache_position
        with profile_block("hf.forward_causal_lm.build_kwargs.logits_to_keep"):
            if _supports_logits_to_keep(type(model)):
                kwargs["logits_to_keep"] = 1 if keep_last_only else int(input_ids.shape[1])
    with torch.inference_mode():
        try:
            if isinstance(forward_call, _CudagraphsSingleTokenDecodeForward):
                with profile_block("hf.forward_causal_lm.cudagraphs_dispatch"):
                    return forward_call(**kwargs)
            with profile_block("hf.forward_causal_lm.model_call", synchronize_cuda=True):
                return (forward_call or model)(**kwargs)
        except Exception as exc:
            if forward_call is None:
                raise
            raise RuntimeError(
                "Compiled Hugging Face forward failed. Disable `compile_enabled` or "
                "fix the local torch.compile/Triton setup for this environment."
            ) from exc


@profiled("hf.extract_next_token_logits")
def _extract_next_token_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits[0, -1].detach()


@cache
def _supports_logits_to_keep(model_cls: type) -> bool:
    return "logits_to_keep" in inspect.signature(model_cls.forward).parameters


def _resolve_max_cache_len(
    *,
    model: Any,
    requested_max_cache_len: int | None,
    cache_implementation: str,
) -> int | None:
    if cache_implementation != "static":
        return None
    if requested_max_cache_len is not None:
        return requested_max_cache_len
    max_position_embeddings = getattr(model.config, "max_position_embeddings", None)
    if max_position_embeddings is None:
        raise ValueError(
            "Static cache requires `max_cache_len` when the model config does not expose "
            "`max_position_embeddings`."
        )
    return int(max_position_embeddings)


def _build_static_cache(model: Any, *, max_cache_len: int | None) -> Any:
    if StaticCache is None:
        raise ImportError("transformers StaticCache is unavailable in this environment.")
    if max_cache_len is None:
        raise ValueError("Static cache requires a resolved max_cache_len.")
    return StaticCache(config=model.config, max_cache_len=max_cache_len)


def _build_compiled_forward(*, model: Any, config: HFModelConfig) -> Any | None:
    if not config.compile_enabled:
        return None
    if CompileConfig is None:
        raise ImportError("transformers CompileConfig is unavailable in this environment.")
    if not hasattr(model, "get_compiled_call"):
        raise ValueError(f"Model {type(model).__name__} does not expose get_compiled_call().")
    compile_config = CompileConfig(
        fullgraph=config.compile_fullgraph,
        dynamic=config.compile_dynamic,
        backend=config.compile_backend,
        mode=_resolve_compile_mode(
            backend=config.compile_backend,
            requested_mode=config.compile_mode,
        ),
    )
    compiled_forward = model.get_compiled_call(compile_config)
    if config.compile_backend == "cudagraphs":
        return _build_cudagraphs_forward(model=model, compiled_forward=compiled_forward)
    return _wrap_compiled_forward(
        compiled_forward=compiled_forward,
        backend=config.compile_backend,
    )


def _is_static_cache(cache: Any) -> bool:
    if StaticCache is None:
        return False
    return isinstance(cache, StaticCache)


def _resolve_compile_mode(*, backend: str, requested_mode: str | None) -> str | None:
    # On this stack, only the inductor path meaningfully consumes `mode`.
    # Other backends either error (`cudagraphs`) or warn that the kwarg is ignored
    # (`aot_eager`), so normalize them to `None`.
    if backend not in _MODEFUL_TORCH_COMPILE_BACKENDS:
        return None
    return requested_mode


def _wrap_compiled_forward(*, compiled_forward: Any, backend: str) -> Any:
    if backend != "cudagraphs" or not callable(compiled_forward):
        return compiled_forward
    mark_step_begin = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
    if mark_step_begin is None:
        return compiled_forward

    @wraps(compiled_forward)
    def wrapped_forward(**kwargs: Any) -> Any:
        mark_step_begin()
        return compiled_forward(**kwargs)

    return wrapped_forward


def _build_cudagraphs_forward(*, model: Any, compiled_forward: Any) -> Any:
    return _CudagraphsSingleTokenDecodeForward(
        model=model,
        generic_forward=_wrap_compiled_forward(
            compiled_forward=compiled_forward,
            backend="cudagraphs",
        ),
        thin_forward=_build_thin_cudagraphs_decode_forward(model),
    )


def _build_thin_cudagraphs_decode_forward(model: Any) -> Any:
    def thin_forward(
        input_ids: torch.Tensor,
        past_key_values: Any,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, Any]:
        outputs = model.forward(
            input_ids=input_ids,
            use_cache=True,
            past_key_values=past_key_values,
            cache_position=cache_position,
            logits_to_keep=1,
            return_dict=False,
        )
        return _extract_logits_and_past_key_values(outputs)

    return torch.compile(
        thin_forward,
        backend="cudagraphs",
        fullgraph=False,
        dynamic=None,
    )


def _build_multi_token_cudagraphs_decode_forward(model: Any, *, token_count: int) -> Any:
    supports_logits_to_keep = _supports_logits_to_keep(type(model))

    def thin_forward(
        input_ids: torch.Tensor,
        past_key_values: Any,
        cache_position: torch.Tensor,
        logits_to_keep: int | None = None,
    ) -> tuple[torch.Tensor, Any]:
        if input_ids.shape[1] != token_count:
            raise ValueError(
                f"Expected input_ids sequence length {token_count}, got {input_ids.shape[1]}."
            )
        if logits_to_keep is not None and int(logits_to_keep) != token_count:
            raise ValueError(f"Expected logits_to_keep {token_count}, got {logits_to_keep}.")
        forward_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": True,
            "past_key_values": past_key_values,
            "cache_position": cache_position,
            "return_dict": False,
        }
        if supports_logits_to_keep:
            forward_kwargs["logits_to_keep"] = token_count
        outputs = model.forward(**forward_kwargs)
        return _extract_logits_and_past_key_values(outputs)

    return torch.compile(
        thin_forward,
        backend="cudagraphs",
        fullgraph=False,
        dynamic=None,
    )


@profiled("hf.extract_logits_and_past_key_values")
def _extract_logits_and_past_key_values(outputs: Any) -> tuple[torch.Tensor, Any]:
    if isinstance(outputs, tuple):
        if len(outputs) < 2:
            raise ValueError("Expected tuple outputs to contain logits and past_key_values.")
        return outputs[0], outputs[1]
    return outputs.logits, outputs.past_key_values


def _can_use_thin_cudagraphs_kwargs(kwargs: dict[str, Any]) -> bool:
    input_ids = kwargs.get("input_ids")
    cache_position = kwargs.get("cache_position")
    past_key_values = kwargs.get("past_key_values")
    if not isinstance(input_ids, torch.Tensor) or not isinstance(cache_position, torch.Tensor):
        return False
    if kwargs.get("use_cache") is not True:
        return False
    if kwargs.get("logits_to_keep") != 1:
        return False
    if input_ids.device.type != "cuda":
        return False
    if tuple(input_ids.shape) != (1, 1):
        return False
    if cache_position.numel() != 1:
        return False
    if not _is_static_cache(past_key_values):
        return False
    allowed_keys = {
        "input_ids",
        "use_cache",
        "past_key_values",
        "cache_position",
        "logits_to_keep",
    }
    return set(kwargs).issubset(allowed_keys)


def _resolve_static_cudagraphs_multi_token_count(kwargs: dict[str, Any]) -> int | None:
    input_ids = kwargs.get("input_ids")
    cache_position = kwargs.get("cache_position")
    past_key_values = kwargs.get("past_key_values")
    if not isinstance(input_ids, torch.Tensor) or not isinstance(cache_position, torch.Tensor):
        return None
    if kwargs.get("use_cache") is not True:
        return None
    if input_ids.device.type != "cuda":
        return None
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        return None
    token_count = int(input_ids.shape[1])
    if token_count <= 0:
        return None
    if cache_position.numel() != token_count:
        return None
    if not _is_static_cache(past_key_values):
        return None
    logits_to_keep = kwargs.get("logits_to_keep")
    if logits_to_keep is not None and int(logits_to_keep) != token_count:
        return None
    allowed_keys = {
        "input_ids",
        "use_cache",
        "past_key_values",
        "cache_position",
        "logits_to_keep",
    }
    if not set(kwargs).issubset(allowed_keys):
        return None
    return token_count
