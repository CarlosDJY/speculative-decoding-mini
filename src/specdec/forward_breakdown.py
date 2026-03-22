from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ForwardModuleProbeStat:
    name: str
    call_count: int
    total_wall_time_sec: float
    avg_wall_time_sec: float
    min_wall_time_sec: float
    max_wall_time_sec: float
    share_of_total_measured_sec: float


@dataclass
class _MutableForwardModuleProbeStat:
    call_count: int = 0
    total_wall_time_sec: float = 0.0
    min_wall_time_sec: float | None = None
    max_wall_time_sec: float = 0.0

    def record(self, elapsed_sec: float) -> None:
        self.call_count += 1
        self.total_wall_time_sec += elapsed_sec
        if self.min_wall_time_sec is None or elapsed_sec < self.min_wall_time_sec:
            self.min_wall_time_sec = elapsed_sec
        if elapsed_sec > self.max_wall_time_sec:
            self.max_wall_time_sec = elapsed_sec

    def merge(self, other: _MutableForwardModuleProbeStat) -> None:
        self.call_count += other.call_count
        self.total_wall_time_sec += other.total_wall_time_sec
        if other.min_wall_time_sec is not None and (
            self.min_wall_time_sec is None or other.min_wall_time_sec < self.min_wall_time_sec
        ):
            self.min_wall_time_sec = other.min_wall_time_sec
        if other.max_wall_time_sec > self.max_wall_time_sec:
            self.max_wall_time_sec = other.max_wall_time_sec

    def freeze(self, *, name: str, total_measured_sec: float) -> ForwardModuleProbeStat:
        if self.call_count <= 0:
            raise ValueError("Cannot freeze an empty module timing stat.")
        return ForwardModuleProbeStat(
            name=name,
            call_count=self.call_count,
            total_wall_time_sec=self.total_wall_time_sec,
            avg_wall_time_sec=self.total_wall_time_sec / self.call_count,
            min_wall_time_sec=float(self.min_wall_time_sec or 0.0),
            max_wall_time_sec=self.max_wall_time_sec,
            share_of_total_measured_sec=(
                self.total_wall_time_sec / total_measured_sec if total_measured_sec > 0 else 0.0
            ),
        )


class ForwardModuleTimingRecorder:
    def __init__(
        self,
        module_targets: Sequence[tuple[str, Any]],
        *,
        synchronize_cuda_per_module: bool,
    ) -> None:
        self._module_targets = list(module_targets)
        self._synchronize_cuda_per_module = synchronize_cuda_per_module
        self._handles = []
        self._started_at_by_name: dict[str, list[float]] = {}
        self._stats_by_name: dict[str, _MutableForwardModuleProbeStat] = {}

    def __enter__(self) -> ForwardModuleTimingRecorder:
        for name, module in self._module_targets:
            self._handles.append(module.register_forward_pre_hook(self._build_pre_hook(name)))
            self._handles.append(module.register_forward_hook(self._build_post_hook(name)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._started_at_by_name.clear()

    def _build_pre_hook(self, name: str):
        def hook(*_args: object) -> None:
            if self._synchronize_cuda_per_module:
                synchronize_cuda()
            self._started_at_by_name.setdefault(name, []).append(time.perf_counter())

        return hook

    def _build_post_hook(self, name: str):
        def hook(*_args: object) -> None:
            if self._synchronize_cuda_per_module:
                synchronize_cuda()
            started_stack = self._started_at_by_name.get(name)
            if not started_stack:
                return
            started_at = started_stack.pop()
            elapsed_sec = time.perf_counter() - started_at
            self._stats_by_name.setdefault(name, _MutableForwardModuleProbeStat()).record(
                elapsed_sec
            )

        return hook

    def build_stats(self) -> list[ForwardModuleProbeStat]:
        total_measured_sec = sum(
            stat.total_wall_time_sec for stat in self._stats_by_name.values()
        )
        return [
            stat.freeze(name=name, total_measured_sec=total_measured_sec)
            for name, stat in sorted(
                self._stats_by_name.items(),
                key=lambda item: item[1].total_wall_time_sec,
                reverse=True,
            )
        ]


_ACTIVE_FORWARD_BREAKDOWN_LABEL: ContextVar[str | None] = ContextVar(
    "specdec_active_forward_breakdown_label",
    default=None,
)


@contextmanager
def forward_breakdown_scope(label: str) -> Iterator[None]:
    token = _ACTIVE_FORWARD_BREAKDOWN_LABEL.set(label)
    try:
        yield
    finally:
        _ACTIVE_FORWARD_BREAKDOWN_LABEL.reset(token)


class LabeledForwardModuleTimingRecorder:
    def __init__(
        self,
        module_targets: Sequence[tuple[str, Any]],
        *,
        synchronize_cuda_per_module: bool,
    ) -> None:
        self._module_targets = list(module_targets)
        self._synchronize_cuda_per_module = synchronize_cuda_per_module
        self._handles = []
        self._started_at_by_key: dict[tuple[str, str], list[float]] = {}
        self._stats_by_label: dict[str, dict[str, _MutableForwardModuleProbeStat]] = {}

    def __enter__(self) -> LabeledForwardModuleTimingRecorder:
        for name, module in self._module_targets:
            self._handles.append(module.register_forward_pre_hook(self._build_pre_hook(name)))
            self._handles.append(module.register_forward_hook(self._build_post_hook(name)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._started_at_by_key.clear()

    def _build_pre_hook(self, name: str):
        def hook(*_args: object) -> None:
            label = _ACTIVE_FORWARD_BREAKDOWN_LABEL.get()
            if label is None:
                return
            if self._synchronize_cuda_per_module:
                synchronize_cuda()
            self._started_at_by_key.setdefault((label, name), []).append(time.perf_counter())

        return hook

    def _build_post_hook(self, name: str):
        def hook(*_args: object) -> None:
            label = _ACTIVE_FORWARD_BREAKDOWN_LABEL.get()
            if label is None:
                return
            if self._synchronize_cuda_per_module:
                synchronize_cuda()
            started_stack = self._started_at_by_key.get((label, name))
            if not started_stack:
                return
            started_at = started_stack.pop()
            elapsed_sec = time.perf_counter() - started_at
            stats_by_name = self._stats_by_label.setdefault(label, {})
            stats_by_name.setdefault(name, _MutableForwardModuleProbeStat()).record(elapsed_sec)

        return hook

    def build_stats_by_label(self) -> dict[str, list[ForwardModuleProbeStat]]:
        results: dict[str, list[ForwardModuleProbeStat]] = {}
        for label, stats_by_name in self._stats_by_label.items():
            total_measured_sec = sum(stat.total_wall_time_sec for stat in stats_by_name.values())
            results[label] = [
                stat.freeze(name=name, total_measured_sec=total_measured_sec)
                for name, stat in sorted(
                    stats_by_name.items(),
                    key=lambda item: item[1].total_wall_time_sec,
                    reverse=True,
                )
            ]
        return results


def aggregate_forward_module_probe_stats(
    module_stats: Sequence[ForwardModuleProbeStat],
) -> list[ForwardModuleProbeStat]:
    grouped: dict[str, _MutableForwardModuleProbeStat] = {}
    for stat in module_stats:
        group_name = "decoder_layers_total" if stat.name.startswith("layers.") else stat.name
        grouped.setdefault(group_name, _MutableForwardModuleProbeStat()).merge(
            _MutableForwardModuleProbeStat(
                call_count=stat.call_count,
                total_wall_time_sec=stat.total_wall_time_sec,
                min_wall_time_sec=stat.min_wall_time_sec,
                max_wall_time_sec=stat.max_wall_time_sec,
            )
        )
    total_measured_sec = sum(stat.total_wall_time_sec for stat in grouped.values())
    return [
        stat.freeze(name=name, total_measured_sec=total_measured_sec)
        for name, stat in sorted(
            grouped.items(),
            key=lambda item: item[1].total_wall_time_sec,
            reverse=True,
        )
    ]


def resolve_forward_breakdown_targets(model: Any) -> list[tuple[str, Any]]:
    backbone = resolve_module_path(model, "model") or resolve_module_path(model, "transformer")
    if backbone is None:
        return []

    targets: list[tuple[str, Any]] = []
    for name, path in (("embed_tokens", "embed_tokens"), ("embed_tokens", "wte")):
        module = resolve_module_path(backbone, path)
        if module is not None and all(existing_name != name for existing_name, _ in targets):
            targets.append((name, module))

    layers = resolve_module_path(backbone, "layers") or resolve_module_path(backbone, "h")
    if layers is not None:
        for index, layer in enumerate(layers):
            targets.append((f"layers.{index}", layer))

    for name, path in (("norm", "norm"), ("norm", "ln_f")):
        module = resolve_module_path(backbone, path)
        if module is not None and all(existing_name != name for existing_name, _ in targets):
            targets.append((name, module))

    lm_head = resolve_module_path(model, "lm_head")
    if lm_head is not None:
        targets.append(("lm_head", lm_head))
    return targets


def resolve_module_path(root: Any, dotted_path: str) -> Any | None:
    current = root
    for segment in dotted_path.split("."):
        if not hasattr(current, segment):
            return None
        current = getattr(current, segment)
    return current


def synchronize_cuda() -> None:
    if not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_index)
