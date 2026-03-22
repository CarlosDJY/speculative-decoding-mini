from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
from typing import ParamSpec, TypeVar

import torch

P = ParamSpec("P")
R = TypeVar("R")


@dataclass
class ProfileStat:
    name: str
    call_count: int = 0
    total_wall_time_sec: float = 0.0
    self_wall_time_sec: float = 0.0
    min_wall_time_sec: float | None = None
    max_wall_time_sec: float = 0.0

    def record(self, *, elapsed_sec: float, self_elapsed_sec: float) -> None:
        self.call_count += 1
        self.total_wall_time_sec += elapsed_sec
        self.self_wall_time_sec += self_elapsed_sec
        if self.min_wall_time_sec is None or elapsed_sec < self.min_wall_time_sec:
            self.min_wall_time_sec = elapsed_sec
        if elapsed_sec > self.max_wall_time_sec:
            self.max_wall_time_sec = elapsed_sec

    def to_payload(self, *, total_wall_time_sec: float) -> dict:
        avg_wall_time_sec = self.total_wall_time_sec / self.call_count
        avg_self_time_sec = self.self_wall_time_sec / self.call_count
        return {
            **asdict(self),
            "avg_wall_time_sec": avg_wall_time_sec,
            "avg_self_wall_time_sec": avg_self_time_sec,
            "share_of_wall_time": (
                self.total_wall_time_sec / total_wall_time_sec if total_wall_time_sec > 0 else 0.0
            ),
            "share_of_self_time": (
                self.self_wall_time_sec / total_wall_time_sec if total_wall_time_sec > 0 else 0.0
            ),
        }


@dataclass
class _ProfileFrame:
    name: str
    started_at: float
    child_time_sec: float = 0.0


class PerformanceProfiler:
    def __init__(self, *, synchronize_cuda_by_default: bool = False) -> None:
        self.synchronize_cuda_by_default = synchronize_cuda_by_default
        self._stats: dict[str, ProfileStat] = {}
        self._stack: list[_ProfileFrame] = []

    @contextmanager
    def measure(self, name: str, *, synchronize_cuda: bool | None = None) -> Iterator[None]:
        use_cuda_sync = (
            self.synchronize_cuda_by_default if synchronize_cuda is None else synchronize_cuda
        )
        if use_cuda_sync:
            _synchronize_cuda()
        started_at = time.perf_counter()
        frame = _ProfileFrame(name=name, started_at=started_at)
        self._stack.append(frame)
        try:
            yield
        finally:
            if use_cuda_sync:
                _synchronize_cuda()
            elapsed_sec = time.perf_counter() - started_at
            finished = self._stack.pop()
            self_elapsed_sec = max(0.0, elapsed_sec - finished.child_time_sec)
            stat = self._stats.setdefault(name, ProfileStat(name=name))
            stat.record(elapsed_sec=elapsed_sec, self_elapsed_sec=self_elapsed_sec)
            if self._stack:
                self._stack[-1].child_time_sec += elapsed_sec

    def build_payload(self, *, total_wall_time_sec: float) -> dict:
        stats = sorted(
            self._stats.values(),
            key=lambda item: (item.self_wall_time_sec, item.total_wall_time_sec),
            reverse=True,
        )
        return {
            "synchronize_cuda_by_default": self.synchronize_cuda_by_default,
            "total_wall_time_sec": total_wall_time_sec,
            "stats": [
                stat.to_payload(total_wall_time_sec=total_wall_time_sec) for stat in stats
            ],
        }


_ACTIVE_PROFILER: ContextVar[PerformanceProfiler | None] = ContextVar(
    "specdec_active_profiler",
    default=None,
)


def get_active_profiler() -> PerformanceProfiler | None:
    return _ACTIVE_PROFILER.get()


@contextmanager
def profiling_session(
    *,
    synchronize_cuda_by_default: bool = False,
) -> Iterator[PerformanceProfiler]:
    profiler = PerformanceProfiler(
        synchronize_cuda_by_default=synchronize_cuda_by_default,
    )
    token = _ACTIVE_PROFILER.set(profiler)
    try:
        yield profiler
    finally:
        _ACTIVE_PROFILER.reset(token)


@contextmanager
def profile_block(name: str, *, synchronize_cuda: bool | None = None) -> Iterator[None]:
    profiler = get_active_profiler()
    if profiler is None:
        yield
        return
    with profiler.measure(name, synchronize_cuda=synchronize_cuda):
        yield


def profiled(
    name: str,
    *,
    synchronize_cuda: bool | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            profiler = get_active_profiler()
            if profiler is None:
                return func(*args, **kwargs)
            with profiler.measure(name, synchronize_cuda=synchronize_cuda):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def _synchronize_cuda() -> None:
    if not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_index)
