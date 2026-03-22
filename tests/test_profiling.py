import time

from specdec.profiling import profile_block, profiled, profiling_session


@profiled("tests.outer")
def _outer() -> str:
    time.sleep(0.01)
    _inner()
    with profile_block("tests.block"):
        time.sleep(0.005)
    return "ok"


@profiled("tests.inner")
def _inner() -> None:
    time.sleep(0.01)


def test_nested_profiling_tracks_total_and_self_time() -> None:
    with profiling_session(synchronize_cuda_by_default=False) as profiler:
        assert _outer() == "ok"

    payload = profiler.build_payload(total_wall_time_sec=0.03)
    stats = {item["name"]: item for item in payload["stats"]}

    assert stats["tests.outer"]["call_count"] == 1
    assert stats["tests.inner"]["call_count"] == 1
    assert stats["tests.block"]["call_count"] == 1
    assert stats["tests.outer"]["total_wall_time_sec"] > stats["tests.outer"]["self_wall_time_sec"]
    assert stats["tests.inner"]["total_wall_time_sec"] > 0
    assert stats["tests.block"]["self_wall_time_sec"] > 0


def test_profiled_functions_are_noops_without_active_profiler() -> None:
    assert _outer() == "ok"
