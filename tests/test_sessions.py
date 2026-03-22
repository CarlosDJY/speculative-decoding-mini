from types import SimpleNamespace

import torch

from specdec.adapters.hf import (
    HFModelSession,
    _build_compiled_forward,
    resolve_cudagraphs_decode_probe_handles,
)
from specdec.adapters.toy import BigramModelAdapter
from specdec.config import HFModelConfig
from specdec.profiling import profiling_session


def test_bigram_session_append_matches_stateless_logits() -> None:
    model = _build_model()
    session = model.start_session([])

    assert session.current_logits.tolist() == model.next_token_logits([]).tolist()

    first_logits = session.append_token(0)
    assert first_logits.tolist() == model.next_token_logits([0]).tolist()

    second_logits = session.append_token(1)
    assert second_logits.tolist() == model.next_token_logits([0, 1]).tolist()


def test_bigram_session_fork_is_independent() -> None:
    model = _build_model()
    session = model.start_session([])
    forked = session.fork()

    forked.append_token(0)

    assert list(session.prefix_token_ids) == []
    assert list(forked.prefix_token_ids) == [0]
    assert session.current_logits.tolist() == model.next_token_logits([]).tolist()
    assert forked.current_logits.tolist() == model.next_token_logits([0]).tolist()


def test_hf_static_cache_session_does_not_claim_rewind(monkeypatch) -> None:
    class FakeStaticCache:
        def crop(self, _prefix_length: int) -> None:
            return None

    monkeypatch.setattr("specdec.adapters.hf.StaticCache", FakeStaticCache)
    session = HFModelSession(
        model=None,
        _device=torch.device("cpu"),
        _prefix_token_ids=[],
        _past_key_values=FakeStaticCache(),
        _current_logits=torch.zeros(4),
        _cache_implementation="static",
        _max_cache_len=32,
        _next_cache_position=0,
        _compiled_forward=None,
    )

    assert session.supports_rewind is False


def test_hf_dynamic_cache_session_still_claims_rewind() -> None:
    class FakeDynamicCache:
        def crop(self, _prefix_length: int) -> None:
            return None

    session = HFModelSession(
        model=None,
        _device=torch.device("cpu"),
        _prefix_token_ids=[],
        _past_key_values=FakeDynamicCache(),
        _current_logits=torch.zeros(4),
        _cache_implementation="dynamic",
        _max_cache_len=None,
        _next_cache_position=0,
        _compiled_forward=None,
    )

    assert session.supports_rewind is True


def test_build_compiled_forward_normalizes_cudagraphs_mode(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    class FakeModel:
        def get_compiled_call(self, compile_config: object) -> str:
            captured["compile_config"] = compile_config
            return "compiled"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: lambda *_args: ("thin_logits", "thin_cache"),
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode="reduce-overhead",
        ),
    )

    assert callable(compiled)
    assert captured["kwargs"] == {
        "fullgraph": False,
        "dynamic": None,
        "backend": "cudagraphs",
        "mode": None,
    }


def test_build_compiled_forward_marks_cudagraphs_step_begin(monkeypatch) -> None:
    events: list[tuple[str, object | None]] = []

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            events.append(("compile_config", kwargs))

    class FakeModel:
        def get_compiled_call(self, compile_config: object):
            events.append(("get_compiled_call", compile_config))

            def compiled_forward(**kwargs: object) -> str:
                events.append(("compiled_forward", kwargs))
                return "ok"

            return compiled_forward

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: lambda *_args: ("thin_logits", "thin_cache"),
    )
    monkeypatch.setattr("specdec.adapters.hf._can_use_thin_cudagraphs_kwargs", lambda _: False)
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: events.append(("mark_step_begin", None)),
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    assert compiled(input_ids="tokens") == "ok"
    assert events[-2:] == [
        ("mark_step_begin", None),
        ("compiled_forward", {"input_ids": "tokens"}),
    ]


def test_build_compiled_forward_uses_thin_cudagraphs_decode_path(monkeypatch) -> None:
    events: list[tuple[str, object | None]] = []

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            events.append(("compile_config", kwargs))

    class FakeModel:
        def get_compiled_call(self, compile_config: object):
            events.append(("get_compiled_call", compile_config))

            def compiled_forward(**kwargs: object) -> str:
                events.append(("compiled_forward", kwargs))
                return "generic"

            return compiled_forward

    def fake_thin_forward(
        input_ids: torch.Tensor,
        past_key_values: object,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, str]:
        events.append(("thin_forward", past_key_values))
        return input_ids.float(), "thin_cache"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: fake_thin_forward,
    )
    monkeypatch.setattr("specdec.adapters.hf._can_use_thin_cudagraphs_kwargs", lambda _: True)
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: events.append(("mark_step_begin", None)),
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    output = compiled(
        input_ids=torch.tensor([[7]], dtype=torch.long),
        past_key_values="pkv",
        cache_position=torch.tensor([3], dtype=torch.long),
        use_cache=True,
        logits_to_keep=1,
    )

    assert torch.equal(output.logits, torch.tensor([[7.0]]))
    assert output.past_key_values == "thin_cache"
    assert ("thin_forward", "pkv") in events
    assert not any(name == "compiled_forward" for name, _ in events)


def test_resolve_cudagraphs_decode_probe_handles_exposes_generic_and_thin(monkeypatch) -> None:
    class FakeCompileConfig:
        def __init__(self, **_kwargs: object) -> None:
            return None

    class FakeModel:
        def get_compiled_call(self, _compile_config: object):
            def compiled_forward(**kwargs: object) -> str:
                return f"generic:{kwargs['past_key_values']}"

            return compiled_forward

    def fake_thin_forward(
        input_ids: torch.Tensor,
        past_key_values: object,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, str]:
        return input_ids.float(), f"thin:{past_key_values}:{cache_position.numel()}"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: fake_thin_forward,
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    handles = resolve_cudagraphs_decode_probe_handles(compiled)

    assert handles is not None
    generic_output = handles["generic_forward"](
        input_ids=torch.tensor([[7]], dtype=torch.long),
        use_cache=True,
        past_key_values="pkv",
        cache_position=torch.tensor([3], dtype=torch.long),
        logits_to_keep=1,
    )
    thin_logits, thin_cache = handles["thin_forward"](
        torch.tensor([[7]], dtype=torch.long),
        "pkv",
        torch.tensor([3], dtype=torch.long),
    )

    assert generic_output == "generic:pkv"
    assert torch.equal(thin_logits, torch.tensor([[7.0]]))
    assert thin_cache == "thin:pkv:1"


def test_thin_cudagraphs_decode_path_falls_back_to_generic_on_failure(monkeypatch) -> None:
    events: list[tuple[str, object | None]] = []

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            events.append(("compile_config", kwargs))

    class FakeModel:
        def get_compiled_call(self, compile_config: object):
            events.append(("get_compiled_call", compile_config))

            def compiled_forward(**kwargs: object) -> str:
                events.append(("compiled_forward", kwargs))
                return "generic"

            return compiled_forward

    def failing_thin_forward(*_args: object) -> tuple[torch.Tensor, object]:
        events.append(("thin_forward", None))
        raise RuntimeError("boom")

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: failing_thin_forward,
    )
    monkeypatch.setattr("specdec.adapters.hf._can_use_thin_cudagraphs_kwargs", lambda _: True)
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: events.append(("mark_step_begin", None)),
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    assert (
        compiled(
            input_ids=torch.tensor([[7]], dtype=torch.long),
            past_key_values="pkv",
            cache_position=torch.tensor([3], dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
        )
        == "generic"
    )
    assert (
        compiled(
            input_ids=torch.tensor([[8]], dtype=torch.long),
            past_key_values="pkv",
            cache_position=torch.tensor([4], dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
        )
        == "generic"
    )
    assert [name for name, _ in events].count("thin_forward") == 1
    assert [name for name, _ in events].count("compiled_forward") == 2


def test_build_compiled_forward_uses_multi_token_cudagraphs_decode_path(monkeypatch) -> None:
    events: list[tuple[str, object | None]] = []

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            events.append(("compile_config", kwargs))

    class FakeModel:
        def get_compiled_call(self, compile_config: object):
            events.append(("get_compiled_call", compile_config))

            def compiled_forward(**kwargs: object) -> str:
                events.append(("compiled_forward", kwargs))
                return "generic"

            return compiled_forward

    def fake_multi_forward(
        input_ids: torch.Tensor,
        past_key_values: object,
        cache_position: torch.Tensor,
        logits_to_keep: int | None = None,
    ) -> tuple[torch.Tensor, str]:
        assert logits_to_keep == 3
        events.append(("multi_forward", past_key_values))
        return input_ids.float(), "multi_cache"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: lambda *_args: ("thin_logits", "thin_cache"),
    )
    monkeypatch.setattr(
        "specdec.adapters.hf._build_multi_token_cudagraphs_decode_forward",
        lambda _model, *, token_count: fake_multi_forward,
    )
    monkeypatch.setattr("specdec.adapters.hf._can_use_thin_cudagraphs_kwargs", lambda _: False)
    monkeypatch.setattr(
        "specdec.adapters.hf._resolve_static_cudagraphs_multi_token_count",
        lambda _kwargs: 3,
    )
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: events.append(("mark_step_begin", None)),
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    output = compiled(
        input_ids=torch.tensor([[7, 8, 9]], dtype=torch.long),
        past_key_values="pkv",
        cache_position=torch.tensor([3, 4, 5], dtype=torch.long),
        use_cache=True,
        logits_to_keep=3,
    )

    assert torch.equal(output.logits, torch.tensor([[7.0, 8.0, 9.0]]))
    assert output.past_key_values == "multi_cache"
    assert ("multi_forward", "pkv") in events
    assert not any(name == "compiled_forward" for name, _ in events)


def test_multi_token_cudagraphs_path_falls_back_to_eager_on_generic_failure(
    monkeypatch,
) -> None:
    events: list[tuple[str, object | None]] = []

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            events.append(("compile_config", kwargs))

    class FakeModel:
        def get_compiled_call(self, compile_config: object):
            events.append(("get_compiled_call", compile_config))

            def compiled_forward(**kwargs: object) -> str:
                events.append(("compiled_forward", kwargs))
                raise RuntimeError("generic boom")

            return compiled_forward

        def __call__(self, **kwargs: object) -> str:
            events.append(("eager_forward", kwargs))
            return "eager"

    def failing_multi_forward(*_args: object) -> tuple[torch.Tensor, object]:
        events.append(("multi_forward", None))
        raise RuntimeError("multi boom")

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)
    monkeypatch.setattr(
        "specdec.adapters.hf._build_thin_cudagraphs_decode_forward",
        lambda _model: lambda *_args: ("thin_logits", "thin_cache"),
    )
    monkeypatch.setattr(
        "specdec.adapters.hf._build_multi_token_cudagraphs_decode_forward",
        lambda _model, *, token_count: failing_multi_forward,
    )
    monkeypatch.setattr("specdec.adapters.hf._can_use_thin_cudagraphs_kwargs", lambda _: False)
    monkeypatch.setattr(
        "specdec.adapters.hf._resolve_static_cudagraphs_multi_token_count",
        lambda _kwargs: 3,
    )
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: events.append(("mark_step_begin", None)),
    )

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="cudagraphs",
            compile_mode=None,
        ),
    )

    assert (
        compiled(
            input_ids=torch.tensor([[7, 8, 9]], dtype=torch.long),
            past_key_values="pkv",
            cache_position=torch.tensor([3, 4, 5], dtype=torch.long),
            use_cache=True,
            logits_to_keep=3,
        )
        == "eager"
    )
    assert [name for name, _ in events].count("multi_forward") == 1
    assert [name for name, _ in events].count("compiled_forward") == 1
    assert [name for name, _ in events].count("eager_forward") == 1


def test_build_compiled_forward_normalizes_aot_eager_mode(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    class FakeModel:
        def get_compiled_call(self, compile_config: object) -> str:
            captured["compile_config"] = compile_config
            return "compiled"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="aot_eager",
            compile_mode="reduce-overhead",
        ),
    )

    assert compiled == "compiled"
    assert captured["kwargs"] == {
        "fullgraph": False,
        "dynamic": None,
        "backend": "aot_eager",
        "mode": None,
    }


def test_build_compiled_forward_preserves_mode_for_inductor(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeCompileConfig:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    class FakeModel:
        def get_compiled_call(self, compile_config: object) -> str:
            captured["compile_config"] = compile_config
            return "compiled"

    monkeypatch.setattr("specdec.adapters.hf.CompileConfig", FakeCompileConfig)

    compiled = _build_compiled_forward(
        model=FakeModel(),
        config=HFModelConfig(
            model_name="demo",
            cache_implementation="static",
            compile_enabled=True,
            compile_backend="inductor",
            compile_mode="reduce-overhead",
        ),
    )

    assert compiled == "compiled"
    assert captured["kwargs"] == {
        "fullgraph": False,
        "dynamic": None,
        "backend": "inductor",
        "mode": "reduce-overhead",
    }


def test_hf_append_token_profile_breakdown_includes_internal_phases() -> None:
    class FakeModel:
        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            use_cache: bool,
            logits_to_keep: int | None = None,
            **_kwargs: object,
        ) -> SimpleNamespace:
            assert use_cache is True
            assert logits_to_keep == 1
            seq_len = input_ids.shape[1]
            logits = torch.arange(seq_len * 4, dtype=torch.float32).reshape(1, seq_len, 4)
            return SimpleNamespace(logits=logits, past_key_values="next-cache")

        __call__ = forward

    session = HFModelSession(
        model=FakeModel(),
        _device=torch.device("cpu"),
        _prefix_token_ids=[1, 2],
        _past_key_values="cache",
        _current_logits=torch.zeros(4),
        _cache_implementation="dynamic",
        _max_cache_len=None,
        _next_cache_position=2,
        _compiled_forward=None,
    )

    with profiling_session(synchronize_cuda_by_default=False) as profiler:
        session.append_token(3)

    stats = {item["name"] for item in profiler.build_payload(total_wall_time_sec=0.01)["stats"]}
    assert {
        "hf.session.append_token",
        "hf.session.append_token.prepare",
        "hf.session.append_token.cache_position",
        "hf.session.append_token.forward",
        "hf.session.append_token.commit",
        "hf.forward_causal_lm",
        "hf.forward_causal_lm.build_kwargs",
        "hf.forward_causal_lm.build_kwargs.base",
        "hf.forward_causal_lm.build_kwargs.logits_to_keep",
        "hf.forward_causal_lm.model_call",
        "hf.prepare_input_ids",
        "hf.prepare_input_ids.normalize",
        "hf.prepare_input_ids.tensor_alloc",
        "hf.extract_next_token_logits",
    }.issubset(stats)


def test_hf_append_tokens_profile_breakdown_includes_materialization_phase() -> None:
    class FakeModel:
        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            use_cache: bool,
            logits_to_keep: int | None = None,
            **_kwargs: object,
        ) -> SimpleNamespace:
            assert use_cache is True
            assert logits_to_keep == input_ids.shape[1]
            seq_len = input_ids.shape[1]
            logits = torch.arange(seq_len * 4, dtype=torch.float32).reshape(1, seq_len, 4)
            return SimpleNamespace(logits=logits, past_key_values="next-cache")

        __call__ = forward

    session = HFModelSession(
        model=FakeModel(),
        _device=torch.device("cpu"),
        _prefix_token_ids=[1, 2],
        _past_key_values="cache",
        _current_logits=torch.zeros(4),
        _cache_implementation="dynamic",
        _max_cache_len=None,
        _next_cache_position=2,
        _compiled_forward=None,
    )

    with profiling_session(synchronize_cuda_by_default=False) as profiler:
        rows = session.append_tokens([3, 4])

    assert len(rows) == 2
    stats = {item["name"] for item in profiler.build_payload(total_wall_time_sec=0.01)["stats"]}
    assert {
        "hf.session.append_tokens",
        "hf.session.append_tokens.normalize",
        "hf.session.append_tokens.prepare",
        "hf.session.append_tokens.cache_position",
        "hf.session.append_tokens.forward",
        "hf.session.append_tokens.materialize_logits",
        "hf.session.append_tokens.materialize_logits.slice_detach",
        "hf.session.append_tokens.materialize_logits.unbind_rows",
        "hf.session.append_tokens.commit",
        "hf.forward_causal_lm",
        "hf.forward_causal_lm.build_kwargs",
        "hf.forward_causal_lm.build_kwargs.base",
        "hf.forward_causal_lm.build_kwargs.logits_to_keep",
        "hf.forward_causal_lm.model_call",
        "hf.prepare_input_ids.normalize",
        "hf.prepare_input_ids.tensor_alloc",
    }.issubset(stats)


def _build_model() -> BigramModelAdapter:
    return BigramModelAdapter.from_probabilities(
        vocabulary=["A", "B", "<eos>"],
        start_probabilities=[1.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0],
            "B": [0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="session-toy",
    )
