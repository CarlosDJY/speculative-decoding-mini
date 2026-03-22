from specdec.adapters.toy import BigramModelAdapter
from specdec.autoregressive import (
    generate_autoregressive_exact_result,
    generate_autoregressive_result,
    resolve_target_only_reference_kernel,
)
from specdec.config import DecodeConfig, SamplingConfig


def test_autoregressive_result_tracks_target_calls() -> None:
    model = BigramModelAdapter.from_probabilities(
        vocabulary=["A", "B", "<eos>"],
        start_probabilities=[1.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0],
            "B": [0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="autoregressive-toy",
    )

    result = generate_autoregressive_result(
        model,
        [],
        decode_config=DecodeConfig(gamma=2, max_new_tokens=5),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    assert result.generated_token_ids == [0, 1, 2]
    assert result.metrics.target_model_calls == 3
    assert result.metrics.draft_model_calls == 0
    assert result.metrics.tokens_per_target_call == 1.0


def test_autoregressive_exact_result_tracks_target_calls() -> None:
    model = BigramModelAdapter.from_probabilities(
        vocabulary=["A", "B", "<eos>"],
        start_probabilities=[1.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0],
            "B": [0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="autoregressive-toy-exact",
    )

    result = generate_autoregressive_exact_result(
        model,
        [],
        decode_config=DecodeConfig(gamma=2, max_new_tokens=5, target_verify_mode="cached_batched"),
        sampling_config=SamplingConfig(strategy="greedy"),
        seed=7,
    )

    assert result.generated_token_ids == [0, 1, 2]
    assert result.metrics.target_model_calls == 3
    assert result.metrics.draft_model_calls == 0
    assert result.metrics.tokens_per_target_call == 1.0


def test_cached_batched_target_only_routing_matches_exact_baseline() -> None:
    model = BigramModelAdapter.from_probabilities(
        vocabulary=["A", "B", "<eos>"],
        start_probabilities=[1.0, 0.0, 0.0],
        transition_probabilities={
            "A": [0.0, 1.0, 0.0],
            "B": [0.0, 0.0, 1.0],
            "<eos>": [0.0, 0.0, 1.0],
        },
        eos_token="<eos>",
        name="autoregressive-toy-routed",
    )
    decode_config = DecodeConfig(gamma=2, max_new_tokens=5, target_verify_mode="cached_batched")
    sampling_config = SamplingConfig(strategy="greedy")

    routed = generate_autoregressive_result(
        model,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )
    exact = generate_autoregressive_exact_result(
        model,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=7,
    )

    assert routed.generated_token_ids == exact.generated_token_ids
    assert routed.full_token_ids == exact.full_token_ids
    assert routed.text == exact.text


def test_cached_batched_resolves_to_exact_full_forward_baseline() -> None:
    decode_config = DecodeConfig(gamma=2, max_new_tokens=5, target_verify_mode="cached_batched")

    assert resolve_target_only_reference_kernel(decode_config) == "exact_full_forward"
