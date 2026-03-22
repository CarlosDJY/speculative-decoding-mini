from specdec.adapters.toy import BigramModelAdapter
from specdec.autoregressive import generate_autoregressive
from specdec.config import DecodeConfig, SamplingConfig
from specdec.decoder import SpeculativeDecoder


def test_when_draft_equals_target_sampling_matches_target_only() -> None:
    model = BigramModelAdapter.from_probabilities(
        vocabulary=["A", "B", "C", "<eos>"],
        start_probabilities=[0.40, 0.30, 0.30, 0.00],
        transition_probabilities={
            "A": [0.30, 0.30, 0.30, 0.10],
            "B": [0.25, 0.25, 0.25, 0.25],
            "C": [0.10, 0.20, 0.30, 0.40],
            "<eos>": [0.00, 0.00, 0.00, 1.00],
        },
        eos_token="<eos>",
        name="shared-model",
    )
    decode_config = DecodeConfig(gamma=2, max_new_tokens=5)
    sampling_config = SamplingConfig(strategy="multinomial", temperature=1.0)

    speculative = SpeculativeDecoder(
        model,
        model,
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=11,
    )
    speculative_ids = speculative.generate([]).generated_token_ids
    baseline_ids = generate_autoregressive(
        model,
        [],
        decode_config=decode_config,
        sampling_config=sampling_config,
        seed=11,
    )

    assert speculative_ids == baseline_ids
