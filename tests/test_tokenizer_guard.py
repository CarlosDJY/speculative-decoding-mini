import pytest

from specdec.adapters.toy import BigramModelAdapter
from specdec.config import DecodeConfig, SamplingConfig
from specdec.decoder import SpeculativeDecoder
from specdec.exceptions import TokenizerMismatchError


def test_decoder_rejects_mismatched_tokenizers() -> None:
    draft = BigramModelAdapter.from_probabilities(
        vocabulary=["A", "B"],
        start_probabilities=[1.0, 0.0],
        transition_probabilities={
            "A": [1.0, 0.0],
            "B": [0.0, 1.0],
        },
        name="draft",
    )
    target = BigramModelAdapter.from_probabilities(
        vocabulary=["B", "A"],
        start_probabilities=[1.0, 0.0],
        transition_probabilities={
            "B": [1.0, 0.0],
            "A": [0.0, 1.0],
        },
        name="target",
    )

    with pytest.raises(TokenizerMismatchError):
        SpeculativeDecoder(
            draft,
            target,
            decode_config=DecodeConfig(),
            sampling_config=SamplingConfig(),
        )
