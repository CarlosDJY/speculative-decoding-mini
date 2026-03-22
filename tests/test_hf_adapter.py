from types import SimpleNamespace

import pytest
import torch

from specdec.adapters.hf import (
    _build_quantization_config,
    _maybe_crop_decoder_layers,
    _resolve_decoder_layers_container,
)
from specdec.config import HFModelConfig


class _DummyDecoderBackbone(torch.nn.Module):
    def __init__(self, layer_count: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1) for _ in range(layer_count)]
        )


class _DummyDecoderModel(torch.nn.Module):
    def __init__(self, layer_count: int) -> None:
        super().__init__()
        self.model = _DummyDecoderBackbone(layer_count)
        self.config = SimpleNamespace(num_hidden_layers=layer_count)


def test_crop_decoder_layers_trims_llama_like_stack_and_updates_config() -> None:
    model = _DummyDecoderModel(layer_count=4)

    _maybe_crop_decoder_layers(model=model, max_decoder_layers=2)

    assert len(model.model.layers) == 2
    assert model.config.num_hidden_layers == 2


def test_crop_decoder_layers_rejects_unsupported_model_shape() -> None:
    model = torch.nn.Linear(1, 1)

    with pytest.raises(ValueError, match="supported decoder layer container"):
        _resolve_decoder_layers_container(model)


def test_build_quantization_config_requires_bitsandbytes_when_requested() -> None:
    import specdec.adapters.hf as hf_module

    config = HFModelConfig(
        model_name="demo",
        quantization="bitsandbytes_8bit",
    )

    original = hf_module._is_module_available
    hf_module._is_module_available = lambda module_name: False
    with pytest.raises(ImportError, match="bitsandbytes"):
        _build_quantization_config(config=config)
    hf_module._is_module_available = original
