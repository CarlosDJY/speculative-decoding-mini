from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from specdec.adapters.onnx import ONNXModelAdapter, _infer_past_kv_layout


@dataclass
class _FakeInputMeta:
    name: str
    shape: list[object]


class _FakeSession:
    def __init__(self) -> None:
        self._inputs = [
            _FakeInputMeta("input_ids", ["batch_size", "sequence_length"]),
            _FakeInputMeta("attention_mask", ["batch_size", "total_length"]),
            _FakeInputMeta("position_ids", ["batch_size", "sequence_length"]),
            _FakeInputMeta("past_key_values.0.key", ["batch_size", 3, "past_length", 64]),
            _FakeInputMeta("past_key_values.0.value", ["batch_size", 3, "past_length", 64]),
            _FakeInputMeta("past_key_values.1.key", ["batch_size", 3, "past_length", 64]),
            _FakeInputMeta("past_key_values.1.value", ["batch_size", 3, "past_length", 64]),
        ]

    def get_inputs(self):
        return self._inputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _, feeds):
        input_ids = feeds["input_ids"]
        seq_len = int(input_ids.shape[1])
        past_len = int(feeds["past_key_values.0.key"].shape[2])
        vocab_size = 16
        logits = np.zeros((1, seq_len, vocab_size), dtype=np.float32)
        next_id = int(input_ids[0, -1] % vocab_size)
        logits[0, -1, next_id] = 5.0
        present = []
        for layer_index in range(2):
            key = np.full((1, 3, past_len + seq_len, 64), layer_index + 1, dtype=np.float32)
            value = np.full((1, 3, past_len + seq_len, 64), layer_index + 11, dtype=np.float32)
            present.extend([key, value])
        return [logits, *present]


class _FakeTokenizer:
    eos_token_id = 15

    def get_vocab(self):
        return {"A": 0, "B": 1}

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(ch) % 16 for ch in text]

    def decode(self, token_ids, skip_special_tokens: bool = False):
        return ",".join(str(token_id) for token_id in token_ids)


def test_infer_past_kv_layout_reads_layer_count_and_head_shape() -> None:
    layer_count, attention_heads, head_dim = _infer_past_kv_layout(_FakeSession())

    assert layer_count == 2
    assert attention_heads == 3
    assert head_dim == 64


def test_onnx_adapter_start_session_and_append_token_update_state() -> None:
    adapter = ONNXModelAdapter(
        session=_FakeSession(),
        tokenizer=_FakeTokenizer(),
        name="demo",
        onnx_model_filename="onnx/model_int8.onnx",
        provider_names=("CPUExecutionProvider",),
        layer_count=2,
        attention_heads=3,
        head_dim=64,
    )

    session = adapter.start_session([1, 2, 3])

    assert session.prefix_token_ids == [1, 2, 3]
    assert session.current_logits.shape == torch.Size([16])

    updated_logits = session.append_token(4)

    assert session.prefix_token_ids == [1, 2, 3, 4]
    assert updated_logits.shape == torch.Size([16])
    assert int(torch.argmax(updated_logits).item()) == 4


def test_onnx_adapter_rejects_empty_start_session() -> None:
    adapter = ONNXModelAdapter(
        session=_FakeSession(),
        tokenizer=_FakeTokenizer(),
        name="demo",
        onnx_model_filename="onnx/model_int8.onnx",
        provider_names=("CPUExecutionProvider",),
        layer_count=2,
        attention_heads=3,
        head_dim=64,
    )

    with pytest.raises(ValueError, match="non-empty prefix"):
        adapter.start_session([])
