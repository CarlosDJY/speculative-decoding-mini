from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..profiling import profiled
from .base import ModelAdapter, ModelSession

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional dependency
    ort = None

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - optional dependency
    hf_hub_download = None

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover - optional dependency
    AutoTokenizer = None


@dataclass
class ONNXModelSession(ModelSession):
    adapter: ONNXModelAdapter
    _prefix_token_ids: list[int]
    _past_key_values: tuple[np.ndarray, ...]
    _current_logits: torch.Tensor

    @property
    def prefix_token_ids(self) -> Sequence[int]:
        return self._prefix_token_ids

    @property
    def current_logits(self) -> torch.Tensor:
        return self._current_logits

    @profiled("onnx.session.fork")
    def fork(self) -> ONNXModelSession:
        return ONNXModelSession(
            adapter=self.adapter,
            _prefix_token_ids=list(self._prefix_token_ids),
            _past_key_values=tuple(array.copy() for array in self._past_key_values),
            _current_logits=self._current_logits.clone(),
        )

    @profiled("onnx.session.append_token")
    def append_token(self, token_id: int) -> torch.Tensor:
        next_token_id = int(token_id)
        logits, past_key_values = self.adapter._run_tokens(
            [next_token_id],
            past_key_values=self._past_key_values,
        )
        self._prefix_token_ids.append(next_token_id)
        self._past_key_values = past_key_values
        self._current_logits = logits
        return self._current_logits


@dataclass
class ONNXModelAdapter(ModelAdapter):
    session: Any
    tokenizer: Any
    name: str
    onnx_model_filename: str
    provider_names: tuple[str, ...]
    layer_count: int
    attention_heads: int
    head_dim: int

    @classmethod
    @profiled("onnx.adapter.from_pretrained")
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        onnx_model_filename: str = "onnx/model_int8.onnx",
        tokenizer_repo_id: str | None = None,
        providers: Sequence[str] | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
    ) -> ONNXModelAdapter:
        if ort is None:
            raise ImportError(
                "onnxruntime is not installed. Install the optional ONNX spike stack first."
            )
        if hf_hub_download is None or AutoTokenizer is None:
            raise ImportError(
                "The ONNX adapter requires huggingface_hub and transformers."
            )

        resolved_providers = tuple(providers or ("CPUExecutionProvider",))
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=onnx_model_filename,
            repo_type="model",
            local_files_only=local_files_only,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_repo_id or repo_id,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        session = ort.InferenceSession(model_path, providers=list(resolved_providers))
        layer_count, attention_heads, head_dim = _infer_past_kv_layout(session)
        return cls(
            session=session,
            tokenizer=tokenizer,
            name=repo_id,
            onnx_model_filename=onnx_model_filename,
            provider_names=tuple(session.get_providers()),
            layer_count=layer_count,
            attention_heads=attention_heads,
            head_dim=head_dim,
        )

    @property
    def model_name(self) -> str:
        return f"{self.name}:{Path(self.onnx_model_filename).name}"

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

    @profiled("onnx.adapter.start_session")
    def start_session(self, prefix_token_ids: Sequence[int]) -> ONNXModelSession:
        prefix = [int(token_id) for token_id in prefix_token_ids]
        if not prefix:
            raise ValueError("ONNXModelAdapter.start_session requires a non-empty prefix.")
        logits, past_key_values = self._run_tokens(
            prefix,
            past_key_values=self._empty_past_key_values(),
        )
        return ONNXModelSession(
            adapter=self,
            _prefix_token_ids=prefix,
            _past_key_values=past_key_values,
            _current_logits=logits,
        )

    @profiled("onnx.adapter.next_token_logits")
    def next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        return self.start_session(prefix_token_ids).current_logits.clone()

    @profiled("onnx.adapter.full_forward_next_token_logits")
    def full_forward_next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        return self.next_token_logits(prefix_token_ids)

    @profiled("onnx.adapter.run_tokens")
    def _run_tokens(
        self,
        token_ids: Sequence[int],
        *,
        past_key_values: tuple[np.ndarray, ...],
    ) -> tuple[torch.Tensor, tuple[np.ndarray, ...]]:
        tokens = list(token_ids)
        if not tokens:
            raise ValueError("ONNX run requires at least one token.")

        input_ids = np.asarray([tokens], dtype=np.int64)
        past_length = 0 if not past_key_values else int(past_key_values[0].shape[2])
        total_length = past_length + len(tokens)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": np.ones((1, total_length), dtype=np.int64),
            "position_ids": np.arange(
                past_length,
                total_length,
                dtype=np.int64,
            )[None, :],
        }
        for layer_index in range(self.layer_count):
            feeds[f"past_key_values.{layer_index}.key"] = past_key_values[layer_index * 2]
            feeds[f"past_key_values.{layer_index}.value"] = past_key_values[
                layer_index * 2 + 1
            ]

        outputs = self.session.run(None, feeds)
        logits = torch.from_numpy(outputs[0][0, -1].copy())
        return logits, tuple(np.asarray(output) for output in outputs[1:])

    def _empty_past_key_values(self) -> tuple[np.ndarray, ...]:
        return tuple(
            np.zeros((1, self.attention_heads, 0, self.head_dim), dtype=np.float32)
            for _ in range(self.layer_count * 2)
        )


def _infer_past_kv_layout(session: Any) -> tuple[int, int, int]:
    key_inputs = []
    for input_meta in session.get_inputs():
        name = input_meta.name
        if not name.startswith("past_key_values.") or not name.endswith(".key"):
            continue
        layer_index = int(name.split(".")[1])
        key_inputs.append((layer_index, input_meta))
    if not key_inputs:
        raise ValueError("ONNX model does not expose past_key_values inputs.")
    key_inputs.sort(key=lambda item: item[0])
    first_shape = key_inputs[0][1].shape
    attention_heads = int(first_shape[1])
    head_dim = int(first_shape[3])
    return len(key_inputs), attention_heads, head_dim
