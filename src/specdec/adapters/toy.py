from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from .base import ModelAdapter, ModelSession


@dataclass
class BigramModelSession(ModelSession):
    adapter: BigramModelAdapter
    _prefix_token_ids: list[int]
    _current_logits: torch.Tensor

    @property
    def prefix_token_ids(self) -> Sequence[int]:
        return self._prefix_token_ids

    @property
    def current_logits(self) -> torch.Tensor:
        return self._current_logits

    @property
    def supports_rewind(self) -> bool:
        return True

    def fork(self) -> BigramModelSession:
        return BigramModelSession(
            adapter=self.adapter,
            _prefix_token_ids=list(self._prefix_token_ids),
            _current_logits=self._current_logits.clone(),
        )

    def append_token(self, token_id: int) -> torch.Tensor:
        self._prefix_token_ids.append(int(token_id))
        self._current_logits = self.adapter._compute_next_token_logits(self._prefix_token_ids)
        return self._current_logits.clone()

    def rewind(self, *, prefix_length: int, current_logits: torch.Tensor) -> None:
        self._prefix_token_ids = self._prefix_token_ids[:prefix_length]
        self._current_logits = current_logits.clone()


@dataclass
class BigramModelAdapter(ModelAdapter):
    vocabulary: list[str]
    start_logits: torch.Tensor
    transition_logits: dict[int, torch.Tensor]
    eos_id: int | None = None
    name: str = "bigram-model"

    def __post_init__(self) -> None:
        self._token_to_id = {token: index for index, token in enumerate(self.vocabulary)}
        self.start_logits = self._as_vector(self.start_logits)
        self.transition_logits = {
            token_id: self._as_vector(logits) for token_id, logits in self.transition_logits.items()
        }
        if len(self._token_to_id) != len(self.vocabulary):
            raise ValueError("Vocabulary contains duplicate tokens.")

    @classmethod
    def from_probabilities(
        cls,
        *,
        vocabulary: Sequence[str],
        start_probabilities: Sequence[float],
        transition_probabilities: Mapping[str, Sequence[float]],
        eos_token: str | None = None,
        name: str = "bigram-model",
    ) -> BigramModelAdapter:
        vocab = list(vocabulary)
        token_to_id = {token: index for index, token in enumerate(vocab)}
        start_logits = _logits_from_probabilities(start_probabilities)
        transition_logits = {
            token_to_id[token]: _logits_from_probabilities(probabilities)
            for token, probabilities in transition_probabilities.items()
        }
        eos_id = token_to_id[eos_token] if eos_token is not None else None
        return cls(
            vocabulary=vocab,
            start_logits=start_logits,
            transition_logits=transition_logits,
            eos_id=eos_id,
            name=name,
        )

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def tokenizer_signature(self) -> str:
        payload = json.dumps(self.vocabulary, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def eos_token_id(self) -> int | None:
        return self.eos_id

    def encode(self, text: str) -> list[int]:
        text = text.strip()
        if not text:
            return []
        return [self._token_to_id[token] for token in text.split()]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(self.vocabulary[token_id] for token_id in token_ids)

    def next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        return self._compute_next_token_logits(prefix_token_ids)

    def start_session(self, prefix_token_ids: Sequence[int]) -> BigramModelSession:
        prefix = [int(token_id) for token_id in prefix_token_ids]
        return BigramModelSession(
            adapter=self,
            _prefix_token_ids=prefix,
            _current_logits=self._compute_next_token_logits(prefix),
        )

    def _compute_next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        if not prefix_token_ids:
            return self.start_logits.clone()
        last_token_id = int(prefix_token_ids[-1])
        if last_token_id not in self.transition_logits:
            raise KeyError(f"Missing transition logits for token id {last_token_id}.")
        return self.transition_logits[last_token_id].clone()

    def _as_vector(self, tensor_like: Sequence[float] | torch.Tensor) -> torch.Tensor:
        tensor = torch.as_tensor(tensor_like, dtype=torch.float64).flatten()
        if tensor.numel() != len(self.vocabulary):
            raise ValueError("Logits vector does not match vocabulary size.")
        return tensor


def _logits_from_probabilities(probabilities: Sequence[float]) -> torch.Tensor:
    vector = torch.as_tensor(probabilities, dtype=torch.float64).flatten()
    if torch.any(vector < 0):
        raise ValueError("Probabilities must be non-negative.")
    total = float(vector.sum().item())
    if total <= 0:
        raise ValueError("Probability vector must contain positive mass.")
    normalized = vector / total
    return torch.log(normalized)
