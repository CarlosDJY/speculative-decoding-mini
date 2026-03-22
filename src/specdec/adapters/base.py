from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch

from ..exceptions import TokenizerMismatchError


class ModelSession(ABC):
    @property
    @abstractmethod
    def prefix_token_ids(self) -> Sequence[int]:
        raise NotImplementedError

    @property
    def prefix_length(self) -> int:
        return len(self.prefix_token_ids)

    @property
    @abstractmethod
    def current_logits(self) -> torch.Tensor:
        raise NotImplementedError

    @property
    def supports_rewind(self) -> bool:
        return False

    @abstractmethod
    def fork(self) -> ModelSession:
        raise NotImplementedError

    @abstractmethod
    def append_token(self, token_id: int) -> torch.Tensor:
        raise NotImplementedError

    def append_tokens(self, token_ids: Sequence[int]) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for token_id in token_ids:
            outputs.append(self.append_token(int(token_id)))
        return outputs

    def append_tokens_call_count(self, token_ids: Sequence[int]) -> int:
        return len(list(token_ids))

    def rewind(self, *, prefix_length: int, current_logits: torch.Tensor) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support rewinding cached state."
        )


class ModelAdapter(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def tokenizer_signature(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def eos_token_id(self) -> int | None:
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        raise NotImplementedError

    @abstractmethod
    def start_session(self, prefix_token_ids: Sequence[int]) -> ModelSession:
        raise NotImplementedError

    def next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        return self.start_session(prefix_token_ids).current_logits.clone()

    def full_forward_next_token_logits(self, prefix_token_ids: Sequence[int]) -> torch.Tensor:
        return self.next_token_logits(prefix_token_ids)

    def next_token_logits_many(
        self,
        prefix_token_ids: Sequence[int],
        continuation_token_ids: Sequence[int],
        *,
        include_next_after_last: bool = True,
    ) -> list[torch.Tensor]:
        session = self.start_session(prefix_token_ids)
        continuation = list(continuation_token_ids)
        if not continuation:
            return [session.current_logits.clone()] if include_next_after_last else []

        outputs = [session.current_logits.clone()]
        advanced_outputs = session.append_tokens(continuation)
        if include_next_after_last:
            outputs.extend(logits.clone() for logits in advanced_outputs)
            return outputs
        outputs.extend(logits.clone() for logits in advanced_outputs[:-1])
        return outputs


def ensure_tokenizer_compatible(draft_model: ModelAdapter, target_model: ModelAdapter) -> None:
    if draft_model.tokenizer_signature != target_model.tokenizer_signature:
        raise TokenizerMismatchError(
            "Draft and target tokenizer signatures do not match. "
            f"draft={draft_model.model_name}, target={target_model.model_name}"
        )
