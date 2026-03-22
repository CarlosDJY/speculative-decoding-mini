from __future__ import annotations

import math

import torch

from .config import SamplingConfig
from .exceptions import InvalidProbabilityError
from .profiling import profiled


class Sampler:
    def __init__(self, config: SamplingConfig, *, seed: int | None = None) -> None:
        self.config = config
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(seed)

    @profiled("sampling.distribution_from_logits")
    def distribution_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        vector = logits.detach().to(dtype=torch.float64, device="cpu").flatten()
        if vector.numel() == 0:
            raise InvalidProbabilityError("Logits vector is empty.")

        if self.config.strategy == "greedy":
            distribution = torch.zeros_like(vector)
            distribution[int(torch.argmax(vector).item())] = 1.0
            return distribution

        scaled = vector / self.config.temperature
        scaled = scaled - torch.max(scaled)
        distribution = torch.softmax(scaled, dim=-1)
        self._validate_distribution(distribution, source="sampling distribution")
        return distribution

    @profiled("sampling.sample_token")
    def sample_token(self, distribution: torch.Tensor) -> int:
        self._validate_distribution(distribution, source="sample_token input")
        if self.config.strategy == "greedy":
            return int(torch.argmax(distribution).item())
        return int(torch.multinomial(distribution, num_samples=1, generator=self.generator).item())

    @profiled("sampling.uniform")
    def uniform(self) -> float:
        return float(torch.rand(1, generator=self.generator).item())

    def _validate_distribution(self, distribution: torch.Tensor, *, source: str) -> None:
        if distribution.ndim != 1:
            raise InvalidProbabilityError(f"{source} must be a 1D tensor.")
        if not torch.isfinite(distribution).all():
            raise InvalidProbabilityError(f"{source} contains non-finite values.")
        total_mass = float(distribution.sum().item())
        if total_mass <= 0:
            raise InvalidProbabilityError(f"{source} has no probability mass.")
        if not math.isclose(total_mass, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise InvalidProbabilityError(
                f"{source} must sum to 1.0, received {total_mass:.8f}."
            )


def correction_distribution(
    target_distribution: torch.Tensor,
    draft_distribution: torch.Tensor,
    *,
    fallback_to_target: bool = True,
    epsilon: float = 1e-12,
) -> tuple[torch.Tensor, bool]:
    delta = torch.clamp(target_distribution - draft_distribution, min=0.0)
    mass = float(delta.sum().item())
    if mass > epsilon:
        return delta / mass, False
    if not fallback_to_target:
        raise InvalidProbabilityError("Correction distribution has zero mass.")
    return target_distribution / target_distribution.sum(), True
