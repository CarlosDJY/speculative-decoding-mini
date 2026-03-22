import torch

from specdec.config import SamplingConfig
from specdec.sampling import Sampler, correction_distribution


def test_greedy_distribution_becomes_one_hot() -> None:
    sampler = Sampler(SamplingConfig(strategy="greedy"))
    distribution = sampler.distribution_from_logits(torch.tensor([0.1, 2.0, -1.0]))
    assert distribution.tolist() == [0.0, 1.0, 0.0]


def test_correction_distribution_uses_positive_part() -> None:
    target = torch.tensor([0.6, 0.2, 0.2], dtype=torch.float64)
    draft = torch.tensor([0.1, 0.7, 0.2], dtype=torch.float64)
    corrected, used_fallback = correction_distribution(target, draft)
    assert used_fallback is False
    assert torch.allclose(corrected, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
