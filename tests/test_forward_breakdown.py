import torch
from torch import nn

from specdec.forward_breakdown import (
    LabeledForwardModuleTimingRecorder,
    forward_breakdown_scope,
    resolve_forward_breakdown_targets,
)


def test_labeled_forward_module_timing_recorder_splits_stats_by_label() -> None:
    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)
            self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.norm = nn.LayerNorm(4)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            hidden = self.embed_tokens(input_ids)
            for layer in self.layers:
                hidden = layer(hidden)
            return self.norm(hidden)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = FakeBackbone()
            self.lm_head = nn.Linear(4, 8)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            hidden = self.model(input_ids)
            return self.lm_head(hidden)

    model = FakeModel()
    targets = resolve_forward_breakdown_targets(model)
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)

    with LabeledForwardModuleTimingRecorder(
        targets,
        synchronize_cuda_per_module=False,
    ) as recorder:
        with forward_breakdown_scope("draft.proposal_append_token"):
            first = model(input_ids)
        with forward_breakdown_scope("draft.all_accepted_catchup_append_tokens"):
            second = model(input_ids)

    assert tuple(first.shape) == (1, 2, 8)
    assert tuple(second.shape) == (1, 2, 8)
    stats_by_label = recorder.build_stats_by_label()
    assert {
        "draft.proposal_append_token",
        "draft.all_accepted_catchup_append_tokens",
    } == set(stats_by_label)
    for stats in stats_by_label.values():
        names = {stat.name for stat in stats}
        assert {"embed_tokens", "layers.0", "layers.1", "norm", "lm_head"} <= names
