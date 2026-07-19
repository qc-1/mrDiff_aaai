import torch
import torch.nn as nn


class SpectralGuidanceEncoder(nn.Module):
    """Projects historical spectral components into prediction-length guidance."""

    def __init__(self, seq_len, pred_len, num_vars, num_stages):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_vars = num_vars
        self.num_stages = int(num_stages)
        self.stage_projections = nn.ModuleList(
            [nn.Linear(seq_len, pred_len) for _ in range(self.num_stages)]
        )

        for projection in self.stage_projections:
            nn.init.constant_(projection.weight, 1.0 / max(seq_len, 1))
            nn.init.zeros_(projection.bias)

    def forward(self, history_components, stage_id):
        # history component: [B, seq_len, C] -> guidance [B, C, pred_len]
        component = history_components[min(stage_id, len(history_components) - 1)]
        component = component.permute(0, 2, 1)
        return self.stage_projections[stage_id](component)
