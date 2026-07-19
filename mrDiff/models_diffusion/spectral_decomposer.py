import torch
import torch.nn as nn


class AdaptiveSpectralDecomposer(nn.Module):
    """Energy-ranked FFT decomposition for ASR-Diff.

    The diffusion model still operates in the time domain. FFT is used only to
    assign frequency bins to energy stages and reconstruct time-domain
    components for each stage.
    """

    def __init__(self, num_stages):
        super().__init__()
        self.num_stages = int(num_stages)

    def forward(self, x, num_stages=None, return_info=False):
        # x: [B, L, C]
        stages = int(num_stages or self.num_stages)
        if stages <= 1:
            assignment = torch.zeros(
                x.size(0), x.size(1) // 2 + 1, dtype=torch.long, device=x.device
            )
            if return_info:
                return [x], {"energy": self.energy(x), "assignment": assignment}
            return [x]

        freq = torch.fft.rfft(x, dim=1)
        energy = freq.abs().pow(2).sum(dim=-1)  # [B, F], aggregated over channels
        assignment = self._energy_assignment(energy, stages)

        components = []
        for stage_id in range(stages):
            mask = (assignment == stage_id).unsqueeze(-1)
            stage_freq = torch.where(mask, freq, torch.zeros_like(freq))
            components.append(torch.fft.irfft(stage_freq, n=x.size(1), dim=1))

        if return_info:
            return components, {"energy": energy, "assignment": assignment}
        return components

    def energy(self, x):
        freq = torch.fft.rfft(x, dim=1)
        return freq.abs().pow(2).sum(dim=-1)

    @staticmethod
    def _energy_assignment(energy, stages):
        # Sort high-energy bins first for each sample and split by cumulative
        # energy, not by frequency index.
        sorted_energy, sorted_idx = torch.sort(energy, dim=1, descending=True)
        total = sorted_energy.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cum_before = (torch.cumsum(sorted_energy, dim=1) - sorted_energy) / total
        sorted_stage = torch.floor(cum_before * stages).long().clamp_(0, stages - 1)

        assignment = torch.empty_like(sorted_stage)
        assignment.scatter_(1, sorted_idx, sorted_stage)
        return assignment
