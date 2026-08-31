import torch
import torch.nn as nn
import csv
from pathlib import Path


class SpectralGuidanceEncoder(nn.Module):
    """Projects historical spectral content into prediction-length guidance.

    ASR-Diff v2 uses one shared guidance encoder for all residual refinement
    stages. Stage-specific behavior comes from the current prediction state,
    not from separate spectral projection parameters.
    """

    def __init__(self, seq_len, pred_len, num_vars, num_stages=1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_vars = num_vars
        self.projection = nn.Linear(seq_len, pred_len)

        nn.init.constant_(self.projection.weight, 1.0 / max(seq_len, 1))
        nn.init.zeros_(self.projection.bias)

    def forward(self, history_components, stage_id=None):
        # Aggregate historical spectral components back to a guided history
        # signal, then project [B, seq_len, C] -> [B, C, pred_len].
        if isinstance(history_components, (list, tuple)):
            component = torch.stack(history_components, dim=0).sum(dim=0)
        else:
            component = history_components
        component = component.permute(0, 2, 1)
        return self.projection(component)


class SpectralGate(nn.Module):
    """Learns frequency-bin weights from amplitude and energy features."""

    def __init__(self, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, amplitude, energy):
        features = torch.stack([amplitude, energy], dim=-1)
        return self.net(features).squeeze(-1)


class SpectralRhoNet(nn.Module):
    """Learns one safe-modulation strength per sample from pooled spectra."""

    def __init__(self, hidden_dim=16, rho_init=0.25):
        super().__init__()
        if not 0.0 < rho_init < 1.0:
            raise ValueError("rho_init must be in (0, 1)")
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, torch.logit(torch.tensor(float(rho_init))).item())

    def forward(self, amplitude, energy, gate_weights):
        features = torch.stack(
            [
                amplitude.mean(dim=(1, 2)),
                amplitude.std(dim=(1, 2), unbiased=False),
                energy.mean(dim=(1, 2)),
                energy.std(dim=(1, 2), unbiased=False),
                gate_weights.mean(dim=(1, 2)),
                gate_weights.std(dim=(1, 2), unbiased=False),
            ],
            dim=-1,
        )
        return torch.sigmoid(self.net(features)).view(-1, 1, 1)


class AdaptiveSpectralGuidanceEncoder(nn.Module):
    """Adaptive spectral guidance from raw history X [B, L, C]."""

    def __init__(self, seq_len, pred_len, num_vars, gate_hidden_dim=16, mode="gate", spectral_alpha=0.5, spectral_rho=1.0, rho_init=0.25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_vars = num_vars
        self.num_freqs = seq_len // 2 + 1
        if mode not in {"gate", "reweight", "normalized_reweight", "safe", "learnable_safe", "residual_safe"}:
            raise ValueError(f"Unsupported ASG mode: {mode}")
        self.mode = mode
        self.spectral_alpha = float(spectral_alpha)
        self.spectral_rho = float(spectral_rho)
        self.rho_init = float(rho_init)

        self.gate = SpectralGate(gate_hidden_dim)
        self.rho_net = SpectralRhoNet(gate_hidden_dim, self.rho_init) if mode == "learnable_safe" else None
        self.frequency_projection = nn.Linear(self.num_freqs, pred_len)
        self.encoder = nn.Sequential(
            nn.Linear(pred_len, pred_len),
            nn.GELU(),
            nn.Linear(pred_len, pred_len),
        )

        nn.init.constant_(self.frequency_projection.weight, 1.0 / max(self.num_freqs, 1))
        nn.init.zeros_(self.frequency_projection.bias)

        self.last_gate_weights = None
        self.last_effective_weights = None
        self.last_rho = None
        self._last_gate_weights_for_loss = None
        self._collect_gate_weights = False
        self._gate_weight_sum = None
        self._effective_weight_sum = None
        self._gate_weight_count = 0
        self._rho_values = []

    def forward(self, history, stage_id=None):
        spectrum = torch.fft.rfft(history, dim=1)
        amplitude = spectrum.abs().permute(0, 2, 1)
        energy = amplitude.pow(2)

        eps = 1e-6
        amplitude_features = amplitude / (amplitude.mean(dim=-1, keepdim=True) + eps)
        energy_features = energy / (energy.mean(dim=-1, keepdim=True) + eps)
        gate_weights = self.gate(amplitude_features, energy_features)
        self.last_gate_weights = gate_weights.detach()
        self._last_gate_weights_for_loss = gate_weights
        rho = None
        if self.mode in {"reweight", "normalized_reweight", "safe", "learnable_safe", "residual_safe"}:
            effective_weights = 1.0 + self.spectral_alpha * gate_weights
            if self.mode in {"normalized_reweight", "safe", "learnable_safe", "residual_safe"}:
                eps = 1e-6
                effective_weights = effective_weights / (effective_weights.mean(dim=-1, keepdim=True) + eps)
                if self.mode in {"safe", "residual_safe"}:
                    effective_weights = 1.0 + self.spectral_rho * (effective_weights - 1.0)
                elif self.mode == "learnable_safe":
                    rho = self.rho_net(amplitude, energy, gate_weights)
                    effective_weights = 1.0 + rho * (effective_weights - 1.0)
        else:
            effective_weights = gate_weights
        self.last_effective_weights = effective_weights.detach()
        self.last_rho = rho.detach() if rho is not None else None
        if self._collect_gate_weights:
            batch_weights = gate_weights.detach().mean(dim=(0, 1))
            batch_effective_weights = effective_weights.detach().mean(dim=(0, 1))
            if self._gate_weight_sum is None:
                self._gate_weight_sum = batch_weights.clone()
                self._effective_weight_sum = batch_effective_weights.clone()
            else:
                self._gate_weight_sum = self._gate_weight_sum + batch_weights
                self._effective_weight_sum = self._effective_weight_sum + batch_effective_weights
            self._gate_weight_count += 1
            if rho is not None:
                self._rho_values.extend(rho.detach().view(-1).cpu().tolist())

        weighted_amplitude = effective_weights * amplitude
        guidance = self.frequency_projection(weighted_amplitude)
        return self.encoder(guidance)

    def gate_loss(self):
        if self.mode in {"reweight", "normalized_reweight", "safe", "learnable_safe", "residual_safe"}:
            return None
        if self._last_gate_weights_for_loss is None:
            return None
        return self._last_gate_weights_for_loss.mean()

    def reset_gate_weight_stats(self):
        self._collect_gate_weights = True
        self._gate_weight_sum = None
        self._effective_weight_sum = None
        self._gate_weight_count = 0
        self._rho_values = []

    def save_average_gate_weights(self, path):
        if self._gate_weight_sum is None or self._gate_weight_count == 0:
            return None

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        avg_weights = (self._gate_weight_sum / self._gate_weight_count).detach().cpu().tolist()
        avg_effective_weights = (self._effective_weight_sum / self._gate_weight_count).detach().cpu().tolist()
        with out_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frequency_index", "average_gate_weight", "average_effective_weight"])
            for idx, (weight, effective_weight) in enumerate(zip(avg_weights, avg_effective_weights)):
                writer.writerow([idx, weight, effective_weight])
        if self._rho_values:
            rho_path = out_path.parent / "rho_values.csv"
            with rho_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_index", "rho_value"])
                for idx, value in enumerate(self._rho_values):
                    writer.writerow([idx, value])
        self._collect_gate_weights = False
        return out_path
