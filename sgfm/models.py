# Andrew Kiruluta, UC Berkeley, CA. May 2026.
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor, max_steps: int = 1000) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0, math.log(10000), half, device=t.device, dtype=torch.float32) * -1.0
        )
        args = (t.float()[:, None] / float(max_steps)) * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class DenoiseMLP(nn.Module):
    """Small conditional epsilon predictor used for SGFM and baselines."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        time_dim: int = 32,
        label_dim: int = 16,
        num_classes: int = 10,
        use_label: bool = True,
        scale_gates: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.use_label = use_label
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.label_emb = nn.Embedding(num_classes, label_dim) if use_label else None
        extra = time_dim + (label_dim if use_label else 0)
        self.net = nn.Sequential(
            nn.Linear(input_dim + extra, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )
        if scale_gates is None:
            self.register_buffer("scale_gates", torch.ones(input_dim), persistent=False)
        else:
            self.register_buffer("scale_gates", scale_gates.float().view(1, -1), persistent=False)
            self.gate_strength = nn.Parameter(torch.tensor(0.05))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        parts = [x, self.time_emb(t)]
        if self.use_label:
            if y is None:
                raise ValueError("labels required when use_label=True")
            parts.append(self.label_emb(y))
        inp = torch.cat(parts, dim=-1)
        out = self.net(inp)
        if hasattr(self, "gate_strength"):
            # Gentle scale-aware coefficient modulation, inspired by scale-separated SGFM dynamics.
            out = out * (1.0 + self.gate_strength * self.scale_gates)
        return out


@dataclass
class ModelSpec:
    name: str
    domain: str
    use_wavelet: bool
    use_fourier: bool
    use_physics: bool
    use_label: bool


def rfft2_to_features(x: torch.Tensor) -> torch.Tensor:
    """Real-valued Fourier baseline features for 8x8 images."""
    z = torch.fft.rfft2(x.squeeze(1), norm="ortho")
    return torch.cat([z.real.flatten(1), z.imag.flatten(1)], dim=1)


def features_to_rfft2(feat: torch.Tensor, height: int = 8, width: int = 8) -> torch.Tensor:
    half_w = width // 2 + 1
    n = height * half_w
    real = feat[:, :n].reshape(-1, height, half_w)
    imag = feat[:, n:2*n].reshape(-1, height, half_w)
    z = torch.complex(real, imag)
    x = torch.fft.irfft2(z, s=(height, width), norm="ortho")
    return x[:, None, :, :]
