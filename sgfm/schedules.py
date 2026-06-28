# Andrew Kiruluta, UC Berkeley, CA. May 2026.
from __future__ import annotations

import torch


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class DiffusionSchedule:
    def __init__(self, timesteps: int = 100, device: torch.device | str = "cpu") -> None:
        self.timesteps = timesteps
        betas = linear_beta_schedule(timesteps).to(device)
        alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(alphas, dim=0)

    def to(self, device: torch.device | str) -> "DiffusionSchedule":
        self.alpha_bars = self.alpha_bars.to(device)
        return self

    def sample_timesteps(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.randint(0, self.timesteps, (batch_size,), device=device)

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eps = torch.randn_like(x0)
        ab = self.alpha_bars[t].view(-1, *([1] * (x0.ndim - 1)))
        xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
        return xt, eps

    def predict_x0(self, xt: torch.Tensor, eps_pred: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bars[t].view(-1, *([1] * (xt.ndim - 1)))
        return (xt - torch.sqrt(1.0 - ab) * eps_pred) / torch.sqrt(ab).clamp_min(1e-8)
