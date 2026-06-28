from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


def mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(x, y)


def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    err = F.mse_loss(x.clamp(0, 1), y.clamp(0, 1))
    return 20.0 * torch.log10(torch.tensor(data_range, device=x.device)) - 10.0 * torch.log10(err.clamp_min(1e-12))


def ssim_like(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Tiny global SSIM-like metric suitable for the 8x8 Digits benchmark.

    This is not a full windowed SSIM implementation; it is a deterministic structural metric
    used to avoid extra dependencies.
    """
    x = x.clamp(0, 1)
    y = y.clamp(0, 1)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = x.mean(dim=(-1, -2, -3))
    mu_y = y.mean(dim=(-1, -2, -3))
    var_x = ((x - mu_x[:, None, None, None]) ** 2).mean(dim=(-1, -2, -3))
    var_y = ((y - mu_y[:, None, None, None]) ** 2).mean(dim=(-1, -2, -3))
    cov = ((x - mu_x[:, None, None, None]) * (y - mu_y[:, None, None, None])).mean(dim=(-1, -2, -3))
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return score.mean()


def gaussian_nll_proxy(eps: torch.Tensor, eps_pred: torch.Tensor) -> torch.Tensor:
    """Unit-variance Gaussian NLL proxy for denoising residuals."""
    return 0.5 * ((eps - eps_pred) ** 2).mean() + 0.5 * math.log(2 * math.pi)


def as_float_dict(d: Dict[str, torch.Tensor | float]) -> Dict[str, float]:
    out = {}
    for k, v in d.items():
        out[k] = float(v.detach().cpu().item()) if isinstance(v, torch.Tensor) else float(v)
    return out
