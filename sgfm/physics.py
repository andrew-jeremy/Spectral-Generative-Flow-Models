# Andrew Kiruluta, UC Berkeley, CA. May 2026.
from __future__ import annotations

import torch
import torch.nn.functional as F


def laplacian_residual(x: torch.Tensor) -> torch.Tensor:
    """Mean squared discrete Laplacian, a simple dissipative physics-style residual."""
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(x, kernel, padding=1)
    return (lap ** 2).mean()


def boundary_loss(x_pred: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    """Boundary consistency loss, analogous to boundary-condition enforcement."""
    pred_edges = torch.cat(
        [x_pred[..., 0, :], x_pred[..., -1, :], x_pred[..., :, 0], x_pred[..., :, -1]], dim=-1
    )
    true_edges = torch.cat(
        [x_true[..., 0, :], x_true[..., -1, :], x_true[..., :, 0], x_true[..., :, -1]], dim=-1
    )
    return F.mse_loss(pred_edges, true_edges)
