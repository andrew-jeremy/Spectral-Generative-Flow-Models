from __future__ import annotations

from typing import List, Tuple

import torch

CoeffSpec = Tuple[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]


def haar_dwt2(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One orthonormal 2D Haar transform level.

    Args:
        x: tensor [B, C, H, W] with H and W even.
    Returns:
        LL, LH, HL, HH tensors, each [B, C, H/2, W/2].
    """
    x00 = x[..., 0::2, 0::2]
    x01 = x[..., 0::2, 1::2]
    x10 = x[..., 1::2, 0::2]
    x11 = x[..., 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) / 2.0
    lh = (x00 - x01 + x10 - x11) / 2.0
    hl = (x00 + x01 - x10 - x11) / 2.0
    hh = (x00 - x01 - x10 + x11) / 2.0
    return ll, lh, hl, hh


def haar_idwt2(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Inverse of one orthonormal 2D Haar transform level."""
    b, c, h, w = ll.shape
    out = torch.empty((b, c, h * 2, w * 2), device=ll.device, dtype=ll.dtype)
    out[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2.0
    out[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2.0
    out[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2.0
    out[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2.0
    return out


def dwt2_flat(x: torch.Tensor, levels: int = 3) -> Tuple[torch.Tensor, CoeffSpec]:
    """Multi-level Haar DWT flattened into [B, N].

    The coefficient order is [final LL, details from coarse to fine].
    """
    details = []
    current = x
    for _ in range(levels):
        ll, lh, hl, hh = haar_dwt2(current)
        details.append((lh, hl, hh))
        current = ll
    parts = [current.flatten(1)]
    detail_shapes = []
    for lh, hl, hh in reversed(details):
        detail_shapes.append(lh.shape)
        parts.extend([lh.flatten(1), hl.flatten(1), hh.flatten(1)])
    return torch.cat(parts, dim=1), (current.shape, detail_shapes)


def idwt2_flat(coeffs: torch.Tensor, spec: CoeffSpec) -> torch.Tensor:
    """Inverse of dwt2_flat."""
    ll_shape, detail_shapes = spec
    b = coeffs.shape[0]
    cursor = 0
    ll_num = int(torch.tensor(ll_shape[1:]).prod().item())
    current = coeffs[:, cursor:cursor + ll_num].reshape((b, *ll_shape[1:]))
    cursor += ll_num
    details_coarse_to_fine = []
    for shape in detail_shapes:
        num = int(torch.tensor(shape[1:]).prod().item())
        lh = coeffs[:, cursor:cursor + num].reshape((b, *shape[1:]))
        cursor += num
        hl = coeffs[:, cursor:cursor + num].reshape((b, *shape[1:]))
        cursor += num
        hh = coeffs[:, cursor:cursor + num].reshape((b, *shape[1:]))
        cursor += num
        details_coarse_to_fine.append((lh, hl, hh))
    for lh, hl, hh in details_coarse_to_fine:
        current = haar_idwt2(current, lh, hl, hh)
    return current


def make_haar_spec(batch_size: int = 1, channels: int = 1, height: int = 8, width: int = 8, levels: int = 3) -> CoeffSpec:
    x = torch.zeros(batch_size, channels, height, width)
    _, spec = dwt2_flat(x, levels=levels)
    return spec


def scale_weights_for_spec(spec: CoeffSpec, device: torch.device | None = None) -> torch.Tensor:
    """Return coefficient weights increasing toward finer scales.

    Useful for scale-aware regularization or diagnostics.
    """
    ll_shape, detail_shapes = spec
    weights = []
    ll_num = int(torch.tensor(ll_shape[1:]).prod().item())
    weights.extend([0.25] * ll_num)
    for idx, shape in enumerate(detail_shapes):
        num = int(torch.tensor(shape[1:]).prod().item())
        w = float(idx + 1)
        weights.extend([w] * (3 * num))
    return torch.tensor(weights, dtype=torch.float32, device=device)
