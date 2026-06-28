from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .metrics import as_float_dict, gaussian_nll_proxy, mse, psnr, ssim_like
from .models import DenoiseMLP, ModelSpec, features_to_rfft2, rfft2_to_features
from .physics import boundary_loss, laplacian_residual
from .schedules import DiffusionSchedule
from .wavelets import CoeffSpec, dwt2_flat, idwt2_flat, make_haar_spec, scale_weights_for_spec


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class ExperimentConfig:
    epochs: int = 8
    batch_size: int = 128
    lr: float = 1e-3
    hidden_dim: int = 128
    time_dim: int = 32
    label_dim: int = 16
    diffusion_steps: int = 100
    lambda_phys: float = 5e-4
    lambda_boundary: float = 5e-2
    device: str = "cpu"
    seed: int = 7


class DomainAdapter:
    """Maps images to/from the model domain: wavelet, pixel, or Fourier coefficients."""

    def __init__(self, domain: str, device: torch.device) -> None:
        if domain not in {"wavelet", "pixel", "fourier"}:
            raise ValueError(f"unknown domain {domain}")
        self.domain = domain
        self.device = device
        self.spec: CoeffSpec | None = make_haar_spec().to(device) if False else None
        if domain == "wavelet":
            self.spec = make_haar_spec()
            self.input_dim = 64
            self.scale_weights = scale_weights_for_spec(self.spec, device=device)
        elif domain == "pixel":
            self.input_dim = 64
            self.scale_weights = None
        else:
            self.input_dim = 80  # 8 * (8/2 + 1) real + imag
            self.scale_weights = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.domain == "wavelet":
            coeffs, _ = dwt2_flat(x, levels=3)
            return coeffs
        if self.domain == "pixel":
            return x.flatten(1)
        return rfft2_to_features(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.domain == "wavelet":
            assert self.spec is not None
            return idwt2_flat(z, self.spec)
        if self.domain == "pixel":
            return z.reshape(-1, 1, 8, 8)
        return features_to_rfft2(z, height=8, width=8)


def build_model(spec: ModelSpec, cfg: ExperimentConfig, device: torch.device) -> Tuple[DenoiseMLP, DomainAdapter]:
    adapter = DomainAdapter(spec.domain, device)
    model = DenoiseMLP(
        input_dim=adapter.input_dim,
        hidden_dim=cfg.hidden_dim,
        time_dim=cfg.time_dim,
        label_dim=cfg.label_dim,
        num_classes=10,
        use_label=spec.use_label,
        scale_gates=adapter.scale_weights if spec.domain == "wavelet" else None,
    ).to(device)
    return model, adapter


def _batch_step(
    model: nn.Module,
    adapter: DomainAdapter,
    batch: Tuple[torch.Tensor, torch.Tensor],
    schedule: DiffusionSchedule,
    cfg: ExperimentConfig,
    spec: ModelSpec,
    train: bool,
) -> Dict[str, torch.Tensor]:
    x, y = batch
    device = torch.device(cfg.device)
    x = x.to(device)
    y = y.to(device)
    z0 = adapter.encode(x)
    t = schedule.sample_timesteps(z0.shape[0], device)
    zt, eps = schedule.add_noise(z0, t)
    eps_pred = model(zt, t, y if spec.use_label else None)
    diff_loss = F.mse_loss(eps_pred, eps)
    z0_pred = schedule.predict_x0(zt, eps_pred, t)
    x_pred = adapter.decode(z0_pred).clamp(0.0, 1.0)

    phys = laplacian_residual(x_pred) if spec.use_physics else torch.zeros((), device=device)
    bc = boundary_loss(x_pred, x) if spec.use_physics else torch.zeros((), device=device)
    loss = diff_loss + cfg.lambda_phys * phys + cfg.lambda_boundary * bc

    return {
        "loss": loss,
        "diffusion_loss": diff_loss,
        "physics_loss": phys,
        "boundary_loss": bc,
        "recon_mse": mse(x_pred, x),
        "psnr": psnr(x_pred, x),
        "ssim": ssim_like(x_pred, x),
        "nll_proxy": gaussian_nll_proxy(eps, eps_pred),
    }


def run_epoch(
    model: nn.Module,
    adapter: DomainAdapter,
    loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    schedule: DiffusionSchedule,
    cfg: ExperimentConfig,
    spec: ModelSpec,
    optimizer: torch.optim.Optimizer | None = None,
) -> Dict[str, float]:
    train = optimizer is not None
    model.train(train)
    sums: Dict[str, float] = {}
    count = 0
    for batch in loader:
        if train:
            optimizer.zero_grad(set_to_none=True)
            out = _batch_step(model, adapter, batch, schedule, cfg, spec, train=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                out = _batch_step(model, adapter, batch, schedule, cfg, spec, train=False)
        bs = batch[0].shape[0]
        fd = as_float_dict(out)
        for k, v in fd.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        count += bs
    return {k: v / max(count, 1) for k, v in sums.items()}


def train_model(
    spec: ModelSpec,
    cfg: ExperimentConfig,
    loaders,
    out_dir: Path,
) -> Dict[str, object]:
    device = torch.device(cfg.device)
    model, adapter = build_model(spec, cfg, device)
    schedule = DiffusionSchedule(cfg.diffusion_steps, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    history = []
    best_val = float("inf")
    ckpt_path = out_dir / f"{spec.name}.pt"
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_epoch(model, adapter, loaders.train_loader, schedule, cfg, spec, optimizer)
        val_metrics = run_epoch(model, adapter, loaders.val_loader, schedule, cfg, spec, optimizer=None)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save({"model": model.state_dict(), "spec": spec.__dict__, "cfg": cfg.__dict__}, ckpt_path)

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test_metrics = run_epoch(model, adapter, loaders.test_loader, schedule, cfg, spec, optimizer=None)
    params = sum(p.numel() for p in model.parameters())
    return {
        "spec": spec,
        "params": params,
        "history": history,
        "test_metrics": test_metrics,
        "checkpoint": str(ckpt_path),
        "model": model,
        "adapter": adapter,
        "schedule": schedule,
    }


def sample_from_model(
    model: nn.Module,
    adapter: DomainAdapter,
    schedule: DiffusionSchedule,
    labels: torch.Tensor,
    steps: int = 40,
    device: str = "cpu",
) -> torch.Tensor:
    """A lightweight DDPM-style sampler for qualitative output.

    This is intentionally simple; it is meant to demonstrate the repo pipeline, not to be a
    state-of-the-art diffusion sampler.
    """
    dev = torch.device(device)
    model.eval()
    z = torch.randn(labels.shape[0], adapter.input_dim, device=dev)
    idxs = torch.linspace(schedule.timesteps - 1, 0, steps, device=dev).long()
    with torch.no_grad():
        for t_val in idxs:
            t = torch.full((labels.shape[0],), int(t_val.item()), device=dev, dtype=torch.long)
            eps_pred = model(z, t, labels.to(dev))
            z = schedule.predict_x0(z, eps_pred, t)
            if t_val > 0:
                z = z + 0.02 * torch.randn_like(z)
        x = adapter.decode(z).clamp(0, 1)
    return x
