'''
run_digits_experiment.py loads a digit benchmark config, trains four SGFM model variants 
on the digits dataset, and collects test metrics. It saves results to metrics.csv and 
metrics.json, plots validation curves, and generates sample digit images from the main 
SGFM wavelet+physics model. Finally, it writes a summary README.md with the best model 
and run stats.
# Andrew Kiruluta, UC Berkeley, CA. May 2026.
'''
#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sgfm.data import load_digits_loaders
from sgfm.models import ModelSpec
from sgfm.train_utils import ExperimentConfig, sample_from_model, set_seed, train_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SGFM Digits benchmark")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "digits.yaml"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default=str(ROOT / "results"))
    p.add_argument("--checkpoints", type=str, default=str(ROOT / "checkpoints"))
    return p.parse_args()


def main() -> None:
    torch.set_num_threads(1)
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if args.epochs is not None:
        raw["epochs"] = args.epochs
    if args.device is not None:
        raw["device"] = args.device
    cfg = ExperimentConfig(**{k: raw[k] for k in ExperimentConfig.__dataclass_fields__.keys() if k in raw})
    set_seed(cfg.seed)

    out_dir = Path(args.out)
    ckpt_dir = Path(args.checkpoints)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loaders = load_digits_loaders(
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        val_fraction=raw.get("val_fraction", 0.15),
        test_fraction=raw.get("test_fraction", 0.20),
    )

    specs = [
        ModelSpec("sgfm_wavelet_physics", domain="wavelet", use_wavelet=True, use_fourier=False, use_physics=True, use_label=True),
        ModelSpec("wavelet_no_physics", domain="wavelet", use_wavelet=True, use_fourier=False, use_physics=False, use_label=True),
        ModelSpec("pixel_diffusion", domain="pixel", use_wavelet=False, use_fourier=False, use_physics=False, use_label=True),
        ModelSpec("fourier_diffusion", domain="fourier", use_wavelet=False, use_fourier=True, use_physics=False, use_label=True),
    ]

    all_rows = []
    histories = {}
    trained = {}
    for spec in specs:
        print(f"\n=== Training {spec.name} ===", flush=True)
        result = train_model(spec, cfg, loaders, ckpt_dir)
        trained[spec.name] = result
        histories[spec.name] = result["history"]
        tm = result["test_metrics"]
        all_rows.append({
            "model": spec.name,
            "domain": spec.domain,
            "params": result["params"],
            "test_loss": tm["loss"],
            "test_diffusion_loss": tm["diffusion_loss"],
            "test_recon_mse": tm["recon_mse"],
            "test_psnr": tm["psnr"],
            "test_ssim": tm["ssim"],
            "test_nll_proxy": tm["nll_proxy"],
            "test_physics_loss": tm["physics_loss"],
            "test_boundary_loss": tm["boundary_loss"],
        })
        print(all_rows[-1], flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"config": cfg.__dict__, "metrics": all_rows, "histories": histories}, f, indent=2)

    # Plot training curves.
    plt.figure(figsize=(8, 5))
    for name, hist in histories.items():
        xs = [r["epoch"] for r in hist]
        ys = [r["val_loss"] for r in hist]
        plt.plot(xs, ys, label=name)
    plt.xlabel("epoch")
    plt.ylabel("validation loss")
    plt.title("SGFM Digits validation curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "validation_curves.png", dpi=160)
    plt.close()

    # Qualitative samples from main model.
    main_model = trained["sgfm_wavelet_physics"]
    labels = torch.arange(10, device=torch.device(cfg.device))
    samples = sample_from_model(
        main_model["model"], main_model["adapter"], main_model["schedule"], labels, steps=30, device=cfg.device
    ).detach().cpu()
    plt.figure(figsize=(10, 2))
    for i in range(10):
        plt.subplot(1, 10, i + 1)
        plt.imshow(samples[i, 0], cmap="gray", vmin=0, vmax=1)
        plt.title(str(i))
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "sgfm_digit_samples.png", dpi=160)
    plt.close()

    best = df.sort_values("test_loss").iloc[0].to_dict()
    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write("# Results\n\n")
        f.write("These metrics were generated by `scripts/run_digits_experiment.py` on the sklearn Digits benchmark.\n\n")
        f.write("They are a short CPU reproducibility run, not paper-grade multi-seed results.\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n")
        f.write(f"Best validation/test loss model in this run: `{best['model']}`.\n")
    print(f"\nWrote metrics to {out_dir}")


if __name__ == "__main__":
    main()
