# Spectral Generative Flow Models (SGFM) Reproduction Repo

This repository implements a compact, reproducible version of the algorithm proposed in **Spectral Generative Flow Models: A Physics-Inspired Replacement for Vectorized Large Language Models**.

The paper proposes generation as constrained stochastic flow in function space: a field is transformed into a multiscale wavelet basis, diffusion is performed in spectral coefficient space, and physics-style correction/regularization stabilizes generated fields. This repo instantiates that idea on a standard benchmark dataset: **scikit-learn Digits** (8x8 handwritten digit images).

The implementation is intentionally small enough to run on CPU while preserving the core algorithmic ingredients:

- orthonormal Haar wavelet transform and inverse transform;
- score/epsilon prediction in wavelet coefficient space;
- class conditioning as a boundary/conditioning signal;
- diffusion training objective in spectral coefficient space;
- physics-style residual penalties on reconstructed fields;
- boundary consistency penalty;
- baselines in pixel and Fourier coefficient spaces;
- train/validation/test metrics and sample visualizations.

## Repository layout

```text
sgfm/
  data.py             # sklearn Digits loading and splits
  wavelets.py         # differentiable multi-level Haar DWT/IDWT
  schedules.py        # DDPM noise schedules
  models.py           # SGFM and baseline denoising models
  physics.py          # Laplacian residual and boundary losses
  metrics.py          # MSE, PSNR, SSIM-like score, NLL proxy
  train_utils.py      # training/evaluation loops
scripts/
  run_digits_experiment.py  # end-to-end benchmark runner
configs/
  digits.yaml         # default experiment settings
tests/
  test_wavelets.py    # DWT/IDWT reconstruction test
  test_smoke.py       # tiny training/eval smoke test
results/
  metrics.csv         # generated metrics from this repo run
  metrics.json        # generated metrics from this repo run
  README.md           # short interpretation of results
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_digits_experiment.py --epochs 8 --device cpu
```

Run tests:

```bash
pytest -q
```

## What is being benchmarked?

The main model is a class-conditional wavelet-domain denoising diffusion model:

\[
c_t = \sqrt{\bar\alpha_t}\,c_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad
\epsilon_\theta = f_\theta(c_t,t,y),
\]

where \(c_0 = W[u]\) are Haar wavelet coefficients of an image field \(u\). The loss is

\[
\mathcal{L}
=
\mathcal{L}_{diff}
+
\lambda_R\|\Delta \hat u_0\|_2^2
+
\lambda_B\|\partial\hat u_0 - \partial u_0\|_2^2.
\]

This corresponds to the manuscript's composite objective combining diffusion learning, physical residual control, and boundary/conditioning consistency.

## Models included

| Model | Description |
|---|---|
| `sgfm_wavelet_physics` | Main SGFM: Haar wavelet coefficients + class conditioning + physics/boundary penalties |
| `wavelet_no_physics` | Same wavelet diffusion model, but without physics-style penalties |
| `pixel_diffusion` | Baseline diffusion model in pixel space |
| `fourier_diffusion` | Baseline diffusion model in Fourier coefficient space |

## Metrics

The benchmark reports train/validation/test metrics:

- diffusion denoising loss;
- reconstruction MSE;
- PSNR;
- SSIM-like structural similarity;
- NLL proxy from Gaussian denoising residual;
- sample generation statistics.

The bundled `results/metrics.csv` contains metrics from a short CPU run executed during repo generation. These are not paper-grade multi-seed results; they are honest, reproducible smoke-test metrics demonstrating that the code trains, validates, tests, and logs outputs correctly.

## Notes

The Digits benchmark is small. It is used here because it is a standard dataset available without network downloads, making the repo fully reproducible in restricted environments. To scale closer to the manuscript's goals, replace `sgfm/data.py` with MNIST, CIFAR-10, Moving-MNIST, or video/text field datasets and increase model size and training time.

This repo is based on the following citation. Please cite this reference when using this repo in your work: https://arxiv.org/abs/2601.08893