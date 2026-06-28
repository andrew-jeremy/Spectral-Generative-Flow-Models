from pathlib import Path

from sgfm.data import load_digits_loaders
from sgfm.models import ModelSpec
from sgfm.train_utils import ExperimentConfig, set_seed, train_model


def test_one_epoch_smoke(tmp_path: Path):
    set_seed(123)
    cfg = ExperimentConfig(epochs=1, batch_size=256, hidden_dim=32, device="cpu", seed=123)
    loaders = load_digits_loaders(batch_size=cfg.batch_size, seed=cfg.seed)
    spec = ModelSpec("smoke", domain="wavelet", use_wavelet=True, use_fourier=False, use_physics=True, use_label=True)
    result = train_model(spec, cfg, loaders, tmp_path)
    assert "test_metrics" in result
    assert result["test_metrics"]["loss"] > 0
