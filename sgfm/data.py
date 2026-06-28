from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class DatasetBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    image_shape: Tuple[int, int, int]
    num_classes: int


def load_digits_loaders(
    batch_size: int = 128,
    seed: int = 7,
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
) -> DatasetBundle:
    """Load the standard sklearn Digits dataset and create stratified splits.

    Images are normalized to [0, 1] and returned as tensors of shape [B, 1, 8, 8].
    """
    data = load_digits()
    x = data.images.astype("float32") / 16.0
    y = data.target.astype("int64")
    x = x[:, None, :, :]

    x_trainval, x_test, y_trainval, y_test = train_test_split(
        x, y, test_size=test_fraction, random_state=seed, stratify=y
    )
    val_rel = val_fraction / (1.0 - test_fraction)
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval, test_size=val_rel, random_state=seed, stratify=y_trainval
    )

    def loader(x_arr: np.ndarray, y_arr: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(torch.tensor(x_arr), torch.tensor(y_arr))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    return DatasetBundle(
        train_loader=loader(x_train, y_train, True),
        val_loader=loader(x_val, y_val, False),
        test_loader=loader(x_test, y_test, False),
        image_shape=(1, 8, 8),
        num_classes=10,
    )
