from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


@torch.inference_mode()
def extract_features(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for images, labels in tqdm(dataloader, leave=False):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        features.append(outputs.cpu().numpy())
        labels_list.append(labels.numpy())

    feature_array = np.concatenate(features, axis=0)
    label_array = np.concatenate(labels_list, axis=0)
    return feature_array, label_array


def save_feature_arrays(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "train_features.npy", train_features)
    np.save(output_dir / "train_labels.npy", train_labels)
    np.save(output_dir / "test_features.npy", test_features)
    np.save(output_dir / "test_labels.npy", test_labels)
