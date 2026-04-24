from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
) -> tuple[float, float, list[int], list[int]]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    all_labels: list[int] = []
    all_preds: list[int] = []

    for images, labels in tqdm(dataloader, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        preds = outputs.argmax(dim=1)
        batch_size = labels.size(0)
        total_examples += batch_size
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / total_examples
    avg_acc = total_correct / total_examples
    return avg_loss, avg_acc, all_labels, all_preds


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    epochs: int,
    checkpoint_path: str | Path,
) -> tuple[dict[str, list[float]], dict[str, float], list[int], list[int]]:
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_state: dict[str, torch.Tensor] | None = None
    best_acc = -1.0
    best_y_true: list[int] = []
    best_y_pred: list[int] = []

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        train_loss, train_acc, _, _ = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc, y_true, y_pred = run_epoch(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={val_loss:.4f} test_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            best_y_true = y_true
            best_y_pred = y_pred
            torch.save(best_state, checkpoint_path)

    if best_state is not None:
        model.load_state_dict(best_state)

    best_metrics = {
        "best_test_accuracy": best_acc,
        "final_train_accuracy": history["train_acc"][-1],
        "final_test_accuracy": history["val_acc"][-1],
    }
    return history, best_metrics, best_y_true, best_y_pred
