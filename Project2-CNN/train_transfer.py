from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam

from models.transfer_model import build_resnet18
from utils.dataset import create_cifar10_dataloaders
from utils.metrics import plot_confusion_matrix, plot_training_curves, save_json
from utils.train_eval import get_device, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a torchvision ResNet18 on CIFAR-10.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/resnet18"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--use-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    train_loader, test_loader, class_names = create_cifar10_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_resnet18(
        num_classes=len(class_names),
        use_pretrained=args.use_pretrained,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)

    history, metrics, y_true, y_pred = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        checkpoint_path=args.output_dir / "best_model.pt",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(history, args.output_dir / "training_curves.png")
    plot_confusion_matrix(y_true, y_pred, class_names, args.output_dir / "confusion_matrix.png")
    save_json(
        {
            "model": "ResNet18",
            "dataset": "CIFAR-10",
            "criterion": "CrossEntropyLoss",
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "use_pretrained": args.use_pretrained,
            "device": str(device),
            **metrics,
        },
        args.output_dir / "metrics.json",
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    main()
