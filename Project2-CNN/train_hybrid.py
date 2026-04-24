from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from models.transfer_model import ResNet18FeatureExtractor, build_resnet18
from utils.dataset import create_cifar10_dataloaders
from utils.features import extract_features, save_feature_arrays
from utils.metrics import plot_confusion_matrix, save_json
from utils.train_eval import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid CNN + classical ML pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cnn-weights", type=Path, default=Path("outputs/resnet18/best_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hybrid"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--classifier",
        choices=("svm", "random_forest"),
        default="svm",
    )
    parser.add_argument("--use-pretrained-backbone", action="store_true")
    return parser.parse_args()


def load_backbone(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    cnn = build_resnet18(num_classes=10, use_pretrained=args.use_pretrained_backbone)
    if args.cnn_weights.exists():
        state_dict = torch.load(args.cnn_weights, map_location="cpu")
        cnn.load_state_dict(state_dict)
    else:
        print(
            "Warning: trained CNN checkpoint not found. "
            "Features will be extracted from the current ResNet18 initialization."
        )
    cnn.to(device)
    return ResNet18FeatureExtractor(cnn).to(device)


def build_classifier(classifier_name: str):
    if classifier_name == "svm":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, max_iter=5000, random_state=42),
        )
    return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)


def main() -> None:
    args = parse_args()
    device = get_device()
    train_loader, test_loader, class_names = create_cifar10_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment_train=False,
        shuffle_train=False,
    )

    feature_extractor = load_backbone(args, device)
    train_features, train_labels = extract_features(feature_extractor, train_loader, device)
    test_features, test_labels = extract_features(feature_extractor, test_loader, device)

    save_feature_arrays(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        output_dir=args.output_dir / "npy_features",
    )

    classifier = build_classifier(args.classifier)
    classifier.fit(train_features, train_labels)
    predictions = classifier.predict(test_features)
    accuracy = accuracy_score(test_labels, predictions)
    report = classification_report(
        test_labels,
        predictions,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(test_labels, predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        y_true=test_labels.tolist(),
        y_pred=predictions.tolist(),
        class_names=class_names,
        output_path=args.output_dir / "confusion_matrix.png",
    )
    np.save(args.output_dir / "confusion_matrix.npy", matrix)
    save_json(
        {
            "hybrid_feature_extractor": "ResNet18FeatureExtractor",
            "classifier": args.classifier,
            "test_accuracy": accuracy,
            "classification_report": report,
            "feature_train_shape": list(train_features.shape),
            "feature_test_shape": list(test_features.shape),
            "cnn_checkpoint_used": str(args.cnn_weights),
            "device": str(device),
        },
        args.output_dir / "metrics.json",
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
