from __future__ import annotations

import json
from pathlib import Path


def read_metrics(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    candidates = {
        "Model 1 - LeNetLikeCNN": Path("outputs/lenet/metrics.json"),
        "Model 2 - ImprovedCNN": Path("outputs/custom_cnn/metrics.json"),
        "Model 3 - ResNet18": Path("outputs/resnet18/metrics.json"),
        "Model 4 - Hybrid": Path("outputs/hybrid/metrics.json"),
    }

    rows: list[tuple[str, str]] = []
    for name, path in candidates.items():
        if not path.exists():
            rows.append((name, "not run"))
            continue
        metrics = read_metrics(path)
        accuracy = metrics.get("best_test_accuracy", metrics.get("test_accuracy", "n/a"))
        rows.append((name, str(accuracy)))

    print("Model comparison summary")
    print("-" * 40)
    for name, score in rows:
        print(f"{name:<24} : {score}")


if __name__ == "__main__":
    main()
