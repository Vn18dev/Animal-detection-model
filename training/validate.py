"""Validate trained animal detection model on the validation split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

from ultralytics import YOLO

from utils.animal_database import PROJECT_ROOT, load_app_config


def validate_model(
    weights_path: Optional[Path] = None,
    data_yaml: Optional[Path] = None,
    imgsz: int = 640,
) -> Dict[str, float]:
    """Run YOLO validation and return key detection metrics."""
    cfg = load_app_config()
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})

    weights = weights_path or (
        PROJECT_ROOT / str(model_cfg.get("trained_weights", "models/trained/best.pt"))
    )
    if not weights.exists():
        weights = Path(str(model_cfg.get("fallback_model", "yolov8n.pt")))

    data_path = data_yaml or (PROJECT_ROOT / str(train_cfg.get("data_yaml", "dataset/data.yaml")))

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_path), imgsz=imgsz, split="val")

    summary = {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }
    print("Validation Metrics:", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Animal Detection Model.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to model weights")
    parser.add_argument("--data", type=Path, default=None, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size")
    args = parser.parse_args()
    validate_model(weights_path=args.weights, data_yaml=args.data, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
