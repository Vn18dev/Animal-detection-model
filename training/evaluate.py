"""Evaluate trained animal detection model on the test split and save a report."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

from ultralytics import YOLO

from utils.animal_database import PROJECT_ROOT, load_app_config
from utils.image_utils import save_detection_report


def evaluate_model(
    weights_path: Optional[Path] = None,
    data_yaml: Optional[Path] = None,
    imgsz: int = 640,
) -> Dict[str, float]:
    """Evaluate model on the test split and write metrics to outputs/reports/."""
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
    metrics = model.val(data=str(data_path), imgsz=imgsz, split="test")

    report = {
        "weights": str(weights),
        "data": str(data_path),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }
    report_path = save_detection_report(
        report, PROJECT_ROOT / "outputs" / "reports", name="evaluation"
    )
    print(f"Evaluation Metrics: {report}\nSaved report to: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Animal Detection Model on test split.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to model weights")
    parser.add_argument("--data", type=Path, default=None, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size")
    args = parser.parse_args()
    evaluate_model(weights_path=args.weights, data_yaml=args.data, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
