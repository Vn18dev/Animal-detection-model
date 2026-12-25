"""Train a custom YOLOv8 animal detection model."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

from utils.animal_database import PROJECT_ROOT, load_app_config


def train_model(
    data_yaml: Optional[Path] = None,
    base_weights: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    imgsz: Optional[int] = None,
    device: Optional[str] = None,
) -> Path:
    """Train YOLOv8 on the configured dataset and copy best weights to models/trained/best.pt."""
    cfg = load_app_config()
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})

    data_path = data_yaml or (PROJECT_ROOT / str(train_cfg.get("data_yaml", "dataset/data.yaml")))
    weights = base_weights or str(model_cfg.get("fallback_model", "yolov8n.pt"))
    ep = epochs or int(train_cfg.get("epochs", 50))
    bs = batch_size or int(train_cfg.get("batch_size", 16))
    size = imgsz or int(train_cfg.get("image_size", 640))
    patience = int(train_cfg.get("patience", 15))
    workers = int(train_cfg.get("workers", 4))

    raw_dev = device or model_cfg.get("device", "auto")
    resolved_dev = ("0" if torch.cuda.is_available() else "cpu") if raw_dev == "auto" else raw_dev

    project_dir = PROJECT_ROOT / str(train_cfg.get("project_dir", "models/checkpoints"))
    run_name = str(train_cfg.get("run_name", "animal_yolov8"))

    model = YOLO(weights)
    results = model.train(
        data=str(data_path),
        epochs=ep,
        batch=bs,
        imgsz=size,
        patience=patience,
        workers=workers,
        device=resolved_dev,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name))
    best_src = save_dir / "weights" / "best.pt"
    best_dst = PROJECT_ROOT / str(model_cfg.get("trained_weights", "models/trained/best.pt"))
    best_dst.parent.mkdir(parents=True, exist_ok=True)

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"Saved best model weights to {best_dst}")
        return best_dst

    last_src = save_dir / "weights" / "last.pt"
    if last_src.exists():
        shutil.copy2(last_src, best_dst)
        print(f"Saved last model weights to {best_dst}")
    return best_dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 Animal Detection Model.")
    parser.add_argument("--data", type=Path, default=None, help="Path to data.yaml")
    parser.add_argument("--model", type=str, default=None, help="Base YOLO weights")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=None, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Image size")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, 0, auto)")
    args = parser.parse_args()

    train_model(
        data_yaml=args.data,
        base_weights=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
    )


if __name__ == "__main__":
    main()
