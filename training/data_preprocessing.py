"""Dataset validation, splitting, and synthetic sample generation for YOLO training."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from utils.animal_database import PROJECT_ROOT, load_yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_dataset(dataset_root: Path | None = None) -> Dict[str, int]:
    """Validate YOLO-format images and labels across train/val/test splits."""
    root = dataset_root or (PROJECT_ROOT / "dataset")
    data_yaml = load_yaml(root / "data.yaml")
    num_classes = int(data_yaml.get("nc", 16))

    stats: Dict[str, int] = {"images": 0, "labels": 0, "errors": 0}
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists():
            continue

        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            stats["images"] += 1
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                stats["errors"] += 1
                continue
            stats["labels"] += 1

            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    stats["errors"] += 1
                    continue
                cls_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:]]
                if not (0 <= cls_id < num_classes) or any(c < 0.0 or c > 1.0 for c in coords):
                    stats["errors"] += 1

    return stats


def split_dataset(
    source_images: Path,
    source_labels: Path,
    dataset_root: Path | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, int]:
    """Split a flat image/label directory into train, val, and test YOLO folders."""
    root = dataset_root or (PROJECT_ROOT / "dataset")
    images = [
        p for p in source_images.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    random.Random(seed).shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits: Dict[str, List[Path]] = {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    counts: Dict[str, int] = {}
    for split, files in splits.items():
        img_out = root / "images" / split
        lbl_out = root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            shutil.copy2(img_path, img_out / img_path.name)
            lbl_path = source_labels / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, lbl_out / lbl_path.name)
        counts[split] = len(files)

    return counts


def create_synthetic_sample_dataset(
    dataset_root: Path | None = None,
    num_train: int = 12,
    num_val: int = 4,
    num_test: int = 4,
    img_size: int = 320,
) -> Dict[str, int]:
    """Generate a lightweight synthetic YOLO dataset for smoke-testing training."""
    root = dataset_root or (PROJECT_ROOT / "dataset")
    data_yaml = load_yaml(root / "data.yaml")
    num_classes = int(data_yaml.get("nc", 16))
    rng = np.random.default_rng(42)

    split_counts = {"train": num_train, "val": num_val, "test": num_test}
    for split, count in split_counts.items():
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            canvas = rng.integers(30, 90, size=(img_size, img_size, 3), dtype=np.uint8)
            label_lines: List[str] = []

            for _ in range(int(rng.integers(1, 4))):
                cls_id = int(rng.integers(0, num_classes))
                w = int(rng.integers(48, 110))
                h = int(rng.integers(48, 110))
                x1 = int(rng.integers(10, img_size - w - 10))
                y1 = int(rng.integers(10, img_size - h - 10))
                color = tuple(int(c) for c in rng.integers(100, 255, size=3))
                cv2.rectangle(canvas, (x1, y1), (x1 + w, y1 + h), color, -1)

                xc = (x1 + w / 2.0) / img_size
                yc = (y1 + h / 2.0) / img_size
                wn = w / img_size
                hn = h / img_size
                label_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            cv2.imwrite(str(img_dir / f"sample_{split}_{i:03d}.jpg"), canvas)
            (lbl_dir / f"sample_{split}_{i:03d}.txt").write_text(
                "\n".join(label_lines) + "\n", encoding="utf-8"
            )

    return split_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and validate animal dataset.")
    parser.add_argument("--validate", action="store_true", help="Validate existing dataset.")
    parser.add_argument(
        "--create-sample",
        action="store_true",
        help="Create a small synthetic dataset for smoke-testing.",
    )
    args = parser.parse_args()

    if args.create_sample:
        created = create_synthetic_sample_dataset()
        print(f"Created synthetic dataset: {created}")
    if args.validate or not args.create_sample:
        stats = validate_dataset()
        print(f"Dataset validation: {stats}")


if __name__ == "__main__":
    main()
