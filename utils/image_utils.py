"""Image I/O, conversion, and report persistence helpers."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image from disk in OpenCV BGR format."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return img


def save_image_bgr(image: np.ndarray, output_path: str | Path) -> Path:
    """Save a BGR image to disk, creating parent directories if needed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out), image)
    if not ok:
        raise IOError(f"Failed to write image to {out}")
    return out


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR numpy array to a PIL RGB Image."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def resize_for_preview(
    image_bgr: np.ndarray,
    max_width: int = 560,
    max_height: int = 440,
) -> Image.Image:
    """Resize a BGR image to fit within preview bounds while preserving aspect ratio."""
    pil_img = bgr_to_pil(image_bgr)
    pil_img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    return pil_img


def generate_output_path(
    output_dir: str | Path,
    source_name: str,
    suffix: str = "_detected",
    ext: str = ".jpg",
) -> Path:
    """Create a timestamped output file path."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source_name).stem or "output"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return out_dir / f"{stem}{suffix}_{stamp}{ext}"


def save_detection_report(report: Dict[str, Any], output_dir: str | Path, name: str = "report") -> Path:
    """Save detection summary dictionary as a JSON file."""
    out_path = generate_output_path(output_dir, name, suffix="_report", ext=".json")
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return out_path
