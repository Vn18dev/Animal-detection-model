"""Image detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from detection.animal_classifier import Detection
from detection.carnivore_detector import CarnivoreSummary
from detection.detector import AnimalDetector
from utils.animal_database import PROJECT_ROOT
from utils.image_utils import (
    generate_output_path,
    load_image_bgr,
    save_detection_report,
    save_image_bgr,
)


@dataclass
class ImageDetectionResult:
    """Result returned after running detection on an image."""

    original_bgr: np.ndarray
    annotated_bgr: np.ndarray
    detections: List[Detection]
    summary: CarnivoreSummary
    saved_image_path: Optional[Path] = None
    saved_report_path: Optional[Path] = None


class ImageDetector:
    """High-level image detection runner."""

    def __init__(self, detector: Optional[AnimalDetector] = None) -> None:
        self.detector = detector or AnimalDetector()

    def detect_image(
        self,
        image_path: str | Path,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        save_output: bool = False,
        save_report: bool = False,
    ) -> ImageDetectionResult:
        """Load an image file, detect animals, and optionally save outputs."""
        src = Path(image_path)
        original = load_image_bgr(src)
        annotated, detections, summary = self.detector.detect_frame(
            original, conf=conf, iou=iou
        )

        saved_img = None
        saved_rep = None

        if save_output:
            out_path = generate_output_path(
                PROJECT_ROOT / "outputs" / "images", src.name, ext=".jpg"
            )
            saved_img = save_image_bgr(annotated, out_path)

        if save_report:
            report_data = {
                "source": str(src),
                "total_animals": summary.total_animals,
                "carnivore_count": summary.carnivore_count,
                "carnivore_species": summary.carnivore_species,
                "species_counts": summary.species_counts,
                "detections": [d.to_dict() for d in detections],
            }
            saved_rep = save_detection_report(
                report_data, PROJECT_ROOT / "outputs" / "reports", name=src.stem
            )

        return ImageDetectionResult(
            original_bgr=original,
            annotated_bgr=annotated,
            detections=detections,
            summary=summary,
            saved_image_path=saved_img,
            saved_report_path=saved_rep,
        )
