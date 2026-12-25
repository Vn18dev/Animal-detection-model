"""Core YOLOv8 animal detector with carnivore highlighting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from detection.animal_classifier import AnimalClassifier, Detection
from detection.carnivore_detector import CarnivoreDetector, CarnivoreSummary
from utils.animal_database import PROJECT_ROOT, load_app_config
from utils.bounding_boxes import draw_detections


class AnimalDetector:
    """Loads a YOLO model and detects/classifies animals in frames."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        device: Optional[str] = None,
        model: Optional[Any] = None,
        filter_non_animals: Optional[bool] = None,
    ) -> None:
        self.config = load_app_config()
        model_cfg = self.config.get("model", {})
        det_cfg = self.config.get("detection", {})

        self.conf_threshold = (
            conf_threshold
            if conf_threshold is not None
            else float(model_cfg.get("confidence_threshold", 0.35))
        )
        self.iou_threshold = (
            iou_threshold
            if iou_threshold is not None
            else float(model_cfg.get("iou_threshold", 0.45))
        )
        self.image_size = int(model_cfg.get("image_size", 640))

        raw_device = device or model_cfg.get("device", "auto")
        if raw_device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(raw_device)

        use_filter = (
            filter_non_animals
            if filter_non_animals is not None
            else bool(det_cfg.get("filter_non_animals", True))
        )
        self.classifier = AnimalClassifier(filter_non_animals=use_filter)
        self.carnivore_detector = CarnivoreDetector()

        self.weights_used = self._resolve_weights(weights_path, model_cfg)
        self.model = model if model is not None else self._load_yolo_model(self.weights_used)

    @staticmethod
    def _resolve_weights(
        explicit_path: Optional[str | Path],
        model_cfg: dict,
    ) -> str:
        if explicit_path is not None and Path(explicit_path).exists():
            return str(explicit_path)

        trained = PROJECT_ROOT / str(model_cfg.get("trained_weights", "models/trained/best.pt"))
        if trained.exists() and trained.stat().st_size > 1024:
            return str(trained)

        pretrained = PROJECT_ROOT / str(
            model_cfg.get("pretrained_weights", "models/pretrained/yolov8n.pt")
        )
        if pretrained.exists() and pretrained.stat().st_size > 1024:
            return str(pretrained)

        return str(model_cfg.get("fallback_model", "yolov8n.pt"))

    @staticmethod
    def _load_yolo_model(weights: str) -> Any:
        from ultralytics import YOLO

        return YOLO(weights)

    def predict_raw(
        self,
        frame_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> List[Detection]:
        """Run inference on a BGR image and return classified Detection objects."""
        conf_val = conf if conf is not None else self.conf_threshold
        iou_val = iou if iou is not None else self.iou_threshold

        results = self.model.predict(
            source=frame_bgr,
            conf=conf_val,
            iou=iou_val,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return detections

        result = results[0]
        names = getattr(result, "names", None) or getattr(self.model, "names", {})
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        xyxy_list = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
        conf_list = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
        cls_list = boxes.cls.tolist() if hasattr(boxes.cls, "tolist") else list(boxes.cls)

        for bbox, score, cls_idx in zip(xyxy_list, conf_list, cls_list):
            idx = int(cls_idx)
            raw_label = names.get(idx, str(idx)) if isinstance(names, dict) else names[idx]
            det = self.classifier.classify(
                raw_label=str(raw_label),
                confidence=float(score),
                bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            )
            if det is not None:
                detections.append(det)

        return detections

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        show_hud: bool = True,
    ) -> Tuple[np.ndarray, List[Detection], CarnivoreSummary]:
        """Detect animals, analyze carnivores, and return annotated frame."""
        detections = self.predict_raw(frame_bgr, conf=conf, iou=iou)
        summary = self.carnivore_detector.analyze(detections)

        det_cfg = self.config.get("detection", {})
        annotated = draw_detections(
            frame_bgr,
            detections,
            show_confidence=bool(det_cfg.get("show_confidence", True)),
            show_diet_badge=bool(det_cfg.get("show_diet_badge", True)),
            show_hud=show_hud,
            thickness=int(det_cfg.get("box_thickness", 3)),
            font_scale=float(det_cfg.get("font_scale", 0.6)),
        )
        return annotated, detections, summary
