"""Bounding box rendering utilities with red highlighting for carnivores."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence, Tuple

import cv2
import numpy as np

# Default BGR colors
CARNIVORE_BGR: Tuple[int, int, int] = (0, 0, 255)    # Bright Red
HERBIVORE_BGR: Tuple[int, int, int] = (60, 180, 75)   # Green
OMNIVORE_BGR: Tuple[int, int, int] = (0, 165, 255)    # Amber / Orange
UNKNOWN_BGR: Tuple[int, int, int] = (200, 200, 50)    # Teal


def get_diet_color(diet: str, is_carnivore: bool = False) -> Tuple[int, int, int]:
    """Return BGR color for a given dietary category."""
    if is_carnivore or str(diet).lower() == "carnivore":
        return CARNIVORE_BGR
    normalized = str(diet).lower()
    if normalized == "herbivore":
        return HERBIVORE_BGR
    if normalized == "omnivore":
        return OMNIVORE_BGR
    return UNKNOWN_BGR


def _get_field(det: Any, key: str, default: Any = None) -> Any:
    if isinstance(det, Mapping):
        return det.get(key, default)
    return getattr(det, key, default)


def draw_detections(
    frame: np.ndarray,
    detections: Iterable[Any],
    show_confidence: bool = True,
    show_diet_badge: bool = True,
    show_hud: bool = True,
    thickness: int = 3,
    font_scale: float = 0.6,
) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the BGR frame.

    Carnivorous animals are highlighted in red with a [CARNIVORE] tag.
    """
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    total_count = 0
    carnivore_count = 0

    for det in detections:
        bbox: Sequence[float] = _get_field(det, "bbox", (0, 0, 0, 0))
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        species = str(_get_field(det, "species", "animal")).title()
        confidence = float(_get_field(det, "confidence", 0.0))
        diet = str(_get_field(det, "diet", "unknown")).lower()
        is_carnivore = bool(_get_field(det, "is_carnivore", diet == "carnivore"))

        total_count += 1
        if is_carnivore:
            carnivore_count += 1

        color = get_diet_color(diet, is_carnivore=is_carnivore)
        box_thickness = thickness + 1 if is_carnivore else thickness
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

        # Build label string
        parts = [species]
        if show_diet_badge:
            tag = "CARNIVORE" if is_carnivore else diet.upper()
            parts.append(f"[{tag}]")
        if show_confidence:
            parts.append(f"{confidence:.0%}")
        label = " ".join(parts)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
        )
        label_y_top = max(0, y1 - text_h - baseline - 8)
        label_y_bottom = max(text_h + baseline + 8, y1)
        label_x_right = min(width - 1, x1 + text_w + 10)

        cv2.rectangle(
            annotated,
            (x1, label_y_top),
            (label_x_right, label_y_bottom),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_y_bottom - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if show_hud:
        hud_text = f"Animals: {total_count}  |  Carnivores: {carnivore_count}"
        hud_color = (0, 0, 200) if carnivore_count > 0 else (40, 40, 40)
        (hw, hh), hb = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(annotated, (10, 10), (24 + hw, 24 + hh + hb), hud_color, -1)
        cv2.putText(
            annotated,
            hud_text,
            (17, 17 + hh),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated
