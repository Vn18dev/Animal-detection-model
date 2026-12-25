"""Unit tests for AnimalDetector, bounding box colors, and ImageDetector."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from detection.detector import AnimalDetector
from detection.image_detection import ImageDetector
from utils.bounding_boxes import CARNIVORE_BGR, HERBIVORE_BGR, get_diet_color


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)


class _FakeModel:
    names = {0: "lion", 1: "cow", 2: "person"}

    def predict(self, source, **_kwargs):
        boxes = _FakeBoxes(
            xyxy=[[20, 30, 120, 130], [150, 40, 250, 140], [260, 10, 300, 100]],
            conf=[0.91, 0.87, 0.99],
            cls=[0, 1, 2],
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class TestDetectionPipeline(unittest.TestCase):
    def test_carnivore_color_is_red(self) -> None:
        self.assertEqual(get_diet_color("carnivore", is_carnivore=True), (0, 0, 255))
        self.assertEqual(get_diet_color("herbivore", is_carnivore=False), HERBIVORE_BGR)

    def test_detect_frame_highlights_carnivore_in_red(self) -> None:
        detector = AnimalDetector(model=_FakeModel(), filter_non_animals=True)
        frame = np.zeros((200, 320, 3), dtype=np.uint8)

        annotated, detections, summary = detector.detect_frame(frame)
        self.assertEqual(len(detections), 2)  # person filtered out
        self.assertEqual(summary.carnivore_count, 1)
        self.assertEqual(summary.carnivore_species, ["lion"])

        # Verify red pixels were drawn along the lion's bounding box bottom border
        bottom_edge_pixel = annotated[130, 70]
        self.assertEqual(tuple(int(c) for c in bottom_edge_pixel), CARNIVORE_BGR)

    def test_image_detector_with_file(self) -> None:
        detector = AnimalDetector(model=_FakeModel(), filter_non_animals=True)
        img_detector = ImageDetector(detector=detector)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "test_scene.jpg"
            cv2.imwrite(str(img_path), np.zeros((200, 320, 3), dtype=np.uint8))

            result = img_detector.detect_image(img_path)
            self.assertEqual(result.summary.total_animals, 2)
            self.assertEqual(result.summary.carnivore_count, 1)
            self.assertEqual(result.annotated_bgr.shape, (200, 320, 3))


if __name__ == "__main__":
    unittest.main()
