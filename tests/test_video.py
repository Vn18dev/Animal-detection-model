"""Unit tests for VideoDetector pipeline."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from detection.detector import AnimalDetector
from detection.video_detection import VideoDetector


class _FakeVideoBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)


class _FakeVideoModel:
    names = {0: "tiger", 1: "deer"}

    def predict(self, source, **_kwargs):
        boxes = _FakeVideoBoxes(
            xyxy=[[10, 20, 90, 100], [120, 20, 200, 100]],
            conf=[0.93, 0.85],
            cls=[0, 1],
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class TestVideoDetection(unittest.TestCase):
    def test_video_detection_writes_output_and_counts_carnivores(self) -> None:
        detector = AnimalDetector(model=_FakeVideoModel(), filter_non_animals=True)
        video_detector = VideoDetector(detector=detector)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_video = tmp_dir / "sample.mp4"
            out_video = tmp_dir / "out.mp4"

            writer = cv2.VideoWriter(
                str(in_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (240, 160)
            )
            for _ in range(4):
                writer.write(np.zeros((160, 240, 3), dtype=np.uint8))
            writer.release()

            result = video_detector.detect_video(in_video, output_path=out_video)
            self.assertEqual(result.frames_processed, 4)
            self.assertEqual(result.max_animals_in_frame, 2)
            self.assertEqual(result.max_carnivores_in_frame, 1)
            self.assertEqual(result.frames_with_carnivores, 4)
            self.assertEqual(result.unique_carnivore_species, ["tiger"])
            self.assertTrue(out_video.exists())


if __name__ == "__main__":
    unittest.main()
