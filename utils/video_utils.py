"""Video I/O, metadata inspection, and frame processing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """Basic metadata for a video file."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def get_video_info(video_path: str | Path) -> VideoInfo:
    """Read resolution, FPS, and frame count from a video file."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoInfo(
            path=path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
        )
    finally:
        cap.release()


def iter_video_frames(
    video_path: str | Path,
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """Yield (frame_index, frame_bgr) pairs from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def create_video_writer(
    output_path: str | Path,
    width: int,
    height: int,
    fps: float = 25.0,
) -> cv2.VideoWriter:
    """Create an OpenCV VideoWriter with safe codec fallbacks."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps > 0 else 25.0

    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out), fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()

    raise IOError(f"Could not initialize VideoWriter for {out}")
