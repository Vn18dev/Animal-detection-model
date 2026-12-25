"""Video detection pipeline with frame-by-frame annotation and carnivore tracking."""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from detection.detector import AnimalDetector
from utils.animal_database import PROJECT_ROOT
from utils.image_utils import generate_output_path, save_detection_report
from utils.video_utils import (
    VideoInfo,
    create_video_writer,
    get_video_info,
    iter_video_frames,
)


@dataclass
class VideoDetectionResult:
    """Aggregated results for a processed video."""

    source_path: Path
    output_video_path: Path
    video_info: VideoInfo
    frames_processed: int
    max_animals_in_frame: int
    max_carnivores_in_frame: int
    frames_with_carnivores: int
    carnivore_species_counts: Dict[str, int] = field(default_factory=dict)
    all_species_counts: Dict[str, int] = field(default_factory=dict)
    saved_report_path: Optional[Path] = None

    @property
    def unique_carnivore_species(self) -> List[str]:
        return sorted(self.carnivore_species_counts.keys())


class VideoDetector:
    """Processes video files frame by frame, highlighting carnivores in red."""

    def __init__(self, detector: Optional[AnimalDetector] = None) -> None:
        self.detector = detector or AnimalDetector()

    def detect_video(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        save_report: bool = False,
        progress_callback: Optional[Callable[[int, int, np.ndarray, int], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> VideoDetectionResult:
        """Run detection across all frames of a video and write annotated output.

        progress_callback receives (frame_idx, total_frames, annotated_bgr, frame_carnivore_count).
        """
        src = Path(video_path)
        info = get_video_info(src)

        out_video = (
            Path(output_path)
            if output_path is not None
            else generate_output_path(
                PROJECT_ROOT / "outputs" / "videos", src.name, ext=".mp4"
            )
        )

        writer = create_video_writer(
            out_video, width=info.width, height=info.height, fps=info.fps
        )

        frames_processed = 0
        max_animals = 0
        max_carnivores = 0
        frames_with_carnivores = 0
        species_frame_hits: Counter[str] = Counter()
        carnivore_frame_hits: Counter[str] = Counter()

        try:
            for idx, frame in iter_video_frames(src):
                if stop_event is not None and stop_event.is_set():
                    break

                annotated, detections, summary = self.detector.detect_frame(
                    frame, conf=conf, iou=iou
                )
                writer.write(annotated)
                frames_processed += 1

                max_animals = max(max_animals, summary.total_animals)
                max_carnivores = max(max_carnivores, summary.carnivore_count)
                if summary.carnivore_count > 0:
                    frames_with_carnivores += 1

                for det in detections:
                    species_frame_hits[det.species] += 1
                    if det.is_carnivore:
                        carnivore_frame_hits[det.species] += 1

                if progress_callback is not None:
                    progress_callback(
                        idx + 1,
                        max(info.frame_count, idx + 1),
                        annotated,
                        summary.carnivore_count,
                    )
        finally:
            writer.release()

        saved_rep = None
        if save_report:
            report_data = {
                "source": str(src),
                "output_video": str(out_video),
                "frames_processed": frames_processed,
                "max_animals_in_frame": max_animals,
                "max_carnivores_in_frame": max_carnivores,
                "frames_with_carnivores": frames_with_carnivores,
                "carnivore_species_frame_hits": dict(carnivore_frame_hits),
                "all_species_frame_hits": dict(species_frame_hits),
            }
            saved_rep = save_detection_report(
                report_data, PROJECT_ROOT / "outputs" / "reports", name=src.stem
            )

        return VideoDetectionResult(
            source_path=src,
            output_video_path=out_video,
            video_info=info,
            frames_processed=frames_processed,
            max_animals_in_frame=max_animals,
            max_carnivores_in_frame=max_carnivores,
            frames_with_carnivores=frames_with_carnivores,
            carnivore_species_counts=dict(carnivore_frame_hits),
            all_species_counts=dict(species_frame_hits),
            saved_report_path=saved_rep,
        )
