"""Streamlit interface for image and video animal detection."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detection.detector import AnimalDetector
from detection.image_detection import ImageDetectionResult, ImageDetector
from detection.video_detection import VideoDetectionResult, VideoDetector
from utils.animal_database import load_app_config


@st.cache_resource(show_spinner="Loading the animal detection model...")
def load_detector() -> AnimalDetector:
    return AnimalDetector()


def _upload_signature(
    data: bytes, confidence: float, iou: float
) -> tuple[str, float, float]:
    return hashlib.sha256(data).hexdigest(), confidence, iou


def _safe_filename(name: str) -> str:
    return Path(name.replace("\\", "/")).name or "upload"


def _render_image_result(result: ImageDetectionResult, source_name: str) -> None:
    original_column, result_column = st.columns(2)
    with original_column:
        st.image(
            result.original_bgr,
            channels="BGR",
            caption="Original image",
            use_container_width=True,
        )
    with result_column:
        st.image(
            result.annotated_bgr,
            channels="BGR",
            caption="Detection result (carnivores highlighted in red)",
            use_container_width=True,
        )

    total_column, carnivore_column, species_column = st.columns(3)
    total_column.metric("Animals detected", result.summary.total_animals)
    carnivore_column.metric("Carnivores", result.summary.carnivore_count)
    species_column.metric("Distinct species", len(result.summary.species_counts))

    if result.detections:
        st.subheader("Detections")
        st.dataframe(
            pd.DataFrame([detection.to_dict() for detection in result.detections]),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No animals were detected in this image.")

    report = {
        "source": source_name,
        "total_animals": result.summary.total_animals,
        "carnivore_count": result.summary.carnivore_count,
        "carnivore_species": result.summary.carnivore_species,
        "species_counts": result.summary.species_counts,
        "detections": [detection.to_dict() for detection in result.detections],
    }
    encoded_image_ok, encoded_image = cv2.imencode(".jpg", result.annotated_bgr)
    if not encoded_image_ok:
        st.error("Could not encode the annotated image for download.")
    else:
        download_column, report_column = st.columns(2)
        download_column.download_button(
            "Download annotated image",
            data=encoded_image.tobytes(),
            file_name=f"{Path(source_name).stem or 'image'}_detected.jpg",
            mime="image/jpeg",
            use_container_width=True,
        )
        report_column.download_button(
            "Download detection report",
            data=json.dumps(report, indent=2),
            file_name=f"{Path(source_name).stem or 'image'}_report.json",
            mime="application/json",
            use_container_width=True,
        )


def _render_video_result(
    result: VideoDetectionResult, video_bytes: bytes, source_name: str
) -> None:
    st.video(video_bytes)
    st.caption("Annotated video (carnivores highlighted in red)")

    metrics = st.columns(4)
    metrics[0].metric("Frames processed", result.frames_processed)
    metrics[1].metric("Peak animals / frame", result.max_animals_in_frame)
    metrics[2].metric("Peak carnivores / frame", result.max_carnivores_in_frame)
    metrics[3].metric("Frames with carnivores", result.frames_with_carnivores)

    if result.all_species_counts:
        st.subheader("Detected species")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Species": species,
                        "Carnivore": species in result.carnivore_species_counts,
                        "Frame detections": count,
                    }
                    for species, count in sorted(result.all_species_counts.items())
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No animals were detected in this video.")

    report = {
        "source": source_name,
        "frames_processed": result.frames_processed,
        "max_animals_in_frame": result.max_animals_in_frame,
        "max_carnivores_in_frame": result.max_carnivores_in_frame,
        "frames_with_carnivores": result.frames_with_carnivores,
        "carnivore_species_frame_hits": result.carnivore_species_counts,
        "all_species_frame_hits": result.all_species_counts,
    }
    video_stem = Path(source_name).stem or "video"
    download_column, report_column = st.columns(2)
    download_column.download_button(
        "Download annotated video",
        data=video_bytes,
        file_name=f"{video_stem}_detected.mp4",
        mime="video/mp4",
        use_container_width=True,
    )
    report_column.download_button(
        "Download detection report",
        data=json.dumps(report, indent=2),
        file_name=f"{video_stem}_report.json",
        mime="application/json",
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Animal Detection System",
        page_icon="🐾",
        layout="wide",
    )
    st.title("Animal Detection and Classification")
    st.write(
        "Upload an image or video to detect animals, view species and carnivore "
        "summaries, and download the annotated result."
    )

    model_config = load_app_config().get("model", {})
    with st.sidebar:
        st.header("Detection settings")
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(model_config.get("confidence_threshold", 0.35)),
            step=0.05,
        )
        iou = st.slider(
            "IoU threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(model_config.get("iou_threshold", 0.45)),
            step=0.05,
        )
        st.caption("The model loads the first time you run a detection.")

    image_tab, video_tab = st.tabs(["Image detection", "Video detection"])

    with image_tab:
        image_file = st.file_uploader(
            "Choose an image",
            type=("jpg", "jpeg", "png", "bmp", "webp"),
            key="animal_image_upload",
        )
        if image_file is not None:
            image_bytes = image_file.getvalue()
            image_signature = _upload_signature(image_bytes, confidence, iou)
            st.image(image_bytes, caption="Uploaded image", use_container_width=True)

            if st.button("Detect animals", type="primary", key="detect_image"):
                try:
                    detector = load_detector()
                    with tempfile.TemporaryDirectory() as temp_dir:
                        image_path = Path(temp_dir) / _safe_filename(image_file.name)
                        image_path.write_bytes(image_bytes)
                        result = ImageDetector(detector).detect_image(
                            image_path,
                            conf=confidence,
                            iou=iou,
                        )
                    st.session_state["animal_image_result"] = {
                        "signature": image_signature,
                        "result": result,
                    }
                except Exception as exc:
                    st.error(f"Image detection failed: {exc}")

            stored_result = st.session_state.get("animal_image_result")
            if stored_result and stored_result["signature"] == image_signature:
                _render_image_result(stored_result["result"], image_file.name)

    with video_tab:
        video_file = st.file_uploader(
            "Choose a video",
            type=("mp4", "avi", "mov", "mkv", "webm"),
            key="animal_video_upload",
        )
        if video_file is not None:
            video_bytes = video_file.getvalue()
            video_signature = _upload_signature(video_bytes, confidence, iou)
            st.video(video_bytes)

            if st.button("Detect animals in video", type="primary", key="detect_video"):
                try:
                    detector = load_detector()
                    progress = st.progress(0, text="Preparing video...")
                    preview = st.empty()
                    with tempfile.TemporaryDirectory() as temp_dir:
                        video_name = _safe_filename(video_file.name)
                        suffix = Path(video_name).suffix or ".mp4"
                        input_path = Path(temp_dir) / f"input{suffix}"
                        output_path = Path(temp_dir) / "annotated.mp4"
                        input_path.write_bytes(video_bytes)

                        def update_progress(
                            frame_index: int,
                            frame_total: int,
                            frame_bgr: np.ndarray,
                            carnivore_count: int,
                        ) -> None:
                            interval = max(1, frame_total // 100)
                            if (
                                frame_index == 1
                                or frame_index % interval == 0
                                or frame_index >= frame_total
                            ):
                                progress.progress(
                                    min(frame_index / max(frame_total, 1), 1.0),
                                    text=f"Processing frame {frame_index} of {frame_total}",
                                )
                                preview.image(
                                    frame_bgr,
                                    channels="BGR",
                                    caption=(
                                        f"Frame {frame_index}: "
                                        f"{carnivore_count} carnivore(s)"
                                    ),
                                    use_container_width=True,
                                )

                        result = VideoDetector(detector).detect_video(
                            input_path,
                            output_path=output_path,
                            conf=confidence,
                            iou=iou,
                            progress_callback=update_progress,
                        )
                        if result.frames_processed == 0:
                            raise ValueError("No readable frames were found in this video.")
                        processed_video = output_path.read_bytes()

                    st.session_state["animal_video_result"] = {
                        "signature": video_signature,
                        "result": result,
                        "video": processed_video,
                    }
                except Exception as exc:
                    st.error(f"Video detection failed: {exc}")

            stored_result = st.session_state.get("animal_video_result")
            if stored_result and stored_result["signature"] == video_signature:
                _render_video_result(
                    stored_result["result"],
                    stored_result["video"],
                    video_file.name,
                )


if __name__ == "__main__":
    main()
