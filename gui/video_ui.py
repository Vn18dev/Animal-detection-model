"""Video Detection tab with live processing preview and post-detection playback."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2

from detection.video_detection import VideoDetectionResult, VideoDetector
from gui.components import ImagePreviewPanel, StatCard
from gui.styles import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_PRIMARY,
    BG_SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from utils.notifications import show_carnivore_popup
from utils.video_utils import get_video_info


class VideoDetectionTab(ttk.Frame):
    """Tab for uploading videos, running detection, and previewing annotated playback."""

    def __init__(self, parent: tk.Widget, video_detector: VideoDetector) -> None:
        super().__init__(parent)
        self.video_detector = video_detector
        self.current_video_path: Optional[Path] = None
        self.last_result: Optional[VideoDetectionResult] = None

        self.conf_var = tk.DoubleVar(value=self.video_detector.detector.conf_threshold)
        self.popup_always_var = tk.BooleanVar(value=False)

        self._stop_event = threading.Event()
        self._is_processing = False

        # Playback state for post-detection preview
        self._play_cap: Optional[cv2.VideoCapture] = None
        self._is_playing = False
        self._playback_after_id: Optional[str] = None
        self._playback_delay_ms = 33

        self._build_ui()

    def _build_ui(self) -> None:
        controls = tk.Frame(self, bg=BG_SURFACE, padx=14, pady=10)
        controls.pack(fill="x", padx=12, pady=(10, 8))

        ttk.Button(
            controls,
            text="Upload Video",
            style="Secondary.TButton",
            command=self._browse_video,
        ).pack(side="left", padx=(0, 8))

        self.start_btn = ttk.Button(
            controls,
            text="Detect Video",
            style="Primary.TButton",
            command=self._start_detection,
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = ttk.Button(
            controls,
            text="Stop",
            style="Danger.TButton",
            command=self._stop_detection,
            state="disabled",
        )
        self.stop_btn.pack(side="left", padx=(0, 14))

        tk.Label(
            controls, text="Confidence:", bg=BG_SURFACE, fg=TEXT_MUTED
        ).pack(side="left")

        self.conf_label = tk.Label(
            controls,
            text=f"{self.conf_var.get():.2f}",
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            width=4,
        )
        ttk.Scale(
            controls,
            from_=0.10,
            to=0.90,
            orient="horizontal",
            variable=self.conf_var,
            length=120,
            command=lambda v: self.conf_label.config(text=f"{float(v):.2f}"),
        ).pack(side="left", padx=6)
        self.conf_label.pack(side="left", padx=(0, 12))

        ttk.Checkbutton(
            controls,
            text="Popup even if 0 carnivores",
            variable=self.popup_always_var,
        ).pack(side="left")

        # Status & progress bar
        status_row = tk.Frame(self, bg=BG_PRIMARY)
        status_row.pack(fill="x", padx=14, pady=(0, 6))

        self.status_lbl = tk.Label(
            status_row,
            text="No video selected",
            bg=BG_PRIMARY,
            fg=TEXT_MUTED,
            anchor="w",
        )
        self.status_lbl.pack(side="left", fill="x", expand=True)

        self.progress = ttk.Progressbar(status_row, mode="determinate", length=240)
        self.progress.pack(side="right")

        # Main preview + right-side stats
        body = tk.Frame(self, bg=BG_PRIMARY)
        body.pack(fill="both", expand=True, padx=12, pady=4)

        left_col = tk.Frame(body, bg=BG_PRIMARY)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 12))

        self.preview_panel = ImagePreviewPanel(
            left_col,
            "Video Detection Preview (Carnivores in Red)",
            "Upload a video and click 'Detect Video'",
            max_width=760,
            max_height=430,
        )
        self.preview_panel.pack(fill="both", expand=True)

        # Playback controls for post-detection video preview
        player_bar = tk.Frame(left_col, bg=BG_SURFACE, padx=10, pady=8)
        player_bar.pack(fill="x", pady=(6, 0))

        self.play_btn = ttk.Button(
            player_bar,
            text="Play Preview",
            style="Primary.TButton",
            command=self._toggle_playback,
            state="disabled",
        )
        self.play_btn.pack(side="left", padx=(0, 8))

        self.replay_btn = ttk.Button(
            player_bar,
            text="Replay",
            style="Secondary.TButton",
            command=self._replay_video,
            state="disabled",
        )
        self.replay_btn.pack(side="left", padx=(0, 10))

        self.output_lbl = tk.Label(
            player_bar,
            text="Output video will appear here after detection",
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            anchor="w",
        )
        self.output_lbl.pack(side="left", fill="x", expand=True)

        # Stats sidebar
        right_col = tk.Frame(body, bg=BG_PRIMARY, width=250)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)

        self.frames_card = StatCard(right_col, "Frames Processed", "0", ACCENT_BLUE)
        self.frames_card.pack(fill="x", pady=(0, 8))

        self.max_animals_card = StatCard(right_col, "Peak Animals / Frame", "0", ACCENT_BLUE)
        self.max_animals_card.pack(fill="x", pady=(0, 8))

        self.max_carn_card = StatCard(right_col, "Peak Carnivores / Frame", "0", ACCENT_RED)
        self.max_carn_card.pack(fill="x", pady=(0, 8))

        self.carn_frames_card = StatCard(
            right_col, "Frames w/ Carnivores", "0", ACCENT_RED
        )
        self.carn_frames_card.pack(fill="x", pady=(0, 8))

        tk.Label(
            right_col,
            text="Detected Carnivore Species:",
            bg=BG_PRIMARY,
            fg=TEXT_MUTED,
            anchor="w",
        ).pack(fill="x", pady=(4, 2))

        self.species_box = tk.Listbox(
            right_col,
            bg=BG_SURFACE,
            fg=ACCENT_RED,
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
            highlightthickness=1,
            height=6,
        )
        self.species_box.pack(fill="both", expand=True)

    def _browse_video(self) -> None:
        if self._is_processing:
            return
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self._stop_playback()
        self.current_video_path = Path(path)
        try:
            info = get_video_info(self.current_video_path)
            self.status_lbl.config(
                text=f"Selected: {self.current_video_path.name} ({info.width}x{info.height}, {info.fps:.1f} FPS, {info.frame_count} frames)"
            )
            cap = cv2.VideoCapture(str(self.current_video_path))
            ok, first_frame = cap.read()
            cap.release()
            if ok:
                self.preview_panel.show_bgr(first_frame)
        except Exception as exc:
            messagebox.showerror("Video Error", f"Unable to open video:\n{exc}", parent=self)

    def _start_detection(self) -> None:
        if self.current_video_path is None:
            messagebox.showinfo("No Video", "Please upload a video first.", parent=self)
            return

        self._stop_playback()
        self._stop_event.clear()
        self._is_processing = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.play_btn.config(state="disabled")
        self.replay_btn.config(state="disabled")
        self.progress["value"] = 0
        self.species_box.delete(0, tk.END)

        conf = float(self.conf_var.get())
        video_path = self.current_video_path

        def on_progress(frame_idx: int, total: int, annotated_bgr, _carn_cnt: int) -> None:
            pct = (frame_idx / total * 100.0) if total > 0 else 0.0
            # Update UI periodically to keep Tkinter smooth
            if frame_idx == 1 or frame_idx % 2 == 0 or frame_idx == total:
                frame_copy = annotated_bgr.copy()
                self.after(
                    0,
                    lambda: self._update_progress_ui(frame_idx, total, pct, frame_copy),
                )

        def worker() -> None:
            try:
                result = self.video_detector.detect_video(
                    video_path,
                    conf=conf,
                    save_report=True,
                    progress_callback=on_progress,
                    stop_event=self._stop_event,
                )
                self.after(0, lambda: self._on_video_complete(result))
            except Exception as exc:
                self.after(0, lambda: self._on_video_error(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _update_progress_ui(self, frame_idx: int, total: int, pct: float, frame_bgr) -> None:
        self.progress["value"] = pct
        self.status_lbl.config(text=f"Processing frame {frame_idx}/{total} ({pct:.0f}%)")
        self.frames_card.set_value(str(frame_idx))
        self.preview_panel.show_bgr(frame_bgr)

    def _stop_detection(self) -> None:
        self._stop_event.set()
        self.status_lbl.config(text="Stopping video detection...")

    def _on_video_complete(self, result: VideoDetectionResult) -> None:
        self._is_processing = False
        self.last_result = result
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.play_btn.config(state="normal")
        self.replay_btn.config(state="normal")

        self.frames_card.set_value(str(result.frames_processed))
        self.max_animals_card.set_value(str(result.max_animals_in_frame))
        self.max_carn_card.set_value(
            str(result.max_carnivores_in_frame),
            color=ACCENT_RED if result.max_carnivores_in_frame > 0 else ACCENT_GREEN,
        )
        self.carn_frames_card.set_value(str(result.frames_with_carnivores))

        self.species_box.delete(0, tk.END)
        for sp in result.unique_carnivore_species:
            self.species_box.insert(tk.END, f"• {sp.title()}")

        self.output_lbl.config(text=f"Saved: {result.output_video_path.name}")
        self.status_lbl.config(text=f"Done! Output saved to {result.output_video_path}")

        self._open_playback(result.output_video_path, result.video_info.fps)

        show_carnivore_popup(
            carnivore_count=result.max_carnivores_in_frame,
            carnivore_species=result.unique_carnivore_species,
            parent=self,
            mode="video (peak per frame)",
            notify_when_zero=self.popup_always_var.get(),
        )

    def _on_video_error(self, exc: Exception) -> None:
        self._is_processing = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_lbl.config(text="Video detection failed.")
        messagebox.showerror("Video Detection Error", str(exc), parent=self)

    def _open_playback(self, video_path: Path, fps: float) -> None:
        self._stop_playback()
        self._play_cap = cv2.VideoCapture(str(video_path))
        self._playback_delay_ms = max(15, int(1000 / (fps if fps > 0 else 25.0)))
        if self._play_cap.isOpened():
            ok, frame = self._play_cap.read()
            if ok:
                self.preview_panel.show_bgr(frame)
            self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _toggle_playback(self) -> None:
        if self._play_cap is None:
            return
        if self._is_playing:
            self._is_playing = False
            self.play_btn.config(text="Play Preview")
            if self._playback_after_id is not None:
                self.after_cancel(self._playback_after_id)
                self._playback_after_id = None
        else:
            self._is_playing = True
            self.play_btn.config(text="Pause")
            self._schedule_next_frame()

    def _replay_video(self) -> None:
        if self._play_cap is None:
            return
        self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not self._is_playing:
            self._toggle_playback()

    def _schedule_next_frame(self) -> None:
        if not self._is_playing or self._play_cap is None:
            return
        ok, frame = self._play_cap.read()
        if not ok:
            self._is_playing = False
            self.play_btn.config(text="Play Preview")
            self._play_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return
        self.preview_panel.show_bgr(frame)
        self._playback_after_id = self.after(
            self._playback_delay_ms, self._schedule_next_frame
        )

    def _stop_playback(self) -> None:
        self._is_playing = False
        self.play_btn.config(text="Play Preview")
        if self._playback_after_id is not None:
            self.after_cancel(self._playback_after_id)
            self._playback_after_id = None
        if self._play_cap is not None:
            self._play_cap.release()
            self._play_cap = None
