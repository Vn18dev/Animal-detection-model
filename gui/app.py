"""Main desktop GUI entry point for the Animal Detection System."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Optional

from PIL import Image, ImageTk

from detection.detector import AnimalDetector
from detection.image_detection import ImageDetector
from detection.video_detection import VideoDetector
from gui.image_ui import ImageDetectionTab
from gui.styles import (
    ACCENT_GREEN,
    BG_PRIMARY,
    BG_SURFACE,
    TEXT_MUTED,
    apply_theme,
)
from gui.video_ui import VideoDetectionTab
from utils.animal_database import PROJECT_ROOT, load_app_config


class AnimalDetectionApp(tk.Tk):
    """Main application window hosting Image and Video detection tabs."""

    def __init__(self, detector: Optional[AnimalDetector] = None) -> None:
        super().__init__()
        cfg = load_app_config()
        app_cfg = cfg.get("app", {})

        self.title(str(app_cfg.get("name", "Animal Detection System")))
        self.geometry(str(app_cfg.get("window_size", "1280x820")))
        self.minsize(1040, 700)

        apply_theme(self)

        self.detector = detector or AnimalDetector()
        self.image_detector = ImageDetector(self.detector)
        self.video_detector = VideoDetector(self.detector)
        self._logo_photo: Optional[ImageTk.PhotoImage] = None

        self._build_header()
        self._build_tabs()

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=BG_PRIMARY, padx=16, pady=12)
        header.pack(fill="x")

        logo_path = PROJECT_ROOT / "assets" / "logo.png"
        if logo_path.exists():
            try:
                img = Image.open(logo_path).resize((40, 40), Image.Resampling.LANCZOS)
                self._logo_photo = ImageTk.PhotoImage(img)
                tk.Label(header, image=self._logo_photo, bg=BG_PRIMARY).pack(
                    side="left", padx=(0, 10)
                )
            except Exception:
                pass

        title_col = tk.Frame(header, bg=BG_PRIMARY)
        title_col.pack(side="left")

        ttk.Label(
            title_col,
            text="Animal Detection & Carnivore Alert System",
            style="Title.TLabel",
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Multi-species detection  •  Carnivores highlighted in RED  •  Image & Video preview",
            bg=BG_PRIMARY,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        weights_name = Path(self.detector.weights_used).name
        badge = tk.Label(
            header,
            text=f"Model: {weights_name} ({self.detector.device})",
            bg=BG_SURFACE,
            fg=ACCENT_GREEN,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        )
        badge.pack(side="right")

    def _build_tabs(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.image_tab = ImageDetectionTab(notebook, self.image_detector)
        self.video_tab = VideoDetectionTab(notebook, self.video_detector)

        notebook.add(self.image_tab, text="  Image Detection  ")
        notebook.add(self.video_tab, text="  Video Detection  ")


def main() -> None:
    app = AnimalDetectionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
