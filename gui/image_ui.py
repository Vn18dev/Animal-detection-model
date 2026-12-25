"""Image Detection tab for the Animal Detection System GUI."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from detection.image_detection import ImageDetectionResult, ImageDetector
from gui.components import DetectionTable, ImagePreviewPanel, StatCard
from gui.styles import (
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_PRIMARY,
    BG_SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from utils.animal_database import PROJECT_ROOT
from utils.image_utils import (
    generate_output_path,
    load_image_bgr,
    save_detection_report,
    save_image_bgr,
)
from utils.notifications import show_carnivore_popup


class ImageDetectionTab(ttk.Frame):
    """Tab providing image upload, detection, side-by-side preview, and carnivore alerts."""

    def __init__(self, parent: tk.Widget, image_detector: ImageDetector) -> None:
        super().__init__(parent)
        self.image_detector = image_detector
        self.current_image_path: Optional[Path] = None
        self.last_result: Optional[ImageDetectionResult] = None

        self.conf_var = tk.DoubleVar(value=self.image_detector.detector.conf_threshold)
        self.popup_always_var = tk.BooleanVar(value=False)

        self._build_ui()

    def _build_ui(self) -> None:
        # Top control bar
        controls = tk.Frame(self, bg=BG_SURFACE, padx=14, pady=10)
        controls.pack(fill="x", padx=12, pady=(10, 8))

        ttk.Button(
            controls,
            text="Upload Image",
            style="Secondary.TButton",
            command=self._browse_image,
        ).pack(side="left", padx=(0, 8))

        self.detect_btn = ttk.Button(
            controls,
            text="Run Detection",
            style="Primary.TButton",
            command=self._run_detection,
        )
        self.detect_btn.pack(side="left", padx=(0, 14))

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
            length=130,
            command=lambda v: self.conf_label.config(text=f"{float(v):.2f}"),
        ).pack(side="left", padx=6)
        self.conf_label.pack(side="left", padx=(0, 12))

        ttk.Checkbutton(
            controls,
            text="Popup even if 0 carnivores",
            variable=self.popup_always_var,
        ).pack(side="left", padx=(0, 12))

        ttk.Button(
            controls,
            text="Save Annotated",
            style="Secondary.TButton",
            command=self._save_annotated,
        ).pack(side="right", padx=(8, 0))

        ttk.Button(
            controls,
            text="Export Report",
            style="Secondary.TButton",
            command=self._export_report,
        ).pack(side="right")

        # File path indicator
        self.file_lbl = tk.Label(
            self,
            text="No image selected",
            bg=BG_PRIMARY,
            fg=TEXT_MUTED,
            anchor="w",
        )
        self.file_lbl.pack(fill="x", padx=14, pady=(0, 6))

        # Dual preview area (Original vs Annotated)
        previews = tk.Frame(self, bg=BG_PRIMARY)
        previews.pack(fill="both", expand=True, padx=12, pady=4)
        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)
        previews.rowconfigure(0, weight=1)

        self.original_panel = ImagePreviewPanel(
            previews, "Original Image", "Select an image to preview"
        )
        self.original_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.result_panel = ImagePreviewPanel(
            previews, "Detection Preview (Carnivores in Red)", "Run detection to preview"
        )
        self.result_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        # Bottom stats + detection breakdown table
        bottom = tk.Frame(self, bg=BG_PRIMARY)
        bottom.pack(fill="x", padx=12, pady=(8, 12))

        stats_col = tk.Frame(bottom, bg=BG_PRIMARY)
        stats_col.pack(side="left", fill="y", padx=(0, 12))

        self.total_card = StatCard(stats_col, "Total Animals", "0", ACCENT_BLUE)
        self.total_card.pack(fill="x", pady=(0, 6))

        self.carnivore_card = StatCard(stats_col, "Carnivores Detected", "0", ACCENT_RED)
        self.carnivore_card.pack(fill="x", pady=(0, 6))

        self.species_card = StatCard(stats_col, "Distinct Species", "0", ACCENT_GREEN)
        self.species_card.pack(fill="x")

        self.table = DetectionTable(bottom)
        self.table.pack(side="left", fill="both", expand=True)

    def _browse_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Animal Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.current_image_path = Path(path)
        self.file_lbl.config(text=f"Selected: {self.current_image_path}")
        try:
            bgr = load_image_bgr(self.current_image_path)
            self.original_panel.show_bgr(bgr)
            self.result_panel.clear("Click 'Run Detection' to analyze")
        except Exception as exc:
            messagebox.showerror("Image Error", f"Failed to load image:\n{exc}", parent=self)

    def _run_detection(self) -> None:
        if self.current_image_path is None:
            messagebox.showinfo("No Image", "Please upload an image first.", parent=self)
            return

        self.detect_btn.config(state="disabled")
        self.file_lbl.config(text=f"Running detection on {self.current_image_path.name}...")
        conf = float(self.conf_var.get())
        img_path = self.current_image_path

        def worker() -> None:
            try:
                result = self.image_detector.detect_image(img_path, conf=conf)
                self.after(0, lambda: self._on_detection_complete(result))
            except Exception as exc:
                self.after(0, lambda: self._on_detection_error(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_detection_complete(self, result: ImageDetectionResult) -> None:
        self.detect_btn.config(state="normal")
        self.last_result = result
        self.file_lbl.config(text=f"Completed: {self.current_image_path}")

        self.result_panel.show_bgr(result.annotated_bgr)
        self.total_card.set_value(str(result.summary.total_animals))
        self.carnivore_card.set_value(
            str(result.summary.carnivore_count),
            color=ACCENT_RED if result.summary.carnivore_count > 0 else ACCENT_GREEN,
        )
        self.species_card.set_value(str(len(result.summary.species_counts)))
        self.table.populate(result.detections)

        show_carnivore_popup(
            carnivore_count=result.summary.carnivore_count,
            carnivore_species=result.summary.carnivore_species,
            parent=self,
            mode="image",
            notify_when_zero=self.popup_always_var.get(),
        )

    def _on_detection_error(self, exc: Exception) -> None:
        self.detect_btn.config(state="normal")
        self.file_lbl.config(text="Detection failed.")
        messagebox.showerror("Detection Error", str(exc), parent=self)

    def _save_annotated(self) -> None:
        if self.last_result is None or self.current_image_path is None:
            messagebox.showinfo("No Result", "Run detection before saving.", parent=self)
            return
        out_path = generate_output_path(
            PROJECT_ROOT / "outputs" / "images", self.current_image_path.name, ext=".jpg"
        )
        saved = save_image_bgr(self.last_result.annotated_bgr, out_path)
        messagebox.showinfo("Saved", f"Annotated image saved to:\n{saved}", parent=self)

    def _export_report(self) -> None:
        if self.last_result is None or self.current_image_path is None:
            messagebox.showinfo("No Result", "Run detection before exporting.", parent=self)
            return
        report = {
            "source": str(self.current_image_path),
            "total_animals": self.last_result.summary.total_animals,
            "carnivore_count": self.last_result.summary.carnivore_count,
            "carnivore_species": self.last_result.summary.carnivore_species,
            "species_counts": self.last_result.summary.species_counts,
            "detections": [d.to_dict() for d in self.last_result.detections],
        }
        saved = save_detection_report(
            report, PROJECT_ROOT / "outputs" / "reports", name=self.current_image_path.stem
        )
        messagebox.showinfo("Report Exported", f"Report saved to:\n{saved}", parent=self)
