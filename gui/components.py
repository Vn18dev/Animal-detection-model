"""Reusable UI widgets for the Animal Detection System GUI."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Iterable, Optional

import numpy as np
from PIL import ImageTk

from detection.animal_classifier import Detection
from gui.styles import (
    ACCENT_RED,
    BG_CARD,
    BG_SURFACE,
    BORDER_COLOR,
    FONT_SECTION,
    FONT_STAT_LABEL,
    FONT_STAT_VALUE,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from utils.image_utils import resize_for_preview


class StatCard(tk.Frame):
    """Compact metric card with a label and large value."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        initial_value: str = "0",
        accent_color: str = TEXT_PRIMARY,
    ) -> None:
        super().__init__(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        self._title_lbl = tk.Label(
            self,
            text=title,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=FONT_STAT_LABEL,
            anchor="w",
        )
        self._title_lbl.pack(fill="x")

        self._value_lbl = tk.Label(
            self,
            text=initial_value,
            bg=BG_CARD,
            fg=accent_color,
            font=FONT_STAT_VALUE,
            anchor="w",
        )
        self._value_lbl.pack(fill="x", pady=(2, 0))

    def set_value(self, value: str, color: Optional[str] = None) -> None:
        self._value_lbl.config(text=value)
        if color is not None:
            self._value_lbl.config(fg=color)


class ImagePreviewPanel(tk.Frame):
    """Titled image preview panel that scales BGR frames cleanly."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        placeholder: str = "No image loaded",
        max_width: int = 540,
        max_height: int = 400,
    ) -> None:
        super().__init__(
            parent,
            bg=BG_SURFACE,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
        )
        self.max_width = max_width
        self.max_height = max_height
        self._photo: Optional[ImageTk.PhotoImage] = None

        header = tk.Label(
            self,
            text=title,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=FONT_SECTION,
            anchor="w",
            padx=12,
            pady=7,
        )
        header.pack(fill="x")

        self._canvas_lbl = tk.Label(
            self,
            text=placeholder,
            bg=BG_SURFACE,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10),
        )
        self._canvas_lbl.pack(fill="both", expand=True, padx=8, pady=8)

    def show_bgr(self, frame_bgr: np.ndarray) -> None:
        pil_img = resize_for_preview(
            frame_bgr, max_width=self.max_width, max_height=self.max_height
        )
        self._photo = ImageTk.PhotoImage(pil_img)
        self._canvas_lbl.config(image=self._photo, text="")

    def clear(self, placeholder: str = "No image loaded") -> None:
        self._photo = None
        self._canvas_lbl.config(image="", text=placeholder)


class DetectionTable(ttk.Frame):
    """Treeview table listing detected animals, highlighting carnivores in red."""

    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent, style="Surface.TFrame")
        columns = ("species", "diet", "danger", "confidence")
        self.tree = ttk.Treeview(
            self, columns=columns, show="headings", height=7, selectmode="browse"
        )
        self.tree.heading("species", text="Species")
        self.tree.heading("diet", text="Diet")
        self.tree.heading("danger", text="Risk")
        self.tree.heading("confidence", text="Confidence")

        self.tree.column("species", width=150, anchor="w")
        self.tree.column("diet", width=110, anchor="center")
        self.tree.column("danger", width=90, anchor="center")
        self.tree.column("confidence", width=100, anchor="center")

        self.tree.tag_configure("carnivore", foreground=ACCENT_RED)
        self.tree.tag_configure("normal", foreground=TEXT_PRIMARY)

        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def populate(self, detections: Iterable[Detection]) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        for det in detections:
            tag = "carnivore" if det.is_carnivore else "normal"
            diet_label = "CARNIVORE" if det.is_carnivore else det.diet.title()
            self.tree.insert(
                "",
                "end",
                values=(
                    det.species.title(),
                    diet_label,
                    det.danger_level.upper(),
                    f"{det.confidence:.1%}",
                ),
                tags=(tag,),
            )
