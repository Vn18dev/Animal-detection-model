"""Theme colors, typography, and ttk styling for the Animal Detection GUI."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

BG_PRIMARY = "#0F172A"      # Slate 900
BG_SURFACE = "#1E293B"      # Slate 800
BG_CARD = "#263348"         # Elevated surface
BORDER_COLOR = "#334155"    # Slate 700

TEXT_PRIMARY = "#F8FAFC"    # Slate 50
TEXT_MUTED = "#94A3B8"      # Slate 400

ACCENT_BLUE = "#38BDF8"     # Sky 400
ACCENT_GREEN = "#22C55E"    # Green 500
ACCENT_RED = "#EF4444"      # Red 500 (Carnivore alert)
ACCENT_AMBER = "#F59E0B"    # Amber 500

FONT_TITLE = ("Segoe UI", 16, "bold")
FONT_SUBTITLE = ("Segoe UI", 10)
FONT_SECTION = ("Segoe UI", 11, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_STAT_VALUE = ("Segoe UI", 18, "bold")
FONT_STAT_LABEL = ("Segoe UI", 9)


def apply_theme(root: tk.Tk) -> None:
    """Configure ttk styles and root window colors."""
    root.configure(bg=BG_PRIMARY)
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure("TFrame", background=BG_PRIMARY)
    style.configure("Surface.TFrame", background=BG_SURFACE)
    style.configure("Card.TFrame", background=BG_CARD, relief="flat")

    style.configure(
        "TLabel",
        background=BG_PRIMARY,
        foreground=TEXT_PRIMARY,
        font=FONT_BODY,
    )
    style.configure(
        "Surface.TLabel",
        background=BG_SURFACE,
        foreground=TEXT_PRIMARY,
        font=FONT_BODY,
    )
    style.configure(
        "Muted.TLabel",
        background=BG_SURFACE,
        foreground=TEXT_MUTED,
        font=FONT_SUBTITLE,
    )
    style.configure(
        "Title.TLabel",
        background=BG_PRIMARY,
        foreground=TEXT_PRIMARY,
        font=FONT_TITLE,
    )

    style.configure(
        "TNotebook",
        background=BG_PRIMARY,
        borderwidth=0,
    )
    style.configure(
        "TNotebook.Tab",
        background=BG_SURFACE,
        foreground=TEXT_MUTED,
        padding=(18, 9),
        font=("Segoe UI", 10, "bold"),
        borderwidth=0,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", BG_CARD)],
        foreground=[("selected", TEXT_PRIMARY)],
    )

    style.configure(
        "Primary.TButton",
        background="#0284C7",
        foreground=TEXT_PRIMARY,
        font=("Segoe UI", 10, "bold"),
        padding=(14, 7),
        borderwidth=0,
    )
    style.map("Primary.TButton", background=[("active", "#0369A1")])

    style.configure(
        "Danger.TButton",
        background="#DC2626",
        foreground=TEXT_PRIMARY,
        font=("Segoe UI", 10, "bold"),
        padding=(14, 7),
        borderwidth=0,
    )
    style.map("Danger.TButton", background=[("active", "#B91C1C")])

    style.configure(
        "Secondary.TButton",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_BODY,
        padding=(12, 6),
        borderwidth=1,
    )
    style.map("Secondary.TButton", background=[("active", BORDER_COLOR)])

    style.configure(
        "Treeview",
        background=BG_SURFACE,
        foreground=TEXT_PRIMARY,
        fieldbackground=BG_SURFACE,
        rowheight=26,
        font=FONT_BODY,
        borderwidth=0,
    )
    style.configure(
        "Treeview.Heading",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=("Segoe UI", 9, "bold"),
        borderwidth=0,
    )
