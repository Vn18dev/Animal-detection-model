"""Pop-up notification utilities for carnivore detection alerts."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Optional


def format_carnivore_message(
    carnivore_count: int,
    carnivore_species: Iterable[str],
    mode: str = "image",
) -> str:
    """Build a human-readable alert message for detected carnivorous animals."""
    species_counts = Counter(s.title() for s in carnivore_species if s)
    if carnivore_count <= 0:
        return f"No carnivorous animals detected in the {mode}."

    breakdown = ", ".join(
        f"{name} x{cnt}" if cnt > 1 else name
        for name, cnt in sorted(species_counts.items())
    )
    noun = "carnivorous animal" if carnivore_count == 1 else "carnivorous animals"
    header = (
        f"ALERT: {carnivore_count} {noun} detected in the {mode}!"
    )
    if breakdown:
        return f"{header}\n\nDetected Carnivore Species:\n{breakdown}\n\nCarnivores are highlighted in RED."
    return f"{header}\n\nCarnivores are highlighted in RED."


def show_carnivore_popup(
    carnivore_count: int,
    carnivore_species: Iterable[str],
    parent: Optional[object] = None,
    mode: str = "image",
    notify_when_zero: bool = False,
) -> bool:
    """Display a Tkinter pop-up reporting the number of detected carnivores.

    Returns True if a pop-up was shown, False otherwise.
    """
    if carnivore_count <= 0 and not notify_when_zero:
        return False

    message = format_carnivore_message(carnivore_count, carnivore_species, mode=mode)
    title = (
        "Carnivore Detection Alert"
        if carnivore_count > 0
        else "Detection Summary"
    )

    try:
        from tkinter import messagebox

        if carnivore_count > 0:
            messagebox.showwarning(title, message, parent=parent)
        else:
            messagebox.showinfo(title, message, parent=parent)
        return True
    except Exception:
        # Headless fallback when no display server or Tk root is available
        print(f"[{title}] {message}")
        return False
