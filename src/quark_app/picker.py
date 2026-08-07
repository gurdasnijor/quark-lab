from __future__ import annotations

from pathlib import Path

IMAGE_PATTERNS = "*.png *.jpg *.jpeg *.webp *.bmp *.tiff"


def pick_image(initial_dir: Path | None = None) -> Path | None:
    """Open the native file dialog for a seed image.

    Returns None when the user cancels or when no dialog toolkit is available
    (headless hosts); callers fall back to drag-and-drop. Must be called from
    the main thread — macOS requires it for tkinter.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:  # noqa: BLE001 - any toolkit failure means "no dialog here"
        return None
    try:
        root = tk.Tk()
        root.withdraw()
        root.update()
        selected = filedialog.askopenfilename(
            title="Choose an image to become the world",
            initialdir=str(initial_dir or Path.home()),
            filetypes=[("Images", IMAGE_PATTERNS), ("All files", "*.*")],
        )
        root.destroy()
    except Exception:  # noqa: BLE001
        return None
    return Path(selected) if selected else None
