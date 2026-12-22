"""Image-derived bitmaps: mask → RGBA preview, checkerboard, alpha bbox crop."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CHECKER = 8  # preview checkerboard cell size in display px


def load_gray(path: str | Path) -> np.ndarray:
    """Read a worker mask/alpha PNG as a 2-D uint8 array (any gray mode)."""
    with Image.open(path) as im:
        return np.array(im.convert("L"))


def load_rgba(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGBA")


def alpha_bbox(alpha: np.ndarray) -> tuple[int, int, int, int] | None:
    """(l, t, r, b) inclusive of pixels with alpha > 0; None when fully empty."""
    rows = np.flatnonzero((alpha > 0).any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero((alpha > 0).any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def crop_to_alpha(rgba: Image.Image, alpha: np.ndarray | None = None) -> Image.Image:
    """Tight crop on alpha > 0. Keeps semi-transparent edges; skips when empty."""
    if alpha is None:
        alpha = np.asarray(rgba.getchannel("A"))
    box = alpha_bbox(alpha)
    if box is None:
        return rgba
    l, t, r, b = box
    return rgba.crop((l, t, r + 1, b + 1))


def checkerboard(width: int, height: int, cell: int = CHECKER) -> Image.Image:
    ys, xs = np.mgrid[0:height, 0:width]
    parity = ((xs // cell + ys // cell) % 2).astype(np.uint8) * 51
    arr = np.dstack([255 - parity] * 3)  # 255 / 204 gray cells
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def composite(base: Image.Image, overlay: Image.Image) -> Image.Image:
    out = base.copy()
    out.alpha_composite(overlay)
    return out


def rgba_preview(rgba: Image.Image, alpha: np.ndarray | None = None) -> Image.Image:
    """Checkerboard + cutout, ready to hand to Qt as a display image."""
    board = checkerboard(rgba.width, rgba.height)
    return composite(board.convert("RGBA"), rgba)
