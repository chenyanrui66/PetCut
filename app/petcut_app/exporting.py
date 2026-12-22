"""Export paths: current-pet save dialog, batch export, drag-out staging.

All disk writes happen here. RGBA crops keep semi-transparent edges; empty
masks are skipped and reported. Drag-out files live in one staging dir that
survives until the drag receiver confirms (handoff §2.5-2.7).
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .imaging import alpha_bbox, load_rgba

log = logging.getLogger(__name__)

PET_NAMES = {"cat": "猫", "dog": "狗", "mock": "对象", "unknown": "宠物"}


def default_name(pet: "Pet", original_stem: str, index: int) -> str:
    species = PET_NAMES.get(pet.species, PET_NAMES["unknown"])
    return f"{original_stem}_{species}_{index:02d}.png"


def unique_path(directory: Path, stem: str) -> Path:
    """First free `stem.png`, then `stem-2.png`, ... (handoff §2.7)."""
    candidate = directory / f"{stem}.png"
    n = 2
    while candidate.exists():
        candidate = directory / f"{stem}-{n}.png"
        n += 1
    return candidate


def crop_rgba(rgba_path: str, crop: bool) -> tuple[Image.Image, tuple[int, int]]:
    """Loaded RGBA, optionally cropped to alpha bbox. Returns (img, (w, h))."""
    rgba = load_rgba(rgba_path)
    if crop:
        with Image.open(rgba_path) as im:
            alpha = np.asarray(im.convert("RGBA").getchannel("A"))
        rgba = _crop_img(rgba, alpha)
    return rgba, rgba.size


def _crop_img(rgba: Image.Image, alpha: np.ndarray) -> Image.Image:
    box = alpha_bbox(alpha)
    if box is None:
        return rgba
    l, t, r, b = box
    return rgba.crop((l, t, r + 1, b + 1))


def save_current(rgba_path: str, dest: Path, crop: bool, *, overwrite=False) -> tuple[bool, str]:
    """Write one PNG. Returns (ok, message). Never overwrites silently."""
    try:
        rgba, _ = crop_rgba(rgba_path, crop)
    except (OSError, ValueError) as exc:
        return False, f"保存失败：{exc}"
    return save_png(rgba, dest, overwrite=overwrite)


def save_png(rgba: Image.Image, dest: Path, *, overwrite=False) -> tuple[bool, str]:
    """Save a prepared bitmap with the same collision policy for every export."""
    try:
        if overwrite:
            # Finish encoding before replacing the existing PNG.
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                staging = Path(tmp.name)
            try:
                rgba.save(staging, format="PNG")
                staging.replace(dest)
            finally:
                staging.unlink(missing_ok=True)
        else:
            dest = unique_path(dest.parent, dest.stem)
            with dest.open("xb") as stream:
                rgba.save(stream, format="PNG")
        return True, str(dest)
    except (OSError, ValueError) as exc:
        return False, f"保存失败：{exc}"


class DragStager:
    """Prepares drag-out PNG files in a per-drag temp subdirectory."""

    def __init__(self):
        self._dir: Path | None = None

    def stage(self, rgba_path: str, stem: str, crop: bool = True) -> Path | None:
        """Stage a cropped PNG for drag-out. Returns temp file path."""
        try:
            if self._dir is None:
                self._dir = Path(tempfile.mkdtemp(prefix="petcut_drag_"))
            rgba, _ = crop_rgba(rgba_path, crop)
            dest = unique_path(self._dir, stem)
            rgba.save(dest, "PNG")
            return dest
        except Exception as exc:
            log.error("drag staging failed: %s", exc)
            return None

    def cleanup(self):
        """Remove temp directory after drag completes."""
        if self._dir and self._dir.exists():
            try:
                shutil.rmtree(self._dir)
            except OSError:
                pass
        self._dir = None


def export_all(rgba_for, pets, directory: Path, crop: bool,
               original_stem: str, names=None, confirm=None):
    """Plan the whole batch before writing. None means cancelled."""
    written, empty, errors = 0, 0, []
    planned = {}
    for i, pet in enumerate(sorted(pets, key=lambda p: p.pet_id), start=1):
        if pet.empty:
            empty += 1
            continue
        rgba_path = rgba_for(pet)
        if not rgba_path:
            errors.append(f"对象 {i} 未就绪")
            continue
        stem = (names or {}).get(pet.pet_id, default_name(pet, original_stem, i)[:-4])
        dest = directory / f"{stem}.png"
        n = 2
        while dest in planned:
            dest = directory / f"{stem}-{n}.png"
            n += 1
        planned[dest] = rgba_path

    approved = confirm(planned) if confirm else set()
    if approved is None:
        return None
    for dest, rgba_path in planned.items():
        ok, msg = save_current(rgba_path, dest, crop, overwrite=dest in approved)
        if ok:
            written += 1
        else:
            errors.append(f"{dest.name}: {msg}")
    return written, empty, errors
