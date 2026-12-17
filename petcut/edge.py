"""Guided alpha refinement. Inputs are read-only. No model dependencies."""

import numpy as np


def _box(a, r):
    """Box mean with replicated borders; accumulate in double precision."""
    if not r:
        return a
    for axis in (1, 0):
        b = np.swapaxes(a, axis, 1)
        sums = np.pad(b, ((0, 0), (r + 1, r)), mode="edge").astype(np.float64)
        sums[:, 0] = 0
        np.cumsum(sums, axis=1, out=sums)
        k = 2 * r + 1
        a = np.swapaxes(((sums[:, k:] - sums[:, :-k]) / k).astype(np.float32), axis, 1)
    return a


def _guided(rgb, mask, r):
    guide = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255
    p = mask.astype(np.float32) / 255
    mean = _box(guide, r)
    local = _box(p, r)
    var = np.maximum(_box(guide * guide, r) - mean * mean, 0)
    cov = _box(guide * p, r) - mean * local
    a = cov / (var + 0.01**2)
    b = local - a * mean
    q = _box(a, r) * guide + _box(b, r)
    # Reject weak trails on flat backgrounds. Keep the original outside the band.
    q = np.clip((q - 0.12) / 0.76, 0, 1)
    q = q * q * (3 - 2 * q)
    q = np.where((local > 0) & (local < 1), q, p)
    # Limit over-erosion of thin foreground structures.
    q = np.where(p > 0, np.maximum(q, 0.28), q)
    return np.rint(q * 255).astype(np.uint8)


def refine(rgb, alpha):
    """RGB HxWx3, binary alpha HxW, both uint8. Returns a separate soft alpha."""
    h, w = alpha.shape
    if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8 or alpha.dtype != np.uint8:
        raise ValueError("Expected matching RGB and alpha uint8 arrays")
    r = int(np.clip(round(min(h, w) / 240), 2, 12))
    result = alpha.copy()
    for top in range(0, h, 512):
        for left in range(0, w, 512):
            start = max(0, top - 2 * r)
            x = max(0, left - 2 * r)
            bottom = min(h, top + 512)
            right = min(w, left + 512)
            tile = np.s_[start : bottom + 2 * r, x : right + 2 * r]
            m = alpha[tile]
            if m.min() == m.max():
                continue
            q = _guided(rgb[tile], m, r)
            result[top:bottom, left:right] = q[
                top - start : bottom - start, left - x : right - x
            ]
    return result
