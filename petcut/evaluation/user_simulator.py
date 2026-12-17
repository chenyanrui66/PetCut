"""Validation-only click policy. This module never calls the model."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

# Fixed before inference. No tuning against post-click scores.
POLICY = dict(min_pixels=9, min_area_fraction=0.005, merge_fraction=0.75,
              fallback_iou=0.10)


def deepest(region):
    """Euclidean distance to background, treating the image exterior as background."""
    ys, xs = np.nonzero(region)
    if not len(xs):
        return None
    x, y = int(xs.min()), int(ys.min())
    crop = region[y:ys.max()+1, x:xs.max()+1]
    distances = ndi.distance_transform_edt(np.pad(crop, 1))[1:-1, 1:-1]
    v, u = np.unravel_index(distances.argmax(), distances.shape)
    return x + int(u), y + int(v)


def largest(region):
    if not region.any():
        return 0, None
    groups, _ = ndi.label(region, np.ones((3, 3), bool))
    counts = np.bincount(groups.ravel())[1:]
    k = int(counts.argmax())
    return int(counts[k]), deepest(groups == k + 1)


def pair_instances(labels, pets, scores):
    """Fix a one-to-one assignment before editing. Never reassign after seeing edits."""
    n, m = len(labels), len(pets)
    assignment = [None] * n
    if not m:
        return assignment
    hits = np.array([labels[:, p["point"][1], p["point"][0]] == 1 for p in pets])
    allowed = hits | (~hits.any(axis=1, keepdims=True) &
                      (scores >= POLICY["fallback_iou"]))
    # Prioritize foreground hits over all possible IoU tie-breakers combined.
    weights = np.where(allowed, (n+1)*hits + scores, 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    for i, j in zip(rows, cols):
        if allowed[i, j]:
            assignment[j] = int(i)
    return assignment


def plan(labels, target, mask, pet):
    """Return error class, single precommitted action, and independent trial requests."""
    label = labels[target]
    gt = label == 1
    others = [a == 1 for i, a in enumerate(labels) if i != target]
    exclusive = gt & ~np.logical_or.reduce(others, axis=0) if others else gt
    center = deepest(exclusive) or deepest(gt)
    if center is None:
        raise ValueError("Target has no foreground")
    x, y = center
    if pet is None:
        return "miss", "new", {"new": dict(op="add_pet", x=x, y=y)}

    pid = pet["pet_id"]
    px, py = pet["point"]
    actions = {}
    if (x, y) != (px, py):
        actions["move"] = dict(op="move_point", pet_id=pid,
                               point_id=pet["points"][0]["point_id"], x=x, y=y)
    fn = gt & ~mask
    fp = (label == 0) & mask
    fp[py, px] = False  # do not request two contradictory labels on the same pixel
    positive, p = largest(fn)
    negative, q = largest(fp)
    merged = None
    for other in others:
        overlap = other & fp
        size = int(overlap.sum())
        if size and size >= POLICY["merge_fraction"] * other.sum():
            if merged is None or size > merged[0]:
                merged = size, overlap
    if merged is not None:
        q = largest(merged[1])[1]
    for name, pos, tag in (("positive", p, 1), ("negative", q, 0)):
        if pos is not None:
            actions[name] = dict(op="add_point", pet_id=pid, x=pos[0], y=pos[1], label=tag)

    # Boundary pixels labeled 255 are unknown, not evidence of a misplaced anchor.
    if label[py, px] == 0:
        return "misplaced", "move", actions
    if merged is not None:
        return "merge", "negative", actions
    if max(positive, negative) < max(POLICY["min_pixels"], POLICY["min_area_fraction"]*gt.sum()):
        return "small", "keep", actions
    if positive >= negative:
        return "under", "positive", actions
    return "over", "negative", actions
