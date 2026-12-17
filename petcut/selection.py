"""Rerank SAM candidates using the matching YOLO instance mask."""
import numpy as np

SAM_WEIGHT = 0.3


def choose(masks, scores, coarse):
    inter = (masks & coarse).sum(axis=(1, 2))
    union = (masks | coarse).sum(axis=(1, 2))
    overlap = inter / np.maximum(union, 1)
    return int((SAM_WEIGHT * scores + (1 - SAM_WEIGHT) * overlap).argmax())


def choose_interactive(masks, scores, points):
    """Minimize missed user constraints, then missed auto points, then prefer quality."""
    missed = masks[:, [p.y for p in points], [p.x for p in points]] != [
        p.label for p in points
    ]
    auto = np.array([p.source == "auto" for p in points])
    return int(np.lexsort((-scores, missed[:, auto].sum(1), missed[:, ~auto].sum(1)))[0])
