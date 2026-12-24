"""Connected regions of equal keys, without SciPy."""

from __future__ import annotations

import numpy as np


def _join(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union-find over all pairs at once: returns the smallest member of each node's set."""
    parent = np.arange(count)
    while a.size:
        pa, pb = parent[a], parent[b]
        low = np.minimum(pa, pb)
        keep = pa != pb
        if not keep.any():
            break
        a, b, pa, pb, low = a[keep], b[keep], pa[keep], pb[keep], low[keep]
        np.minimum.at(parent, pa, low)
        np.minimum.at(parent, pb, low)
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
    return parent


def label(keys: np.ndarray, diagonal: bool = True) -> tuple[np.ndarray, int]:
    """Label regions of touching pixels with the same key; negative keys are background.

    Returns (labels, count): labels are 0..count-1, or -1 for background.
    """
    h, w = keys.shape
    if keys.size == 0:
        return np.full((h, w), -1), 0
    starts = np.ones((h, w), bool)
    starts[:, 1:] = keys[:, 1:] != keys[:, :-1]
    run = np.cumsum(starts.ravel()).reshape(h, w) - 1
    total = int(run[-1, -1]) + 1
    pairs_a, pairs_b = [], []
    for dx in (-1, 0, 1) if diagonal else (0,):
        upper = (slice(0, h - 1), slice(max(0, -dx), w - max(0, dx)))
        lower = (slice(1, h), slice(max(0, dx), w - max(0, -dx)))
        same = (keys[upper] == keys[lower]) & (keys[upper] >= 0)
        pairs_a.append(run[upper][same])
        pairs_b.append(run[lower][same])
    a, b = np.concatenate(pairs_a), np.concatenate(pairs_b)
    if a.size:
        # Long overlaps repeat one pair many times in a row.
        new = np.concatenate([[True], (a[1:] != a[:-1]) | (b[1:] != b[:-1])])
        a, b = a[new], b[new]
    root = _join(total, a, b)
    flat = root[run.ravel()]
    filled = keys.ravel() >= 0
    out = np.full(h * w, -1, np.int64)
    used = np.zeros(total, bool)
    used[flat[filled]] = True
    number = np.cumsum(used) - 1
    out[filled] = number[flat[filled]]
    return out.reshape(h, w), int(used.sum())


def boxes(labels: np.ndarray, count: int) -> np.ndarray:
    """(x, y, width, height, pixels) for every label."""
    ys, xs = np.nonzero(labels >= 0)
    ids = labels[ys, xs]
    lo_x = np.full(count, labels.shape[1])
    lo_y = np.full(count, labels.shape[0])
    hi_x, hi_y = np.zeros(count, int), np.zeros(count, int)
    np.minimum.at(lo_x, ids, xs)
    np.minimum.at(lo_y, ids, ys)
    np.maximum.at(hi_x, ids, xs)
    np.maximum.at(hi_y, ids, ys)
    size = np.bincount(ids, minlength=count)
    return np.stack([lo_x, lo_y, hi_x - lo_x + 1, hi_y - lo_y + 1, size], axis=1)
