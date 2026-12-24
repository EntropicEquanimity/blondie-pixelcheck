"""Opaque in-between colours that soften the edge between two materials."""

from __future__ import annotations

import numpy as np

from .label import label

APART = 0.2  # Oklab distance at which two colours make a real edge
OFF_LINE = 0.05  # how far from the straight blend of its neighbours a colour may be
BETWEEN = (0.2, 0.8)  # where on that blend it must lie
THIN = 0.3  # a tone with more of itself than this in 2x2 blocks is a real tone, not a blend
RUN = 3  # blend pixels near one another before they count: along an outline, not a stray
REACH = 3  # a gap of up to this many pixels still continues a run: stair steps are apart


def thin_tones(images: list[np.ndarray], tones: int) -> np.ndarray:
    """Which tone numbers hardly ever cover a 2x2 block."""
    pixels, thick = np.zeros(tones), np.zeros(tones)
    for image in images:
        first = image[:-1, :-1]
        block = (first >= 0) & (first == image[1:, :-1]) & (first == image[:-1, 1:])
        block &= first == image[1:, 1:]
        inside = np.zeros(image.shape, bool)
        for part in (inside[:-1, :-1], inside[:-1, 1:], inside[1:, :-1], inside[1:, 1:]):
            part |= block
        pixels += np.bincount(image[image >= 0], minlength=tones)
        thick += np.bincount(image[inside], minlength=tones)
    return thick < THIN * pixels


def blended(image: np.ndarray, lab: np.ndarray, thin: np.ndarray) -> tuple[np.ndarray, int]:
    """(pixels of blended runs, pixels on real edges) in an image of tone numbers."""
    mask = np.zeros(image.shape, bool)
    edge = np.zeros(image.shape, bool)
    whole, first, mid, last = slice(None), slice(None, -2), slice(1, -1), slice(2, None)
    for before, here, after in (
        ((whole, first), (whole, mid), (whole, last)),
        ((first, whole), (mid, whole), (last, whole)),
    ):
        a, p, b = image[before], image[here], image[after]
        solid = (a >= 0) & (b >= 0) & (p >= 0)
        far = np.zeros(a.shape, bool)
        far[solid] = np.linalg.norm(lab[a[solid]] - lab[b[solid]], axis=1) >= APART
        edge[here] |= far
        found = np.nonzero(far & (p != a) & (p != b))
        found = tuple(axis[thin[p[found]]] for axis in found)
        start, end, middle = lab[a[found]], lab[b[found]], lab[p[found]]
        line = end - start
        along = ((middle - start) * line).sum(axis=1) / (line**2).sum(axis=1)
        off = np.linalg.norm(middle - start - along[:, None] * line, axis=1)
        good = (along > BETWEEN[0]) & (along < BETWEEN[1]) & (off <= OFF_LINE)
        hits = np.zeros(a.shape, bool)
        hits[tuple(axis[good] for axis in found)] = True
        mask[here] |= hits
    near = np.pad(mask, REACH)
    spread = np.zeros(mask.shape, bool)
    for dy in range(REACH + 1):
        for dx in range(REACH + 1):
            spread |= near[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    labels, count = label(np.where(spread, 0, -1))
    size = np.bincount(labels[mask], minlength=count)
    runs = np.zeros(image.shape, bool)
    runs[mask] = size[labels[mask]] >= RUN
    return runs, int(edge.sum())
