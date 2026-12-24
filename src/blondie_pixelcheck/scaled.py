"""Was art drawn small and then enlarged, or drawn chunky on purpose?

Chunky layouts (panels, bricks, floors, block letters) are straight blocks. A drawing enlarged
k times has curves and slopes, which show as stair steps made of whole k x k blocks:

    A A
    B A
    B B

Art drawn at true size hardly ever makes that shape out of 2x2 or larger blocks.
"""

from __future__ import annotations

import numpy as np

from .label import label

STAIRS = 4  # fewer than this is a jog in a layout
STAIR_SHARE = 0.045  # of the block edges: random blocks jog now and then by chance
PART_STAIRS = 6  # in one patch, for part of a sprite to be called enlarged
PART_ON_GRID = 0.9  # of the colour changes within the patch: true-size detail breaks the grid
PART_SIDE = 8  # blocks: a smaller patch is a detail
CELL = 8  # blocks: stairs this close belong to one patch


def _keys(rgba: np.ndarray) -> np.ndarray:
    p = np.where(rgba[..., 3:] == 0, 0, rgba).astype(np.uint8)
    return p.view(np.uint32)[..., 0]


def _uniform(keys: np.ndarray, k: int) -> np.ndarray:
    """True where the k x k square starting at a pixel is one colour."""
    across, down = keys[:, 1:] == keys[:, :-1], keys[1:] == keys[:-1]
    square = across[1:] & across[:-1] & down[:, :-1]  # 2 x 2
    for _ in range(k - 2):
        square = square[1:, 1:] & square[1:, :-1] & square[:-1, 1:] & square[:-1, :-1]
    return square


def _stairs(value: np.ndarray, flat: np.ndarray, k: int) -> np.ndarray:
    """Top-left corners of 3 x 2 block windows that are a stair step, either way round."""
    h, w = value.shape[0] - 2 * k, value.shape[1] - k
    if h <= 0 or w <= 0:
        return np.zeros((0, 2), int)

    def block(array, row, column):
        return array[row * k : row * k + h, column * k : column * k + w]

    # Narrow down by the step's upright edge and by flatness, then compare what is left.
    hit = block(value, 1, 0) != block(value, 1, 1)
    for row in range(3):
        for column in range(2):
            hit &= block(flat, row, column)
    at = np.nonzero(hit)
    a, b, c, d, e, f = (block(value, row, column)[at] for row in range(3) for column in range(2))
    step = (a == b) & (e == f) & (((c == e) & (d == a)) | ((d == f) & (c == a)))
    return np.stack(at, axis=1)[step]


def stair_steps(rgba: np.ndarray, k: int) -> np.ndarray:
    """(n, 2) rows and columns where a k x k block stair step starts."""
    keys = _keys(rgba)
    if min(keys.shape) < 2 * k:
        return np.zeros((0, 2), int)
    flat = _uniform(keys, k)
    value = keys[: flat.shape[0], : flat.shape[1]]
    upright = _stairs(value, flat, k)
    sideways = _stairs(value.T, flat.T, k)[:, ::-1]
    return np.concatenate([upright, sideways])


def is_drawn_small(rgba: np.ndarray, k: int, changes: int) -> bool:
    """Whether a sprite on a k grid has the curves of a drawing that was enlarged."""
    found = len(stair_steps(rgba, k))
    return found >= STAIRS and found >= STAIR_SHARE * changes / k


def _on_one_grid(rgba: np.ndarray, box: tuple[int, int, int, int], k: int) -> float:
    """Share of the colour changes inside a box that lie on its busiest k grid."""
    x, y, w, h = box
    keys = _keys(rgba[y : y + h, x : x + w])
    on, total = 0, 0
    for changed in (keys[:, 1:] != keys[:, :-1], (keys[1:] != keys[:-1]).T):
        lines = np.bincount(np.arange(1, changed.shape[1] + 1) % k, changed.sum(axis=0), k)
        on, total = on + lines.max(), total + lines.sum()
    return on / max(total, 1)


def enlarged_parts(rgba: np.ndarray, k: int) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of every patch holding enough k x k stair steps to be enlarged art."""
    steps = stair_steps(rgba, k)
    if len(steps) < PART_STAIRS:
        return []
    # An enlarged drawing keeps one grid; chance steps in true-size art start anywhere.
    phase = steps[:, 0] % k * k + steps[:, 1] % k
    steps = steps[phase == np.bincount(phase).argmax()]
    cells = steps // (CELL * k)
    occupied = np.full(cells.max(axis=0) + 1, -1, np.int8)
    occupied[cells[:, 0], cells[:, 1]] = 0
    labels, count = label(occupied)
    patch = labels[cells[:, 0], cells[:, 1]]
    found = []
    for number in range(count):
        mine = steps[patch == number]
        if len(mine) >= PART_STAIRS:
            (top, left), (bottom, right) = mine.min(axis=0), mine.max(axis=0) + 3 * k
            h, w = rgba.shape[:2]
            box = (int(left), int(top), int(min(right, w) - left), int(min(bottom, h) - top))
            if min(box[2:]) >= PART_SIDE * k and _on_one_grid(rgba, box, k) >= PART_ON_GRID:
                found.append(box)
    return found
