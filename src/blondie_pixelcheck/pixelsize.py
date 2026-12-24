"""Do all parts of an image use the same pixel size?

Never a FAIL: chunky drawing on purpose cannot be ruled out, so every doubt is a question.
Layouts of straight blocks are left alone; see scaled.py for what counts as enlarged art.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import color_keys
from .finding import OK, SKIP, WARN, Finding
from .label import label
from .load import Art, Sprite
from .scaled import enlarged_parts, is_drawn_small

MAX_SCALE = 16
MOSTLY = 0.75  # share of colour changes on a grid that marks a sprite as mostly enlarged
ENOUGH = 16  # colour changes needed in each direction before judging
PART_SCALES = (2, 3, 4)  # looked for inside true-size art
MAX_MARKS = 12
FEW_SHAPES = 2  # an "enlargement" made of this few distinct shapes may just be a block pattern


@dataclass
class Measure:
    scale: int  # 1 for true size
    share: float  # of colour changes on that grid; 1.0 is an even enlargement
    ox: int
    oy: int
    changes: int
    judged: bool

    @property
    def even(self) -> bool:
        return self.scale > 1 and self.share == 1.0

    @property
    def mixed(self) -> bool:
        return self.scale > 1 and self.share < 1.0


def _changes(sprite: Sprite) -> tuple[np.ndarray, np.ndarray]:
    """Boolean maps of where a pixel differs from the one to its left, and above."""
    p = np.where(sprite.rgba[..., 3:] == 0, 0, sprite.rgba).astype(np.uint8)
    keys = p.view(np.uint32)[..., 0]
    return keys[:, 1:] != keys[:, :-1], keys[1:] != keys[:-1]


def _best_offset(per_line: np.ndarray, k: int) -> tuple[int, int]:
    """Most colour changes on any grid of pitch k; per_line[i] is the boundary before pixel i+1."""
    sums = np.bincount((np.arange(per_line.size) + 1) % k, weights=per_line, minlength=k)
    best = int(sums.argmax())
    return best, int(sums[best])


def measure(sprite: Sprite) -> Measure:
    left, up = _changes(sprite)
    cols, rows = left.sum(axis=0), up.sum(axis=1)
    nx, ny = int(cols.sum()), int(rows.sum())
    if nx < ENOUGH or ny < ENOUGH:
        return Measure(1, 0.0, 0, 0, nx + ny, False)
    mostly = Measure(1, 0.0, 0, 0, nx + ny, True)
    for k in range(MAX_SCALE, 1, -1):
        ox, on_x = _best_offset(cols, k)
        oy, on_y = _best_offset(rows, k)
        share = (on_x + on_y) / (nx + ny)
        if on_x == nx and on_y == ny:
            return Measure(k, 1.0, ox, oy, nx + ny, True)
        if share >= MOSTLY and mostly.scale == 1:
            mostly = Measure(k, share, ox, oy, nx + ny, True)
    return mostly


def _whole(sprite: Sprite) -> tuple:
    return sprite.spot(0, 0, sprite.rgba.shape[1], sprite.rgba.shape[0])


def _parts(sprite: Sprite, m: Measure) -> tuple[int, list] | None:
    """(k, spots) for the enlarged patches inside a sprite that is not enlarged as a whole."""
    if m.changes < 2 * ENOUGH:
        return None
    scales = sorted(set(PART_SCALES) | ({m.scale} if m.mixed else set()), reverse=True)
    for k in scales:
        found = enlarged_parts(sprite.rgba, k)
        if found:
            return k, [sprite.spot(*box) for box in found[:6]]
    return None


def _suspects(parts: list[tuple[int, list]]) -> Finding:
    """One question for every sprite holding something that looks enlarged."""
    scales = sorted({k for k, _ in parts})
    looks = ", ".join(f"{k}x" for k in scales)
    where = f" in {len(parts)} sprite(s)" if len(parts) > 1 else ""
    how = f"{scales[0]}x" if len(scales) == 1 else "up"
    # One mark from each sprite before a second from any.
    spots = [
        spots[n] for n in range(max(len(s) for _, s in parts)) for _, spots in parts
        if n < len(spots)
    ]
    return Finding(
        WARN, "pixel-size",
        f"the marked part looks enlarged {looks}{where}, unlike the art around it: was it "
        f"scaled {how} and pasted in, or drawn chunky on purpose?",
        spots[:MAX_MARKS],
    )


def _few_shapes(sprite: Sprite, m: Measure) -> bool:
    """At its supposed true size, is the sprite one or two shapes over and over?"""
    small = sprite.rgba[m.oy % m.scale :: m.scale, m.ox % m.scale :: m.scale]
    labels, count = label(color_keys(small))
    ys, xs = np.nonzero(labels >= 0)
    ids = labels[ys, xs]
    low, high = np.full((2, count), small.shape[0] + small.shape[1]), np.zeros((2, count), int)
    for axis, values in enumerate((ys, xs)):
        np.minimum.at(low[axis], ids, values)
        np.maximum.at(high[axis], ids, values)
    size = np.bincount(ids, minlength=count)
    shapes = np.stack([*(high - low), size], axis=1)
    return len(np.unique(shapes, axis=0)) <= FEW_SHAPES


def _judge(art: Art, results: list[tuple[Sprite, Measure]]) -> tuple[Finding, list]:
    """The finding, and the (sprite, measure) pairs to bring down to true size."""
    judged = [(s, m) for s, m in results if m.judged]
    even = [(s, m) for s, m in results if m.judged and m.even]
    curved = [(s, m) for s, m in even if is_drawn_small(s.rgba, m.scale, m.changes)]
    others = [(s, m) for s, m in results if not m.even]
    parts = [found for found in (_parts(s, m) for s, m in others) if found]
    fine = [(s, m) for s, m in others if m.judged and not m.mixed]
    sizes = {m.scale for _, m in curved} | ({1} if fine else set())
    whole = curved if curved and len(sizes) > 1 else []
    if parts:
        return _suspects(parts + [(m.scale, [_whole(s)]) for s, m in whole]), curved
    if whole:
        text = ", ".join(f"{k}x" for k in sorted(sizes))
        looks = ", ".join(f"{k}x" for k in sorted({m.scale for _, m in whole}))
        return Finding(
            WARN, "pixel-size",
            f"sprites in one image use different pixel sizes ({text}); the marked part looks "
            f"enlarged {looks}. Is that chunky drawing, or a scaled sprite?",
            [_whole(s) for s, _ in whole[:MAX_MARKS]],
        ), curved
    if even and len(even) == len(judged) and len({m.scale for _, m in even}) == 1:
        k = even[0][1].scale
        w, h = art.size
        true = f"{w // k}x{h // k}"
        if not curved and all(_few_shapes(s, m) for s, m in even):
            return Finding(
                WARN, "pixel-size",
                f"every colour change sits on a {k}px grid: this may be an even {k}x enlargement "
                f"(true size about {true}) or a block pattern. The other checks ran on it as it is",
            ), []
        return Finding(
            WARN, "pixel-size",
            f"the whole image is an even {k}x enlargement: its true size is about {true}. "
            "The other checks ran at true size",
        ), even
    if not judged:
        return Finding(SKIP, "pixel-size", "too few colour changes to tell the pixel size"), []
    text = (
        f"one pixel size in the {len(judged)} of {len(results)} sprite(s) with enough detail "
        "to judge; a small scaled part would not be noticed"
    )
    blocks = sum(m.mixed for _, m in judged) + (len(even) - len(curved) if fine else 0)
    if blocks:
        text += (
            f"; {blocks} of them also use a coarser grid of straight blocks, read as layout (a "
            "scaled sprite with no curve or slope would pass)"
        )
    return Finding(OK, "pixel-size", text), curved


def check_pixel_size(art: Art) -> Finding:
    """The finding; also brings every enlarged sprite down to its own true size."""
    results = [(s, measure(s)) for s in art.sprites if s.solid.any()]
    finding, enlarged = _judge(art, results)
    for sprite, m in enlarged:
        reduce_to_true_size(sprite, m.scale, m.ox, m.oy)
    return finding


def reduce_to_true_size(sprite: Sprite, k: int, ox: int, oy: int) -> None:
    """Replace a sprite by its true-size pixels, remembering how to map spots back."""
    h, w = sprite.rgba.shape[:2]
    # Pixel blocks start at offset (ox, oy); a part block before it is sampled at 0.
    sx, sy = ox - k if ox else 0, oy - k if oy else 0
    xs = np.clip(np.arange(sx, w, k), 0, w - 1)
    ys = np.clip(np.arange(sy, h, k), 0, h - 1)
    sprite.rgba = sprite.rgba[np.ix_(ys, xs)]
    sprite.scale, sprite.dx, sprite.dy = k, sx, sy
