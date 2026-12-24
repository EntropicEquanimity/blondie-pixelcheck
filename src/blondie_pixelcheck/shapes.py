"""Loose pixels, and parts floating off the body."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .color import color_keys
from .finding import OK, SKIP, WARN, Finding
from .label import boxes, label
from .load import Art, Sprite
from .stack import stacks

LOOSE_SHARE = 0.02  # single pixels of their own colour, as a share of the sprite
LIST_EACH = 3
BODY_SHARE = 0.25  # of the typical area: that large is a body, not a part
MAX_PIECES = 5000  # bodies, and parts, compared per sprite: the biggest ones
PAIRS = 1_000_000  # distances held in memory at once


def neighbours(mask: np.ndarray) -> np.ndarray:
    """How many of the 8 pixels around each one are set."""
    p = np.pad(mask, 1).astype(np.int8)
    total = np.zeros(mask.shape, np.int8)
    h, w = mask.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                total += p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    return total


def check_loose_pixels(art: Art) -> Finding:
    if not art.has_solid:
        return Finding(SKIP, "loose-pixels", "no fully solid pixels to measure")
    lone, crowded, worst, total = 0, 0, 0.0, 0
    marked: list[list] = [[] for _ in art.sprites]  # by sprite, so stacking order does not show
    keys = [color_keys(s.rgba) for s in art.sprites]
    shapes = [s.solid for s in art.sprites]
    for (members, stacked, rows), (_, solid, _) in zip(stacks(keys, -1), stacks(shapes, False)):
        labels, count = label(stacked)
        size = np.bincount(labels[labels >= 0], minlength=count)
        single = np.zeros(solid.shape, bool)
        single[labels >= 0] = size[labels[labels >= 0]] == 1
        alone = single & (neighbours(solid) == 0)
        inside = single & ~alone
        for index, place in zip(members, rows):
            sprite = art.sprites[index]
            ys, xs = np.nonzero(alone[place])
            lone += len(xs)
            marked[index] += [sprite.spot(x, y) for x, y in zip(xs[:8], ys[:8])]
            iy, ix = np.nonzero(inside[place])
            total += len(ix)
            share = len(ix) / max(int(solid[place].sum()), 1)
            worst = max(worst, share)
            if share > LOOSE_SHARE:
                crowded += 1
                step = max(1, len(ix) // 8)
                marked[index] += [sprite.spot(x, y) for x, y in zip(ix[::step][:8], iy[::step][:8])]
    spots = [spot for mine in marked for spot in mine]
    if not lone and not crowded:
        return Finding(
            OK, "loose-pixels",
            f"{total} single pixel(s) match no neighbour (worst sprite {worst:.1%}, limit "
            f"{LOOSE_SHARE:.0%}); none alone in empty space{art.semi_note()}",
        )
    parts = []
    if lone:
        parts.append(f"{lone} single pixel(s) alone in empty space")
    if crowded:
        parts.append(
            f"{crowded} sprite(s) where over {LOOSE_SHARE:.0%} of pixels match no neighbour "
            f"(worst {worst:.1%})"
        )
    return Finding(WARN, "loose-pixels", "; ".join(parts) + art.semi_note(), spots[:24])


def _edge(mask: np.ndarray) -> np.ndarray:
    """(n, 2) coordinates of the pixels on a shape's outline."""
    return np.argwhere(mask & (neighbours(mask) < 8))


def _gap(a: np.ndarray, b: np.ndarray) -> int:
    """Empty pixels between two outlines (king moves)."""
    low, high = a.min(axis=0), a.max(axis=0)
    reach = 8
    while True:
        # Only points this close to the part can beat `reach`; a noisy body has millions.
        near = b[((b >= low - reach) & (b <= high + reach)).all(axis=1)]
        best = 1 << 30
        step = max(1, min(64, PAIRS // max(len(near), 1)))
        for start in range(0, len(a), step):
            if not len(near):
                break
            diff = np.abs(a[start : start + step, None] - near[None]).max(axis=2)
            best = min(best, int(diff.min()))
        if best <= reach or len(near) == len(b):
            return best - 1
        reach *= 4


def _box_gaps(found: np.ndarray, a: list[int], b: list[int]) -> np.ndarray:
    """Empty pixels between the bounding boxes of every area in a and every area in b."""
    x, y, w, h = found[:, 0], found[:, 1], found[:, 2], found[:, 3]
    across = np.maximum(x[b][None] - (x + w)[a][:, None], x[a][:, None] - (x + w)[b][None])
    down = np.maximum(y[b][None] - (y + h)[a][:, None], y[a][:, None] - (y + h)[b][None])
    return np.maximum(np.maximum(across, down), 0)


def _nearest(found: np.ndarray, a: list[int], b: list[int]) -> np.ndarray:
    """For every area in a, the gap to the nearest box in b, a slice of a at a time."""
    step = max(1, PAIRS // len(b))
    return np.concatenate(
        [_box_gaps(found, a[i : i + step], b).min(axis=1) for i in range(0, len(a), step)]
    )


def labelled(art: Art) -> Iterator[tuple[Sprite, np.ndarray, int]]:
    """(sprite, its solid areas numbered from 0, how many) for every sprite."""
    shapes = [np.where(s.solid, 0, -1).astype(np.int8) for s in art.sprites]
    found: dict[int, tuple] = {}
    for members, stacked, rows in stacks(shapes, -1):
        labels, _ = label(stacked)
        for index, place in zip(members, rows):
            own = labels[place]
            used = own[own >= 0]
            first = int(used.min()) if used.size else 0
            count = int(used.max()) - first + 1 if used.size else 0
            found[index] = art.sprites[index], np.where(own >= 0, own - first, -1), count
    yield from (found[index] for index in sorted(found))


def _parts(sprite: Sprite, labels: np.ndarray, count: int) -> tuple[list[tuple], int]:
    """(pixels, gap, spot) for solid areas apart from the sprite's bodies, and how many areas
    were too many to compare."""
    if count < 2:
        return [], 0
    found = boxes(labels, count)
    # A sheet with no clear gutters holds many bodies: anything near the biggest in size is one.
    # Frames that touch merge into one huge area, so measure against the typical area: the one
    # holding the median solid pixel.
    ordered = np.sort(found[:, 4])[::-1]
    typical = ordered[np.searchsorted(np.cumsum(ordered), ordered.sum() / 2)]
    big = typical * BODY_SHARE
    bodies = [i for i in range(count) if found[i][4] >= big]
    others = [i for i in range(count) if found[i][4] < big and found[i][4] > 1]
    left_out = max(len(bodies) - MAX_PIECES, 0) + max(len(others) - MAX_PIECES, 0)
    bodies, others = (
        sorted(group, key=lambda i: -found[i][4])[:MAX_PIECES] for group in (bodies, others)
    )
    if not others:
        return [], left_out

    chosen = set(others[:6])
    nearest = _nearest(found, others, bodies)
    chosen |= {others[i] for i in np.argsort(nearest, kind="stable")[:6]}
    outlines: dict[int, np.ndarray] = {}

    def outline(i: int) -> np.ndarray:
        if i not in outlines:
            x, y, w, h, _ = found[i]
            outlines[i] = _edge(np.pad(labels[y : y + h, x : x + w] == i, 1)) + (y - 1, x - 1)
        return outlines[i]

    out = []
    for i in sorted(chosen):
        x, y, w, h, size = found[i]
        mine = outline(i)
        mine = mine[:: max(1, len(mine) // 200)]
        best = 1 << 30
        apart = _box_gaps(found, [i], bodies)[0]
        for at in np.argsort(apart, kind="stable"):
            body = bodies[at]
            if apart[at] >= best:
                break
            best = min(best, _gap(mine, outline(body)))
        out.append((int(size) * sprite.scale**2, best * sprite.scale, sprite.spot(x, y, w, h)))
    return out, left_out


def check_floating_parts(art: Art) -> Finding:
    if art.opaque:
        return Finding(SKIP, "floating-parts", "no transparency or clear background colour")
    split = ""
    if not art.grid and len(art.pages) == 1 and len(art.sprites) > 1:
        split = (
            f" Split into {len(art.sprites)} sprites by clear gutters: a detached part big enough "
            "to pass for a sprite counts as one. Give --frame to check within each frame."
        )
    parts, left_out = [], 0
    for found in labelled(art):
        mine, dropped = _parts(*found)
        parts += mine
        left_out += dropped
    if left_out:
        split += (
            f" Too many pieces: only the {MAX_PIECES:,} biggest pieces were compared in a sprite, "
            f"{left_out:,} smaller ones were left out."
        )
    if not parts:
        return Finding(
            OK, "floating-parts",
            "no areas of 2 px or more apart from the bodies (an area a quarter the size of the "
            "typical body or more counts as a body)." + split,
        )
    biggest = sorted(parts, key=lambda p: -p[0])[:LIST_EACH]
    nearest = [p for p in sorted(parts, key=lambda p: (p[1], -p[0])) if p not in biggest]
    listed = biggest + nearest[:LIST_EACH]
    text = ", ".join(
        f"{size}px at ({spot[1]},{spot[2]}) gap {gap}px" for size, gap, spot in listed
    )
    return Finding(
        WARN,
        "floating-parts",
        f"separate solid areas; check whether these are effects or belong to the body. "
        f"Biggest and nearest: {text}.{split}",
        [p[2] for p in listed],
    )
