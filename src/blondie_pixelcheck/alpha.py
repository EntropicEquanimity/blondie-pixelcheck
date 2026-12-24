"""Pixels that are neither fully clear nor fully solid."""

from __future__ import annotations

from .finding import OK, WARN, Finding
from .label import boxes, label
from .load import Art

MAX_SPOTS = 12


def check_alpha(art: Art) -> Finding:
    total, spots = 0, []
    for sprite in art.sprites:
        semi = (sprite.rgba[..., 3] > 0) & (sprite.rgba[..., 3] < 255)
        if not semi.any():
            continue
        total += int(semi.sum()) * sprite.scale**2
        labels, count = label(semi.astype(int) - 1)
        found = sorted(boxes(labels, count).tolist(), key=lambda b: -b[4])
        spots += [sprite.spot(*b[:4]) for b in found[:MAX_SPOTS]]
    if not total:
        return Finding(OK, "alpha", "every pixel is fully clear or fully solid")
    return Finding(
        WARN,
        "alpha",
        f"{total} half-transparent pixels (soft edges, or glows and shadows meant that way)",
        spots[:MAX_SPOTS],
    )
