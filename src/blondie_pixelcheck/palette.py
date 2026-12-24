"""Read palette files and find colours outside them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .color import color_keys, hex_of, oklab, unpack
from .finding import FAIL, OK, SKIP, Finding
from .label import boxes, label
from .load import Art, Unreadable

MAX_COLOURS = 4096


def load_palette(path: Path) -> np.ndarray:
    """Palette colours as an (n, 3) array, from .hex, .gpl, JASC .pal or a small .png."""
    kind = path.suffix.lower()
    try:
        if kind == ".png":
            with Image.open(path) as image:
                if image.width * image.height > 1_000_000:
                    raise Unreadable(f"palette image {path.name} is too big to be a palette")
                pixels = np.array(image.convert("RGBA")).reshape(-1, 4)
            colours = [tuple(p[:3]) for p in pixels if p[3] > 0]
        else:
            lines = [ln.strip() for ln in path.read_text("utf-8-sig").splitlines() if ln.strip()]
            if kind == ".hex":
                colours = [tuple(bytes.fromhex(ln.lstrip("#")[:6])) for ln in lines]
            elif kind == ".gpl":
                if not lines or lines[0] != "GIMP Palette":
                    raise Unreadable(f"{path.name} is not a GIMP palette")
                colours = [
                    tuple(int(v) for v in ln.split()[:3]) for ln in lines if ln[0].isdigit()
                ]
            elif kind == ".pal":
                if not lines or lines[0] != "JASC-PAL":
                    raise Unreadable(f"{path.name} is not a JASC palette")
                colours = [tuple(int(v) for v in ln.split()[:3]) for ln in lines[3:]]
            else:
                raise Unreadable(f"unknown palette type {kind!r} (use .hex, .gpl, .pal or .png)")
        found = np.unique(np.array(colours, np.int64).reshape(-1, 3), axis=0)
        if any(len(c) != 3 for c in colours) or not 0 < len(found) <= MAX_COLOURS:
            raise ValueError
        if found.min() < 0 or found.max() > 255:
            raise ValueError
    except Unreadable:
        raise
    except Exception as exc:
        raise Unreadable(f"cannot read the palette {path.name}") from exc
    return found


def check_palette(art: Art, palette: np.ndarray) -> Finding:
    allowed = (palette[:, 0] << 16) | (palette[:, 1] << 8) | palette[:, 2]
    outside: dict[int, int] = {}
    spots = []
    seen = False
    for sprite in art.sprites:
        # Half-transparent pixels have colours too: hold them to the palette.
        visible = sprite.rgba.copy()
        visible[..., 3] = np.where(visible[..., 3] > 0, 255, 0)
        keys = color_keys(visible)
        seen = seen or bool((keys >= 0).any())
        bad = (keys >= 0) & ~np.isin(keys, allowed)
        if not bad.any():
            continue
        for key, n in zip(*np.unique(keys[bad], return_counts=True)):
            outside[int(key)] = outside.get(int(key), 0) + int(n) * sprite.scale**2
        labels, count = label(np.where(bad, 0, -1))
        found = sorted(boxes(labels, count).tolist(), key=lambda b: -b[4])
        spots += [sprite.spot(*b[:4]) for b in found[:6]]
    if not seen:
        return Finding(SKIP, "palette", "no visible pixels to compare")
    if not outside:
        return Finding(OK, "palette", f"every colour is in the palette ({len(palette)} colours)")
    lab = oklab(palette)
    worst = sorted(outside, key=lambda k: -outside[k])
    shown = []
    for key in worst[:8]:
        rgb = unpack(np.int64(key))
        nearest = palette[np.linalg.norm(lab - oklab(rgb), axis=1).argmin()]
        shown.append(f"{hex_of(rgb)} x{outside[key]} (nearest {hex_of(nearest)})")
    return Finding(
        FAIL,
        "palette",
        f"{len(worst)} colour(s) outside the palette: " + ", ".join(shown),
        spots[:12],
    )
