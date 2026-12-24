"""Soft shading (noise, dither, gradients) and colour counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .antialias import blended, thin_tones
from .color import color_keys, hex_of, oklab, tally, unpack
from .finding import OK, SKIP, WARN, Finding
from .label import label
from .load import Art
from .stack import stacks

NEUTRAL_CHROMA = 0.035  # greys, whites and blacks form one material
HUE_SPAN = 30  # degrees of hue that count as one material
NEAR = 0.13  # Oklab distance: two tones of one material next to each other
GRADIENT_STEP = 0.05  # closer than this and touching: a rung of a gradient
SMALL_CLUSTER = 3  # pixels; a same-colour cluster this small is a speck
MIN_MATERIAL_SHARE = 0.10
MIN_MATERIAL_PIXELS = 64
SPECKLE_LIMIT = 0.085  # share of a material that is specks of a near tone
LADDER_LIMIT = 5  # touching near tones in one material; flat art uses up to 3
DITHER_LIMIT = 0.03  # share of pixels in a checker pattern
SPREAD_SHARE = 0.9  # of a material, tiny tones included
SPREAD_LIMIT = 13  # tones needed to cover that share: flat art measured up to 10, per sprite less
CLOSE_PAIR = 0.025
CLOSE_PAIR_SHARE = 0.005
WINDOW = 32
SMALL_SPRITE = 32  # px; below this, specks are often just detail


@dataclass
class Softness:
    speckle: float = 0.0  # worst material
    ladder: int = 0  # worst material
    dither: float = 0.0  # whole image
    materials: int = 0  # big enough to judge
    covered: float = 0.0  # share of solid pixels in them
    ladder_measured: bool = True
    smoothed: float = 0.0  # in-between pixels as a share of edge pixels
    spread: int = 0  # worst material of the worst sprite
    spread_spot: tuple = ()  # that sprite

    @property
    def score(self) -> float:
        """1.0 or more is soft."""
        return max(
            self.speckle / SPECKLE_LIMIT,
            self.ladder / LADDER_LIMIT,
            self.dither / DITHER_LIMIT,
            self.spread / SPREAD_LIMIT,
        )


def _materials(lab: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Group tones into hue families: the biggest tone not yet placed leads the next one."""
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    neutral = chroma < NEUTRAL_CHROMA
    out = np.full(len(lab), -1)
    waiting = np.argsort(-count)
    number = 0
    while waiting.size:
        lead = waiting[0]
        if neutral[lead]:
            joins = neutral[waiting]
        else:
            joins = ~neutral[waiting] & (
                np.abs((hue[waiting] - hue[lead] + 180) % 360 - 180) < HUE_SPAN
            )
        out[waiting[joins]] = number
        waiting = waiting[~joins]
        number += 1
    return out


def _indexed(art: Art) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Every sprite as tone numbers (-1 clear), the tones, and their pixel counts."""
    keys = [color_keys(s.rgba) for s in art.sprites]
    tones, count = tally(np.concatenate([k[k >= 0] for k in keys]))
    number = np.full(1 << 24, -1, np.int32)  # a table beats searching a million tones
    number[tones] = np.arange(len(tones), dtype=np.int32)
    images = [np.where(k >= 0, number[k], -1) for k in keys]
    return images, tones, count


def _pairs(image: np.ndarray):
    """Every pair of side-by-side and stacked pixels, as (slice a, slice b)."""
    yield (slice(None), slice(None, -1)), (slice(None), slice(1, None))
    yield (slice(None, -1), slice(None)), (slice(1, None), slice(None))


def _checkered(image: np.ndarray) -> np.ndarray:
    """Pixels in the middle of a 3x3 checker of two tones.

    A 2x2 check would also match every step of a one-pixel diagonal outline.
    """
    out = np.zeros(image.shape, bool)
    c, up, down = image[1:-1, 1:-1], image[:-2, 1:-1], image[2:, 1:-1]
    left, right = image[1:-1, :-2], image[1:-1, 2:]
    hit = (up != c) & (up == down) & (up == left) & (up == right) & (up >= 0) & (c >= 0)
    for corner in (image[:-2, :-2], image[:-2, 2:], image[2:, :-2], image[2:, 2:]):
        hit &= corner == c
    out[1:-1, 1:-1] = hit
    return out


def measure_softness(art: Art) -> tuple[Softness, list]:
    """The three measures for an image, and the spots where softness is densest."""
    if not art.has_solid:
        return Softness(), []
    images, tones, count = _indexed(art)
    lab = oklab(unpack(tones))
    material = _materials(lab, count)
    n_materials = material.max() + 1
    area = np.bincount(material, weights=count, minlength=n_materials)
    total = count.sum()

    specks = np.zeros(n_materials)
    touching = np.zeros((len(tones), len(tones))) if len(tones) <= 2048 else None
    dithered, marks = 0, []
    thin = thin_tones(images, len(tones))
    edges = smoothed = 0
    for members, image, rows in stacks(images, -1):
        near_tone = np.zeros(image.shape, bool)
        for a, b in _pairs(image):
            x, y = image[a], image[b]
            both = (x >= 0) & (y >= 0) & (x != y)
            if touching is not None:
                np.add.at(touching, (x[both], y[both]), 1)
            near = np.zeros(x.shape, bool)
            xb, yb = x[both], y[both]
            near[both] = (np.linalg.norm(lab[xb] - lab[yb], axis=1) < NEAR) & (
                material[xb] == material[yb]
            )
            near_tone[a] |= near
            near_tone[b] |= near
        labels, found = label(image)
        size = np.bincount(labels[labels >= 0], minlength=found)
        small = np.zeros(image.shape, bool)
        small[labels >= 0] = size[labels[labels >= 0]] <= SMALL_CLUSTER
        speck = small & near_tone
        specks += np.bincount(material[image[speck]], minlength=n_materials)

        hit = _checkered(image)
        dithered += int(hit.sum())
        smooth, edge = blended(image, lab, thin)
        edges += edge
        smoothed += int(smooth.sum())
        soft = speck | hit
        marks += [(art.sprites[i], soft[place], near_tone[place]) for i, place in zip(members, rows)]

    result = Softness(dither=dithered / total, smoothed=smoothed / max(edges, 1))
    counted = [
        m for m in range(n_materials)
        if area[m] >= max(MIN_MATERIAL_SHARE * total - 0.5, MIN_MATERIAL_PIXELS)
    ]
    result.materials = len(counted)
    result.covered = float(sum(area[m] for m in counted) / total)
    result.ladder_measured = touching is not None
    for m in counted:
        result.speckle = max(result.speckle, float(specks[m] / area[m]))
        if touching is not None:
            result.ladder = max(result.ladder, _ladder(m, material, lab, count, area, touching))
    spreads = [_spread(image, material) for image in images]
    result.spread = max(spreads, default=0)
    if result.spread >= SPREAD_LIMIT:
        worst = art.sprites[spreads.index(result.spread)]
        result.spread_spot = worst.spot(0, 0, worst.rgba.shape[1], worst.rgba.shape[0])
    marks.sort(key=lambda mark: mark[0].index)
    spots = _densest(marks) if result.score >= 1 else []
    # The sprite with the widest spread leads: its picture is the one that shows why.
    return result, [result.spread_spot, *spots][:6] if result.spread_spot else spots


def _spread(image: np.ndarray, material: np.ndarray) -> int:
    """How many tones it takes to cover most of a sprite's widest-spread material.

    A smooth ramp takes a great many, each too small to count as a tone of its own.
    """
    tones, count = np.unique(image[image >= 0], return_counts=True)
    order = np.lexsort((-count, material[tones]))
    mine, count = material[tones][order], count[order]
    edges = np.flatnonzero(np.diff(mine)) + 1
    least = max(MIN_MATERIAL_PIXELS, MIN_MATERIAL_SHARE * count.sum())
    worst = 0
    for part in np.split(count, edges):
        covered = np.cumsum(part)
        if covered.size and covered[-1] >= least:
            worst = max(worst, int(np.searchsorted(covered, SPREAD_SHARE * covered[-1])) + 1)
    return worst


def _ladder(m, material, lab, count, area, touching) -> int:
    """How many tones of a material touch another tone of it that is nearly the same."""
    mine = np.flatnonzero((material == m) & (count > 0.01 * area[m]))
    contact = (touching + touching.T)[np.ix_(mine, mine)]
    close = np.linalg.norm(lab[mine][:, None] - lab[mine][None], axis=2) < GRADIENT_STEP
    np.fill_diagonal(close, False)
    return int((close & (contact > 0.02 * count[mine][:, None])).any(axis=1).sum())


def _densest(marks: list, limit: int = 6) -> list:
    """The windows holding the most soft pixels."""
    found = []
    for sprite, specks, near_tone in marks:
        mask = specks if specks.any() else near_tone
        ys, xs = np.nonzero(mask)
        if not len(ys):
            continue
        cells, hits = np.unique(
            np.stack([ys // WINDOW, xs // WINDOW], axis=1), axis=0, return_counts=True
        )
        for (cy, cx), n in zip(cells, hits):
            h, w = mask.shape
            box = (cx * WINDOW, cy * WINDOW,
                   min(WINDOW, w - cx * WINDOW), min(WINDOW, h - cy * WINDOW))
            found.append((int(n), sprite.spot(*box)))
    found.sort(key=lambda f: -f[0])
    return [spot for _, spot in found[:limit]]


def check_soft_shading(art: Art) -> Finding:
    if not art.has_solid:
        return Finding(SKIP, "soft-shading", "no fully solid pixels to measure")
    soft, spots = measure_softness(art)
    blending = (
        f"{soft.ladder} blending tones (limit {LADDER_LIMIT})"
        if soft.ladder_measured else "blending tones not measured (over 2,048 colours)"
    )
    numbers = (
        f"judged {soft.materials} material(s) covering {soft.covered:.0%} of solid pixels: "
        f"specks {soft.speckle:.1%} of a material (limit {SPECKLE_LIMIT:.1%}), {blending}, "
        f"dither {soft.dither:.1%} (limit {DITHER_LIMIT:.0%}), {soft.spread} tones to cover "
        f"{SPREAD_SHARE:.0%} of a material (limit {SPREAD_LIMIT - 1}). In-between tones along "
        f"{soft.smoothed:.1%} of edge pixels, information only{art.semi_note()}"
    )
    if soft.score < 1:
        if not soft.materials:
            return Finding(
                SKIP, "soft-shading",
                f"no material big enough to judge (one needs {MIN_MATERIAL_PIXELS} px and "
                f"{MIN_MATERIAL_SHARE:.0%} of the solid pixels); dither {soft.dither:.1%}",
            )
        return Finding(OK, "soft-shading", f"flat tones: {numbers}")
    text = f"soft or noisy shading in flat style: {numbers}"
    if soft.spread_spot:
        text += f". Widest spread in the sprite at ({soft.spread_spot[1]},{soft.spread_spot[2]})"
    if all(max(s.rgba.shape[:2]) <= SMALL_SPRITE for s in art.sprites):
        text += ". Sprites this small are often flagged for ordinary 1 to 2 px detail: look"
    return Finding(WARN, "soft-shading", text, spots)


def check_colours(art: Art) -> Finding:
    keys = [color_keys(s.rgba) for s in art.sprites]
    per_sprite = [len(tally(k[k >= 0])[0]) for k in keys if (k >= 0).any()]
    if not per_sprite:
        return Finding(SKIP, "colours", "no fully solid pixels to measure")
    images, tones, count = _indexed(art)
    lab = oklab(unpack(tones))
    big = np.flatnonzero(count >= CLOSE_PAIR_SHARE * count.sum())
    dist = np.linalg.norm(lab[big][:, None] - lab[big][None], axis=2)
    a, b = np.nonzero(np.triu(dist < CLOSE_PAIR, 1))
    low, high = min(per_sprite), max(per_sprite)
    spread = f"{low}" if low == high else f"{low} to {high}"
    summary = f"{spread} colours per sprite, {len(tones)} in the image{art.semi_note()}"
    if not len(a):
        return Finding(
            OK, "colours",
            f"{summary}; no close pair among colours covering {CLOSE_PAIR_SHARE:.1%} or more",
        )
    pairs = sorted(zip(dist[a, b], big[a], big[b]))[:6]
    text = ", ".join(
        f"{hex_of(unpack(tones[i]))}/{hex_of(unpack(tones[j]))}" for _, i, j in pairs
    )
    spots = []
    for _, i, j in pairs[:3]:
        for sprite, image in zip(art.sprites, images):
            ys, xs = np.nonzero(image == j)
            if len(ys):
                spots.append(sprite.spot(xs[0], ys[0]))
                break
    return Finding(
        WARN, "colours", f"{summary}; {len(a)} pair(s) too close to tell apart: {text}", spots
    )
