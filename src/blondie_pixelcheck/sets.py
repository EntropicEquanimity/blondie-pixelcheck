"""Images in a folder that do not match the rest."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .color import color_keys, oklab, tally, unpack
from .finding import OK, SKIP, WARN, Finding
from .load import Art

SAME = 0.04  # Oklab distance within which a colour counts as shared
STRANGER = 0.5  # share of an image's pixels in colours nobody else uses


def summarise(art: Art) -> tuple[str, np.ndarray, np.ndarray, int]:
    """What the set check keeps of an image: name, colours, pixel counts, pixel size."""
    keys = np.concatenate([color_keys(s.rgba).ravel() for s in art.sprites])
    tones, count = tally(keys[keys >= 0])
    if len(tones) > 512:
        keep = np.argsort(-count)[:512]
        tones, count = tones[keep], count[keep]
    return art.name, tones, count, art.sprites[0].scale


def check_set(summaries: list[tuple[str, np.ndarray, np.ndarray, int]]) -> list[Finding]:
    usable = [s for s in summaries if len(s[1])]
    if len(usable) < 3:
        return [Finding(SKIP, "set", "needs at least 3 images to compare", file="(folder)")]
    findings = []
    everyone = Counter(t for _, tones, _, _ in usable for t in tones.tolist())
    colours = np.array(sorted(everyone), np.int32)
    users = np.array([everyone[t] for t in colours])
    lab = oklab(unpack(colours))
    for name, tones, count, _ in usable:
        own = np.isin(colours, tones)
        others = lab[users - own > 0]
        if not len(others):
            continue
        near = np.array(
            [np.linalg.norm(others - c, axis=1).min() < SAME for c in oklab(unpack(tones))]
        )
        share = 1 - count[near].sum() / count.sum()
        if share > STRANGER:
            findings.append(Finding(
                WARN, "set",
                f"{share:.0%} of its pixels use colours no other image in the folder comes near",
                file=name,
            ))
    usual = Counter(s[3] for s in usable).most_common(1)[0][0]
    for name, _, _, scale in usable:
        if scale != usual:
            findings.append(Finding(
                WARN, "set", f"pixel size {scale}x, while most of the folder is {usual}x", file=name
            ))
    return findings or [Finding(OK, "set", f"{len(usable)} images share colours and pixel size",
                                file="(folder)")]
