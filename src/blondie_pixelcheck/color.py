"""Colour distance as the eye sees it (Oklab)."""

from __future__ import annotations

import numpy as np


def oklab(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) sRGB bytes to (..., 3) Oklab."""
    c = np.asarray(rgb, np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    to_lms = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    lms = np.cbrt(linear @ to_lms.T)
    to_lab = np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )
    return lms @ to_lab.T


def hex_of(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb[:3])


def color_keys(rgba: np.ndarray) -> np.ndarray:
    """One integer per solid pixel (0xRRGGBB); -1 where the pixel is not solid."""
    rgb = rgba[..., :3].astype(np.int32)
    keys = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    return np.where(rgba[..., 3] == 255, keys, -1)


def tally(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values and how often each occurs (np.unique, but faster on big images)."""
    ordered = np.sort(values, axis=None)
    if not ordered.size:
        return ordered, np.zeros(0, int)
    first = np.flatnonzero(np.concatenate([[True], ordered[1:] != ordered[:-1]]))
    return ordered[first], np.diff(np.append(first, ordered.size))


def unpack(keys: np.ndarray) -> np.ndarray:
    return np.stack([keys >> 16, (keys >> 8) & 255, keys & 255], axis=-1)
