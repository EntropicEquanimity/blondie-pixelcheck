"""Pixel-art fixtures drawn by code."""

from __future__ import annotations

import numpy as np
from PIL import Image

OUTLINE = (30, 20, 40, 255)
DARK = (90, 50, 140, 255)
MID = (130, 80, 190, 255)
LIGHT = (180, 140, 230, 255)
CLEAR = (0, 0, 0, 0)


def canvas(width: int = 64, height: int = 64, fill=CLEAR) -> np.ndarray:
    return np.full((height, width, 4), fill, np.uint8)


def rect(image: np.ndarray, x: int, y: int, w: int, h: int, color) -> np.ndarray:
    image[y : y + h, x : x + w] = color
    return image


def body(image: np.ndarray | None = None, x: int = 16, y: int = 12) -> np.ndarray:
    """A flat three-tone figure with an outline: nothing should complain about it."""
    image = canvas() if image is None else image
    rect(image, x, y, 31, 41, OUTLINE)
    rect(image, x + 1, y + 1, 29, 39, MID)
    rect(image, x + 1, y + 1, 9, 39, DARK)
    rect(image, x + 21, y + 1, 9, 13, LIGHT)
    return image


def noisy(amount: float = 0.35, seed: int = 1) -> np.ndarray:
    """The same figure with specks of near tones over it."""
    image = body()
    rng = np.random.default_rng(seed)
    area = image[13:52, 17:46]
    tones = np.array([(115, 68, 170, 255), (146, 94, 205, 255), (160, 110, 215, 255)], np.uint8)
    hit = rng.random(area.shape[:2]) < amount
    area[hit] = tones[rng.integers(0, 3, int(hit.sum()))]
    return image


def dithered() -> np.ndarray:
    """A hand-made two-tone checker over part of the figure."""
    image = body()
    ys, xs = np.indices((20, 19))
    image[25:45, 26:45] = np.where((((ys + xs) % 2) == 0)[..., None], DARK, MID)
    return image


def gradient() -> np.ndarray:
    """A smooth ramp of eight close tones in wide bands."""
    image = canvas(80, 40)
    for band in range(8):
        rect(image, 4 + band * 9, 4, 9, 30, (70 + band * 12, 40 + band * 9, 120 + band * 15, 255))
    return image


def save(folder, name: str, image: np.ndarray, **options):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, "RGBA").save(path, **options)
    return path


def enlarge(image: np.ndarray, k: int) -> np.ndarray:
    return image.repeat(k, axis=0).repeat(k, axis=1)


def disk(radius: int, outline=OUTLINE, fill=MID, shade=DARK) -> np.ndarray:
    """A shaded ball with an outline: many short edges, like real curved art."""
    size = radius * 2 + 1
    ys, xs = np.indices((size, size)) - radius
    out = canvas(size, size)
    far = xs**2 + ys**2
    out[far <= radius**2] = outline
    out[far <= (radius - 1) ** 2] = fill
    out[(far <= (radius - 1) ** 2) & ((xs - radius // 3) ** 2 + (ys - radius // 3) ** 2 > radius**2)] = shade
    return out


def paste(image: np.ndarray, patch: np.ndarray, x: int, y: int) -> np.ndarray:
    area = image[y : y + patch.shape[0], x : x + patch.shape[1]]
    area[patch[..., 3] > 0] = patch[patch[..., 3] > 0]
    return image


def two_materials(smooth: bool, size: int = 64) -> np.ndarray:
    """A red ball on a blue panel, with or without in-between colours along the outline."""
    scale = 4
    ys, xs = (np.indices((size * scale, size * scale)) + 0.5) / scale - size / 2
    cover = (xs**2 + (ys * 1.3) ** 2 <= (size * 0.38) ** 2).astype(float)
    cover = cover.reshape(size, scale, size, scale).mean(axis=(1, 3))
    cover = np.round(cover * 2) / 2 if smooth else (cover >= 0.5).astype(float)
    red, blue = np.array((220, 70, 50)), np.array((40, 60, 150))
    out = canvas(size, size, (0, 0, 0, 255))
    out[..., :3] = np.round(blue + (red - blue) * cover[..., None]).astype(np.uint8)
    framed = canvas(size + 8, size + 8)
    framed[4:-4, 4:-4] = out
    return framed


GREY = (150, 150, 160, 255)
SLATE = (90, 90, 100, 255)
INK = (20, 20, 20, 255)


def diagonal(image: np.ndarray, x: int, y: int, length: int, color) -> None:
    for i in range(length):
        image[y + i, x + i] = color


def ui_panel() -> np.ndarray:
    """A panel laid out on 4 px steps with three 1 px diagonal icons."""
    image = canvas(128, 96, SLATE)
    rect(image, 4, 4, 120, 88, GREY)
    for row in range(3):
        rect(image, 12, 12 + row * 24, 104, 16, SLATE)
        rect(image, 16, 16 + row * 24, 8, 8, GREY)
        diagonal(image, 101, 16 + row * 24, 7, INK)
        for i in range(6):
            rect(image, 32 + i * 10 - i * 10 % 4, 16 + row * 24, 4, 8, INK)
    return image


def stone_floor() -> np.ndarray:
    """An opaque floor of 8 px squares with five 1 px pebbles."""
    image = canvas(96, 64, GREY)
    tones = (GREY, SLATE, (120, 120, 130, 255))
    rng = np.random.default_rng(3)
    for y in range(0, 64, 8):
        for x in range(0, 96, 8):
            rect(image, x, y, 8, 8, tones[rng.integers(0, 3)])
    for x, y in ((13, 11), (37, 45), (61, 19), (77, 53), (29, 29)):
        image[y, x] = INK
    return image


def brick_wall() -> np.ndarray:
    """Bricks on a 4 px grid, each with a 1 px highlight."""
    image = canvas(96, 64, SLATE)
    for row in range(8):
        for x in range(-16 if row % 2 else 0, 96, 32):
            left = max(x, 0)
            rect(image, left, row * 8, min(x + 28, 96) - left, 4, (170, 80, 60, 255))
            if left + 8 < 96:
                rect(image, left + 2, row * 8 + 1, 5, 1, (220, 130, 100, 255))
    return image


def block_font() -> np.ndarray:
    """Letters with 3 px strokes above a row of 1 px dots."""
    image = canvas(99, 48, SLATE)
    for i in range(8):
        x = 3 + i * 12
        rect(image, x, 3, 3, 15, INK)
        rect(image, x, 3 + 6 * (i % 3), 9, 3, INK)
        rect(image, x + 6 * (i % 2), 9, 3, 9, INK)
    for x in range(4, 96, 5):
        image[31, x] = INK
    return image


def hero_and_platform() -> np.ndarray:
    """A true-size hero beside a platform tile made of 4 px blocks."""
    image = paste(canvas(160, 80), disk(30), 2, 2)
    for i in range(60):
        image[14 + (i * 7) % 37, 14 + (i * 11) % 35] = LIGHT
    rect(image, 80, 8, 64, 48, SLATE)
    rect(image, 80, 8, 64, 8, (60, 140, 60, 255))
    for x, y in ((84, 24), (104, 32), (124, 24), (92, 44), (132, 44), (112, 48)):
        rect(image, x, y, 8, 4, GREY)
    return image


def scaled_patch_in_art(size: int, x: int = 50, y: int = 9) -> np.ndarray:
    """True-size art with one 2x ball of `size` pixels pasted in."""
    image = canvas(128, 80, (60, 80, 110, 255))
    paste(image, disk(18), 4, 4)
    for i in range(70):
        image[45 + (i * 7) % 31, 3 + (i * 11) % 103] = LIGHT
    return paste(image, enlarge(disk(size // 4 - 1 + size % 4 // 2), 2), x, y)


def even_grass() -> np.ndarray:
    """2x2 tufts that all sit on even positions."""
    image = canvas(32, 32, (60, 140, 60, 255))
    for x, y in ((2, 2), (10, 6), (22, 4), (6, 16), (16, 12), (26, 18), (12, 24), (20, 28)):
        rect(image, x, y, 2, 2, (40, 100, 40, 255))
    for x, y in ((8, 10), (18, 22), (28, 10), (4, 28)):
        rect(image, x, y, 2, 2, (90, 170, 70, 255))
    return image
