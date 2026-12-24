"""Smooth gradients are soft shading; deliberate lines of one tone are not."""

from __future__ import annotations

import numpy as np
import pytest
from art import DARK, LIGHT, MID, OUTLINE, body, canvas, disk, rect, save, two_materials
from PIL import Image


def ramp(shape: str, size: int = 64) -> np.ndarray:
    """A field going from 0 to 1."""
    ys, xs = np.indices((size, size)) / (size - 1)
    if shape == "vertical":
        return ys
    if shape == "diagonal":
        return (xs + ys) / 2
    return np.clip(np.hypot(xs - 0.5, ys - 0.5) * 2, 0, 1)


def greys(shape: str, tones: int) -> np.ndarray:
    step = np.minimum((ramp(shape) * tones).astype(int), tones - 1)
    out = canvas(fill=(0, 0, 0, 255))
    out[..., :3] = (30 + step * (200 / (tones - 1))).astype(np.uint8)[..., None]
    return out


@pytest.mark.parametrize("shape", ["vertical", "diagonal", "round"])
@pytest.mark.parametrize("tones", [16, 64, 256])
def test_gradients_are_soft_shading(tmp_path, check, shape, tones):
    finding = check(save(tmp_path, "g.png", greys(shape, tones)), style="flat")["soft-shading"]
    assert finding.level == "WARN" and "tones to cover 90%" in finding.text, finding.text


def test_a_smooth_16_bit_gradient_is_soft_shading(tmp_path, check):
    values = np.linspace(0, 65535, 4096).reshape(64, 64).astype(np.uint16)
    path = tmp_path / "g.png"
    Image.fromarray(values).save(path)
    assert check(path, style="flat")["soft-shading"].level == "WARN"


@pytest.mark.parametrize("shape", ["vertical", "diagonal", "round"])
def test_three_flat_tones_are_quiet(tmp_path, check, shape):
    finding = check(save(tmp_path, "f.png", greys(shape, 3)), style="flat")["soft-shading"]
    assert finding.level == "ok", finding.text


def bevel() -> np.ndarray:
    """A plain 1 px bevel inside an outline."""
    image = canvas()
    rect(image, 8, 8, 48, 48, OUTLINE)
    rect(image, 9, 9, 46, 46, MID)
    rect(image, 9, 9, 46, 1, LIGHT)
    rect(image, 9, 9, 1, 46, LIGHT)
    rect(image, 9, 54, 46, 1, DARK)
    rect(image, 54, 9, 1, 46, DARK)
    return image


def inner_rim() -> np.ndarray:
    """A 1 px shade rim all round, inside the outline."""
    image = canvas()
    rect(image, 8, 8, 48, 48, OUTLINE)
    rect(image, 9, 9, 46, 46, DARK)
    rect(image, 10, 10, 44, 44, MID)
    return image


def curved_rim() -> np.ndarray:
    image = canvas()
    ball = disk(24, fill=DARK, shade=DARK)
    ball[disk(24)[..., 3] > 0] = ball[disk(24)[..., 3] > 0]
    inner = disk(22, outline=MID, fill=MID, shade=MID)
    image[4:53, 4:53] = ball
    area = image[6:51, 6:51]
    area[inner[..., 3] > 0] = inner[inner[..., 3] > 0]
    return image


@pytest.mark.parametrize(
    "image",
    [bevel(), inner_rim(), curved_rim(), two_materials(smooth=True), body()],
    ids=["bevel", "rim", "curved-rim", "anti-aliased", "flat"],
)
def test_in_between_tones_are_information_not_a_verdict(tmp_path, check, image):
    finding = check(save(tmp_path, "a.png", image), style="flat")["soft-shading"]
    assert finding.level == "ok", finding.text
    assert "information only" in finding.text
