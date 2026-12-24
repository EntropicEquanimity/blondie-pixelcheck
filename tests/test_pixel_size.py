"""Pixel size: never a FAIL, and quiet on layouts drawn chunky on purpose."""

from __future__ import annotations

import numpy as np
import pytest
from art import (
    DARK, LIGHT, MID, OUTLINE, block_font, body, brick_wall, canvas, disk, enlarge, even_grass,
    hero_and_platform, noisy, paste, rect, save, scaled_patch_in_art, stone_floor, ui_panel,
)


def chunky_with_details() -> np.ndarray:
    image = canvas(24, 24)
    paste(image, disk(9), 2, 2)
    image = enlarge(image, 2)
    for x, y in ((17, 19), (27, 19), (23, 31)):
        image[y, x] = LIGHT
    return image


def grass_tile() -> np.ndarray:
    tile = canvas(32, 32, (60, 140, 60, 255))
    for x, y in ((2, 2), (10, 6), (22, 4), (6, 16), (16, 12), (26, 18), (12, 24), (20, 28)):
        rect(tile, x, y, 2, 2, (40, 100, 40, 255))
        rect(tile, x + 2, y - 2 if y > 1 else y, 2, 2, (90, 170, 70, 255))
    for x, y in ((7, 9), (19, 21), (29, 11)):
        tile[y, x] = (130, 200, 90, 255)
    return tile


@pytest.mark.parametrize("image", [chunky_with_details(), grass_tile()], ids=["chunky", "grass"])
def test_chunky_art_with_fine_details_never_fails(tmp_path, check, image):
    finding = check(save(tmp_path, "c.png", image))["pixel-size"]
    assert finding.level != "FAIL", finding.text
    if finding.level == "WARN":
        assert finding.text.rstrip().endswith("?"), finding.text


@pytest.mark.parametrize("k", [2, 3])
def test_scaled_part_pasted_into_true_size_art_is_questioned(tmp_path, check, k):
    image = canvas(128, 80)
    paste(image, disk(30), 2, 2)
    for i in range(40):
        image[20 + i % 25, 14 + (i * 7) % 37] = LIGHT
    paste(image, enlarge(disk(11), k), 58, 4)
    finding = check(save(tmp_path, "p.png", image))["pixel-size"]
    assert finding.level == "WARN", finding.text
    assert f"{k}x" in finding.text and finding.text.rstrip().endswith("?")
    spot = finding.spots[0]
    assert spot[1] >= 50 and spot[3] >= 24, spot


def flat_even_shapes() -> np.ndarray:
    image = paste(canvas(96, 64), disk(20), 2, 2)
    for i in range(5):
        rect(image, 52 + i * 8, 10, 6, 40, (DARK, MID, LIGHT, MID, DARK)[i])
    return image


def two_to_one_lines() -> np.ndarray:
    image = paste(canvas(96, 64), disk(14), 2, 2)
    for row in range(24):
        for line in range(4):
            rect(image, 34 + row * 2, 4 + row + line * 8, 2, 1, OUTLINE)
    return image


@pytest.mark.parametrize(
    "image",
    [flat_even_shapes(), two_to_one_lines(), paste(canvas(96, 80), disk(34), 4, 4), noisy()],
    ids=["even-rectangles", "2:1-lines", "big-ball", "noise"],
)
def test_true_size_art_is_left_alone(tmp_path, check, image):
    finding = check(save(tmp_path, "t.png", image))["pixel-size"]
    assert finding.level == "ok", finding.text


def test_each_sprite_is_reduced_by_its_own_scale(tmp_path, check):
    sheet = canvas(400, 256)
    paste(sheet, enlarge(disk(20), 4), 0, 0)
    fine = disk(40)
    for i in range(120):
        fine[20 + (i * 7) % 41, 20 + (i * 13) % 39] = LIGHT
    fine[4, 4] = MID  # a stray pixel in the true-size neighbour
    paste(sheet, fine, 300, 100)
    found = check(save(tmp_path, "m.png", sheet))
    assert (0, 0) != (found["loose-pixels"].level, "ok")
    assert any(s[1:3] == (304, 104) for s in found["loose-pixels"].spots), found["loose-pixels"]
    assert found["pixel-size"].level == "WARN" and "4x" in found["pixel-size"].text


def test_two_enlargements_on_one_sheet_are_both_read_at_true_size(tmp_path, check):
    sheet = canvas(400, 256)
    paste(sheet, enlarge(disk(20), 4), 0, 0)
    small = disk(20)
    small[1, 1] = MID
    paste(sheet, enlarge(small, 2), 270, 60)
    found = check(save(tmp_path, "m.png", sheet))
    assert found["pixel-size"].level == "WARN"
    assert "2x" in found["pixel-size"].text and "4x" in found["pixel-size"].text
    assert any(s[1:] == (272, 62, 2, 2) for s in found["loose-pixels"].spots), found["loose-pixels"]


GOOD = [ui_panel, stone_floor, brick_wall, block_font, hero_and_platform]


@pytest.mark.parametrize("make", GOOD, ids=[f.__name__ for f in GOOD])
def test_chunky_layouts_are_quiet(tmp_path, check, make):
    found = check(save(tmp_path, "g.png", make()))
    assert found["pixel-size"].level == "ok", found["pixel-size"].text
    assert found["pixel-size"].text.count("straight blocks") == 1


@pytest.mark.parametrize("x,y", [(50, 9), (53, 11), (71, 14)])
@pytest.mark.parametrize("size", [24, 32, 44])
def test_a_scaled_patch_is_named_and_marked(tmp_path, check, size, x, y):
    finding = check(save(tmp_path, "p.png", scaled_patch_in_art(size, x, y)))["pixel-size"]
    assert finding.level == "WARN", finding.text
    assert "marked part looks enlarged 2x" in finding.text and finding.text.endswith("?")
    _, sx, sy, w, h = finding.spots[0]
    assert sx >= x - 12 and sy >= y - 12 and sx + w <= x + size + 12, finding.spots[0]


def test_even_blocks_of_one_shape_are_only_possibly_enlarged(tmp_path, check):
    found = check(save(tmp_path, "g.png", even_grass()))
    finding = found["pixel-size"]
    assert finding.level == "WARN" and "may be" in finding.text, finding.text
    assert found["loose-pixels"].level == "ok", found["loose-pixels"].text
