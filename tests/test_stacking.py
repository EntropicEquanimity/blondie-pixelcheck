"""Frames checked in one stacked pass must give the same findings as one frame at a time."""

from __future__ import annotations

import pytest
from art import DARK, LIGHT, MID, OUTLINE, body, canvas, disk, noisy, paste, rect, save, two_materials

from blondie_pixelcheck import shapes, tones
from blondie_pixelcheck.check import run_check


def one_at_a_time(arrays, fill):
    for index, array in enumerate(arrays):
        yield [index], array.copy(), [slice(0, array.shape[0])]


def small_frames():
    """8 frames of 32x8 whose in-between pixels only make a run together with a neighbour."""
    sheet = canvas(32, 64, DARK)
    sheet[:, 16:] = LIGHT
    for i in range(8):
        for y in (0, 5, 7):
            sheet[i * 8 + y, 16] = (135, 95, 185, 255)
        sheet[i * 8 + 3, 2 + i] = (0, 0, 0, 0)
    return sheet, "32x8"


def many_stray_pixels():
    sheet = canvas(256, 64)
    for i in range(4):
        paste(sheet, noisy(seed=i), i * 64, 0)
        for n in range(12):
            sheet[2 + i, i * 64 + 2 + n * 4] = OUTLINE
        rect(sheet, i * 64 + 52, 56, 3, 3, LIGHT)
    return sheet, "64x64"


def uneven_pieces():
    sheet = canvas(300, 100)
    paste(sheet, body(), 0, 0)
    paste(sheet, two_materials(smooth=True, size=40), 80, 4)
    paste(sheet, disk(20, fill=DARK), 150, 2)
    paste(sheet, noisy(), 200, 20)
    rect(sheet, 196, 30, 2, 2, DARK)
    return sheet, None


@pytest.mark.parametrize("make", [small_frames, many_stray_pixels, uneven_pieces])
def test_stacked_and_single_frames_agree(tmp_path, monkeypatch, make):
    image, frame = make()
    path = save(tmp_path, "s.png", image)

    def report():
        found = run_check(path, frame, None, "flat").findings
        return [(f.id, f.level, f.text, [tuple(map(int, s)) for s in f.spots]) for f in found]

    stacked = report()
    monkeypatch.setattr(shapes, "stacks", one_at_a_time)
    monkeypatch.setattr(tones, "stacks", one_at_a_time)
    assert report() == stacked


