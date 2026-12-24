"""Opening awkward files."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from art import MID, body, canvas, rect, save
from PIL import Image

from blondie_pixelcheck import check as check_module
from blondie_pixelcheck import load
from blondie_pixelcheck.check import run_check
from blondie_pixelcheck.load import Unreadable, open_art


def test_sixteen_bit_grey_is_scaled_not_clipped(tmp_path):
    values = np.array([[0, 16448, 32896, 65535]], np.uint16).repeat(4, axis=0)
    Image.fromarray(values).save(tmp_path / "deep.png")
    page = open_art(tmp_path / "deep.png", "deep.png").pages[0]
    assert sorted(set(page[..., 0].ravel().tolist())) == [0, 64, 128, 255]


def test_grass_tile_keeps_its_base_colour(tmp_path):
    tile = canvas(32, 32, (60, 140, 60, 255))
    for x, y in ((4, 4), (14, 9), (24, 6), (8, 20), (19, 24), (27, 17)):
        rect(tile, x, y, 2, 2, (40, 100, 40, 255))
    art = open_art(save(tmp_path, "grass.png", tile), "grass.png")
    assert art.opaque and (art.pages[0][..., 3] == 255).all()
    assert "whole image treated as art" in art.background


def test_only_backdrop_connected_to_the_border_is_removed(tmp_path):
    image = body(canvas(fill=(0, 255, 0, 255)))
    rect(image, 28, 30, 5, 5, (0, 255, 0, 255))  # the same green, enclosed by the art
    art = open_art(save(tmp_path, "s.png", image), "s.png")
    alpha = art.pages[0][..., 3]
    assert alpha[0, 0] == 0 and alpha[32, 30] == 255


def junction(link, target) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_folder_links_are_not_followed(tmp_path):
    folder = tmp_path / "art"
    save(folder, "a.png", body())
    junction(folder / "again", folder)
    try:
        result = run_check(folder)
        assert result.checked == 1
    finally:
        os.rmdir(folder / "again") if sys.platform == "win32" else os.unlink(folder / "again")


def test_an_unexpected_error_skips_only_that_file(tmp_path, monkeypatch):
    save(tmp_path, "a.png", body())
    save(tmp_path, "b.png", body())
    real = check_module.check_image

    def explode(art, *args):
        if art.name == "a.png":
            raise ZeroDivisionError("boom")
        return real(art, *args)

    monkeypatch.setattr(check_module, "check_image", explode)
    result = run_check(tmp_path)
    assert result.checked == 1
    skipped = [f for f in result.findings if f.file == "a.png"]
    assert [(f.level, f.id) for f in skipped] == [("SKIP", "load")]
    assert "ZeroDivisionError" in skipped[0].text


def test_exif_orientation_is_ignored(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees", which game engines do not apply
    save(tmp_path, "turned.png", canvas(20, 10, MID), exif=exif)
    assert open_art(tmp_path / "turned.png", "turned.png").size == (20, 10)


@pytest.mark.parametrize("frame", [(1, 1), None])
def test_more_than_4096_frames(tmp_path, frame):
    if frame:
        path = save(tmp_path, "many.png", canvas(65, 64, MID))
        with pytest.raises(Unreadable, match="4,096 frames"):
            open_art(path, "many.png", frame)
    else:
        dots = canvas(200, 200)
        for y in range(0, 200, 2):
            for x in range(0, 200, 2):
                dots[y, x] = MID
        art = open_art(save(tmp_path, "dots.png", dots), "dots.png")
        assert len(art.sprites) == 1 and "4,096" in art.layout


def test_opening_does_not_touch_the_warning_filters(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("catch_warnings is not thread-safe")

    path = save(tmp_path, "a.png", body())
    monkeypatch.setattr(load, "warnings", SimpleNamespace(catch_warnings=refuse), raising=False)
    assert load.open_art(path, "a.png").size == (64, 64)


def test_no_pillow_size_warning(tmp_path):
    assert Image.MAX_IMAGE_PIXELS is None
