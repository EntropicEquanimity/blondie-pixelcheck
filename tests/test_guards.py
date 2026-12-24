"""Behaviour that must not quietly stop working."""

from __future__ import annotations

import pytest
from art import DARK, LIGHT, MID, OUTLINE, body, canvas, enlarge, noisy, rect, save
from PIL import Image

from blondie_pixelcheck import check as check_module
from blondie_pixelcheck.check import run_check


def frames_text(tmp_path, sheet) -> str:
    result = run_check(save(tmp_path, "s.png", sheet), frame="64x64")
    return " ".join(f.text for f in result.findings if f.id == "frames" and f.level == "WARN")


@pytest.mark.parametrize("x,y", [(30, 0), (0, 20), (30, 34)], ids=["top", "left", "bottom"])
def test_art_on_a_frame_edge(tmp_path, x, y):
    sheet = canvas(256, 64)
    for i in range(3):
        rect(sheet, i * 64 + 20, 20, 20, 30, MID)  # three frames standing on row 50
    rect(sheet, 192 + x, y, 20, 30, MID)
    assert "cut, in frame(s) 3" in frames_text(tmp_path, sheet)


def test_a_folder_with_one_pixel_size_out_of_step(tmp_path):
    for name in "abc":
        save(tmp_path, f"{name}.png", body())
    save(tmp_path, "big.png", enlarge(body(), 4))
    found = [f for f in run_check(tmp_path).findings if f.id == "set" and f.level == "WARN"]
    assert [(f.file, f.text) for f in found] == [
        ("big.png", "pixel size 4x, while most of the folder is 1x")
    ]


def test_a_removed_backdrop_is_not_counted_as_art(tmp_path, check):
    image = body(canvas(fill=(0, 255, 0, 255)))
    found = check(save(tmp_path, "bg.png", image))
    assert found["floating-parts"].level == "ok"
    assert "4 colours per sprite" in found["colours"].text


def test_images_over_the_file_limit_are_said_to_be_skipped(tmp_path, monkeypatch):
    for name in "abc":
        save(tmp_path, f"{name}.png", body())
    monkeypatch.setattr(check_module, "MAX_FILES", 2)
    result = run_check(tmp_path)
    assert result.checked == 2
    assert any("SKIP 1 images over the 2 limit" in note for note in result.notes)


PALETTE = (OUTLINE, DARK, MID, LIGHT)


def write_pal(path):
    rows = "".join(f"{r} {g} {b}\n" for r, g, b, _ in PALETTE)
    path.write_text(f"JASC-PAL\n0100\n{len(PALETTE)}\n{rows}")


def write_png(path):
    swatch = canvas(len(PALETTE), 1)
    for i, colour in enumerate(PALETTE):
        swatch[0, i] = colour
    Image.fromarray(swatch).save(path)


@pytest.mark.parametrize("name,write", [("p.pal", write_pal), ("p.png", write_png)])
def test_pal_and_png_palettes(tmp_path, check, name, write):
    write(tmp_path / name)
    good = save(tmp_path / "art", "good.png", body())
    assert check(good, palette=tmp_path / name)["palette"].level == "ok"
    bad = save(tmp_path / "art", "bad.png", noisy())
    assert check(bad, palette=tmp_path / name)["palette"].level == "FAIL"


@pytest.mark.parametrize("suffix,options", [("webp", {"lossless": True}), ("bmp", {})])
def test_webp_and_bmp(tmp_path, check, suffix, options):
    image = body(canvas(fill=(0, 255, 0, 255))) if suffix == "bmp" else body()
    path = tmp_path / f"a.{suffix}"
    saved = Image.fromarray(image)
    saved.convert("RGB" if suffix == "bmp" else "RGBA").save(path, **options)
    result = run_check(tmp_path)
    assert result.checked == 1
    assert "4 colours per sprite" in check(path)["colours"].text


def test_the_1024_by_1024_frame_limit_case_says_why(tmp_path):
    path = save(tmp_path, "s.png", canvas(1024, 1024, MID))
    from blondie_pixelcheck.load import Unreadable

    with pytest.raises(Unreadable, match="4,096 frames"):
        run_check(path, frame="8x8")
