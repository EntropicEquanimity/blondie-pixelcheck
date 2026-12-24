"""`ok` means measured: otherwise SKIP, or the text says exactly what was measured."""

from __future__ import annotations

from art import DARK, LIGHT, MID, body, canvas, rect, save


def test_stray_pixels_under_the_limit_are_counted(tmp_path, check):
    image = canvas(64, 64)
    rect(image, 2, 2, 60, 60, MID)
    for i in range(30):
        image[5 + i % 6 * 8, 5 + i // 6 * 9] = LIGHT
    finding = check(save(tmp_path, "s.png", image))["loose-pixels"]
    assert finding.level == "ok"
    assert "30 single pixel(s)" in finding.text and "limit 2%" in finding.text


def test_no_material_big_enough_to_judge_is_skipped(tmp_path, check):
    image = canvas(32, 32)
    rect(image, 4, 4, 5, 5, MID)
    finding = check(save(tmp_path, "s.png", image), style="flat")["soft-shading"]
    assert finding.level == "SKIP" and "big enough" in finding.text


def test_half_transparent_art_is_not_passed_as_flat(tmp_path, check):
    image = canvas()
    rect(image, 8, 8, 40, 40, (130, 80, 190, 200))
    found = check(save(tmp_path, "g.png", image), style="flat")
    assert found["soft-shading"].level == "SKIP"
    assert found["colours"].level == "SKIP"
    assert found["loose-pixels"].level == "SKIP"


def test_half_transparent_colours_are_held_to_the_palette(tmp_path, check):
    palette = tmp_path / "p.hex"
    palette.write_text("5a328c\n")
    image = canvas()
    rect(image, 8, 8, 20, 20, DARK)
    rect(image, 30, 30, 10, 10, (255, 0, 0, 120))
    finding = check(save(tmp_path, "g.png", image), palette=palette)["palette"]
    assert finding.level == "FAIL" and "#ff0000 x100" in finding.text


def test_partly_transparent_art_says_what_shading_measured(tmp_path, check):
    image = body()
    rect(image, 2, 2, 8, 8, (130, 80, 190, 128))
    text = check(save(tmp_path, "s.png", image), style="flat")["soft-shading"].text
    assert "64 half-transparent pixel(s) not measured" in text


def test_opaque_sheet_says_edges_and_ground_were_not_checked(tmp_path):
    from blondie_pixelcheck.check import run_check

    sheet = canvas(128, 64, MID)
    rect(sheet, 10, 10, 4, 4, DARK)  # small details: a tile, not art on a backdrop
    rect(sheet, 74, 10, 4, 4, DARK)
    result = run_check(save(tmp_path, "s.png", sheet), frame="64x64")
    frames = [f for f in result.findings if f.id == "frames"]
    assert any(f.level == "SKIP" and "cut edges" in f.text for f in frames)
    assert not any(f.level == "ok" and "no faults" in f.text for f in frames)


def test_two_frame_row_says_ground_line_was_not_checked(tmp_path, check):
    sheet = canvas(128, 64)
    rect(sheet, 20, 20, 20, 30, MID)
    rect(sheet, 84, 20, 20, 30, MID)
    text = check(save(tmp_path, "s.png", sheet), frame="64x64")["frames"].text
    assert "ground line not checked" in text


def test_gutter_split_is_stated_with_floating_parts(tmp_path, check):
    image = canvas(80, 40)
    rect(image, 4, 4, 30, 30, MID)
    rect(image, 52, 4, 16, 16, LIGHT)  # a detached part, or a second sprite
    finding = check(save(tmp_path, "p.png", image))["floating-parts"]
    assert "2 sprites by clear gutters" in finding.text and "--frame" in finding.text


def test_ok_texts_say_what_was_measured(tmp_path, check):
    found = check(save(tmp_path, "a.png", body()), style="flat")
    assert "0.5%" in found["colours"].text
    assert "material(s)" in found["soft-shading"].text
