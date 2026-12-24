"""Each check: something it must catch, and a near miss it must stay quiet on."""

from __future__ import annotations

import numpy as np
from art import DARK, LIGHT, MID, OUTLINE, body, canvas, dithered, disk, enlarge, gradient
from art import noisy, rect, save

from blondie_pixelcheck.check import run_check


def levels(found) -> dict:
    return {name: finding.level for name, finding in found.items()}


def test_flat_sprite_with_eye_glint_is_quiet(tmp_path, check):
    image = body()
    rect(image, 26, 22, 3, 3, OUTLINE)
    image[22, 26] = (255, 255, 255, 255)
    found = levels(check(save(tmp_path, "hero.png", image), style="flat"))
    assert "WARN" not in found.values() and "FAIL" not in found.values(), found


def test_half_transparent_edges(tmp_path, check):
    image = body()
    rect(image, 15, 12, 1, 20, (130, 80, 190, 128))
    finding = check(save(tmp_path, "a.png", image))["alpha"]
    assert finding.level == "WARN" and "20 half-transparent" in finding.text
    assert finding.spots == [(0, 15, 12, 1, 20)]


def test_noise_is_flagged_only_in_flat_style(tmp_path, check):
    path = save(tmp_path, "n.png", noisy())
    flat = check(path, style="flat")["soft-shading"]
    assert flat.level == "WARN" and flat.spots
    assert check(path)["soft-shading"].level == "SKIP"


def test_two_tone_dither_is_flagged_in_flat(tmp_path, check):
    path = save(tmp_path, "d.png", dithered())
    assert check(path, style="flat")["soft-shading"].level == "WARN"


def test_diagonal_outlines_are_not_dither(tmp_path, check):
    image = canvas()
    for i in range(40):
        rect(image, 10 + i, 10 + i, 1, 1, OUTLINE)
        rect(image, 11 + i, 10 + i, 12, 1, MID)
    finding = check(save(tmp_path, "s.png", image), style="flat")["soft-shading"]
    assert finding.level == "ok", finding.text


def test_smooth_gradient_is_flagged(tmp_path, check):
    path = save(tmp_path, "g.png", gradient())
    assert check(path, style="flat")["soft-shading"].level == "WARN"


def test_ten_flat_colours_stay_quiet(tmp_path, check):
    image = canvas(128, 64)
    colors = [(230, 40, 40), (240, 150, 30), (240, 220, 40), (60, 180, 60), (40, 180, 180),
              (50, 90, 220), (140, 60, 200), (220, 80, 160), (120, 80, 40), (200, 200, 200)]
    for i, color in enumerate(colors):
        rect(image, 3 + i * 11, 7, 11, 41, (*color, 255))  # not on a grid
    found = check(save(tmp_path, "ten.png", image), style="flat")
    assert found["soft-shading"].level == "ok"
    assert found["colours"].level == "ok" and "10 colours" in found["colours"].text


def test_loose_pixels(tmp_path, check):
    image = body()
    image[5, 5] = MID  # alone in empty space
    finding = check(save(tmp_path, "l.png", image))["loose-pixels"]
    assert finding.level == "WARN" and (0, 5, 5, 1, 1) in finding.spots


def test_many_specks_inside_a_sprite(tmp_path, check):
    finding = check(save(tmp_path, "n.png", noisy(0.15)))["loose-pixels"]
    assert finding.level == "WARN" and "match no neighbour" in finding.text


def test_one_pixel_diagonal_line_is_not_loose(tmp_path, check):
    image = body()
    for i in range(10):
        image[2 + i, 2 + i] = OUTLINE
    assert check(save(tmp_path, "d.png", image))["loose-pixels"].level == "ok"


def test_floating_part_lists_size_and_gap(tmp_path, check):
    image = body()
    rect(image, 52, 14, 4, 3, LIGHT)  # a flag beside the roof
    finding = check(save(tmp_path, "f.png", image))["floating-parts"]
    assert finding.level == "WARN"
    assert "12px at (52,14) gap 5px" in finding.text and "effects" in finding.text


def test_attached_part_is_not_floating(tmp_path, check):
    image = body()
    rect(image, 47, 14, 4, 3, LIGHT)  # touching the body
    assert check(save(tmp_path, "f.png", image))["floating-parts"].level == "ok"


def test_packed_sheet_of_bodies_is_not_floating_parts(tmp_path, check):
    image = canvas(128, 80)
    body(image, 2, 2)
    body(image, 40, 36)
    body(image, 80, 2)
    assert check(save(tmp_path, "p.png", image))["floating-parts"].level == "ok"


def test_even_enlargement_gives_true_size(tmp_path, check):
    finding = check(save(tmp_path, "x4.png", enlarge(body(), 4)))["pixel-size"]
    assert finding.level == "WARN" and "4x" in finding.text and "64x64" in finding.text


def test_enlarged_noise_is_still_found_at_source_coordinates(tmp_path, check):
    found = check(save(tmp_path, "x4.png", enlarge(noisy(), 4)), style="flat")
    spot = found["soft-shading"].spots[0]
    assert found["soft-shading"].level == "WARN" and spot[3] > 32


def test_one_x_details_on_an_enlarged_drawing_are_questioned(tmp_path, check):
    image = enlarge(disk(14), 4)
    for i in range(30):
        rect(image, 40 + (i % 6) * 3, 40 + (i // 6) * 3, 1, 1, OUTLINE)
    finding = check(save(tmp_path, "m.png", image))["pixel-size"]
    assert finding.level == "WARN" and finding.spots and "4x" in finding.text


def test_true_size_art_is_one_pixel_size(tmp_path, check):
    assert check(save(tmp_path, "a.png", noisy()))["pixel-size"].level == "ok"


def test_close_colours(tmp_path, check):
    image = body()
    rect(image, 30, 30, 10, 10, (132, 81, 191, 255))
    finding = check(save(tmp_path, "c.png", image))["colours"]
    assert finding.level == "WARN" and "#8250be/#8451bf" in finding.text


def test_palette_fail_names_nearest(tmp_path, check):
    palette = tmp_path / "p.hex"
    palette.write_text("1e1428\n5a328c\n8250be\nb48ce6\n")
    image = body()
    rect(image, 30, 30, 2, 2, (128, 80, 190, 255))
    found = check(save(tmp_path, "c.png", image), palette=palette)["palette"]
    assert found.level == "FAIL" and "#8050be x4 (nearest #8250be)" in found.text


def test_art_inside_the_palette(tmp_path, check):
    palette = tmp_path / "p.gpl"
    palette.write_text("GIMP Palette\nName: t\n#\n" + "".join(
        f"{r} {g} {b} x\n" for r, g, b, _ in (OUTLINE, DARK, MID, LIGHT)))
    assert check(save(tmp_path, "c.png", body()), palette=palette)["palette"].level == "ok"


def walk(bottoms) -> np.ndarray:
    sheet = canvas(64 * len(bottoms), 64)
    for i, bottom in enumerate(bottoms):
        rect(sheet, 64 * i + 20, bottom - 30, 20, 30, MID)
    return sheet


def test_ground_line_jump(tmp_path, check):
    path = save(tmp_path, "walk.png", walk([60, 60, 58, 60]))
    finding = check(path, frame="64x64")["frames"]
    assert finding.level == "WARN" and "frame 2 by -2px" in finding.text


def test_steady_walk_with_one_pixel_bob(tmp_path, check):
    path = save(tmp_path, "walk.png", walk([60, 59, 60, 59]))
    assert check(path, frame="64x64")["frames"].level == "ok"


def test_sheet_one_pixel_too_wide_fails(tmp_path, check):
    sheet = canvas(129, 64)
    rect(sheet, 20, 20, 20, 40, MID)
    rect(sheet, 84, 20, 20, 40, MID)
    finding = check(save(tmp_path, "s.png", sheet), frame="64x64")["frames"]
    assert finding.level == "FAIL" and "1px left over across" in finding.text


def test_empty_and_cut_frames(tmp_path, check):
    sheet = canvas(192, 64)
    rect(sheet, 40, 20, 24, 40, MID)  # reaches the right edge of frame 0
    rect(sheet, 148, 20, 24, 40, MID)
    result = run_check(save(tmp_path, "s.png", sheet), frame="64x64")
    text = " ".join(f.text for f in result.findings if f.id == "frames")
    assert "1 empty frame(s): 1" in text and "cut, in frame(s) 0" in text


def test_without_frame_size_frames_are_skipped_not_passed(tmp_path, check):
    assert check(save(tmp_path, "a.png", body()))["frames"].level == "SKIP"


def test_background_colour_is_assumed_and_said(tmp_path):
    image = canvas(fill=(0, 255, 0, 255))
    body(image)
    result = run_check(save(tmp_path, "bg.png", image))
    assert any("#00ff00 connected to the border is taken as backdrop" in n for n in result.notes)


def test_no_clear_background_skips_floating_parts(tmp_path, check):
    image = canvas(32, 32, MID)
    rect(image, 0, 0, 16, 32, DARK)
    assert check(save(tmp_path, "tile.png", image))["floating-parts"].level == "SKIP"


def test_rgb_under_clear_pixels_is_ignored(tmp_path, check):
    image = body()
    rng = np.random.default_rng(3)
    clear = image[..., 3] == 0
    image[clear, :3] = rng.integers(0, 255, (int(clear.sum()), 3))
    found = levels(check(save(tmp_path, "a.png", image), style="flat"))
    assert "WARN" not in found.values(), found


def test_fully_transparent_image(tmp_path, check):
    found = levels(check(save(tmp_path, "empty.png", canvas()), style="flat"))
    assert "FAIL" not in found.values() and found["pixel-size"] == "SKIP"


def test_folder_set_flags_the_stranger(tmp_path):
    for name in ("a", "b", "c"):
        save(tmp_path, f"{name}.png", body())
    other = body()
    for old, new in zip((OUTLINE, DARK, MID, LIGHT), (10, 90, 160, 230)):
        other[(other == old).all(axis=-1)] = (20, new, 60, 255)
    save(tmp_path, "odd.png", other)
    result = run_check(tmp_path)
    assert [f.file for f in result.findings if f.id == "set" and f.level == "WARN"] == ["odd.png"]


