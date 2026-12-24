"""In-between colours along an edge between two materials."""

from __future__ import annotations

from art import DARK, LIGHT, OUTLINE, body, rect, save, two_materials


def test_hard_edge_is_quiet(tmp_path, check):
    path = save(tmp_path, "a.png", two_materials(smooth=False))
    assert check(path, style="flat")["soft-shading"].level == "ok"


def test_one_pixel_shading_rim_in_a_tone_used_elsewhere_is_quiet(tmp_path, check):
    image = body()
    rect(image, 17, 13, 29, 1, DARK)  # a 1 px rim between outline and base, on two sides
    rect(image, 45, 13, 1, 39, DARK)
    finding = check(save(tmp_path, "r.png", image), style="flat")["soft-shading"]
    assert finding.level == "ok", finding.text


def test_thin_highlight_is_quiet(tmp_path, check):
    image = body()
    rect(image, 27, 14, 1, 36, LIGHT)
    rect(image, 16, 30, 31, 1, OUTLINE)
    assert check(save(tmp_path, "h.png", image), style="flat")["soft-shading"].level == "ok"


