"""Files, limits, pictures, the report, the command and the MCP server."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys

import numpy as np
import pytest
from art import MID, OUTLINE, body, canvas, noisy, rect, save
from PIL import Image

from blondie_pixelcheck import load
from blondie_pixelcheck.check import run_check
from blondie_pixelcheck.cli import main
from blondie_pixelcheck.load import Unreadable
from blondie_pixelcheck.picture import MARK, marked_pictures
from blondie_pixelcheck.report import CUT, MAX_CHARS, text_report


def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def run(*args) -> int:
    with pytest.raises(SystemExit) as exit_:
        main([str(a) for a in args])
    return exit_.value.code


def test_damaged_file_among_good_ones_and_non_ascii_names(tmp_path):
    save(tmp_path, "héros 勇者.png", body())
    (tmp_path / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    result = run_check(tmp_path)
    assert result.checked == 1
    broken = [f for f in result.findings if f.file == "broken.png"]
    assert [(f.level, f.id) for f in broken] == [("SKIP", "load")]
    assert "héros 勇者.png" in text_report(result)


def test_empty_folder_and_missing_path_exit_2(tmp_path, capsys):
    assert run("check", tmp_path) == 2
    assert run("check", tmp_path / "nope.png") == 2
    assert "no images" in capsys.readouterr().err


def test_only_damaged_files_cannot_run(tmp_path):
    (tmp_path / "broken.png").write_bytes(b"junk")
    assert run("check", tmp_path) == 2


def test_pixel_limit(tmp_path, monkeypatch):
    save(tmp_path, "big.png", body())
    save(tmp_path, "small.png", canvas(8, 8, MID))
    monkeypatch.setattr(load, "MAX_PIXELS", 100)
    result = run_check(tmp_path)
    assert any(f.level == "SKIP" and "over 100 pixels" in f.text for f in result.findings)


def test_bad_arguments(tmp_path):
    path = save(tmp_path, "a.png", body())
    for options in ({"frame": "64"}, {"frame": "0x0"}, {"style": "soft"},
                    {"palette": tmp_path / "none.hex"}):
        with pytest.raises(Unreadable):
            run_check(path, **options)


def test_exit_codes_and_sources_unchanged(tmp_path, capsys):
    source = tmp_path / "art"
    save(source, "good.png", body())
    before = digest(source)
    out = tmp_path / "out"
    assert run("check", source, "--style", "flat", "--out", out) == 0
    save(source, "off.png", noisy())
    before = digest(source)
    palette = tmp_path / "p.hex"
    palette.write_text("000000\n")
    assert run("check", source, "--style", "flat", "--palette", palette, "--out", out) == 1
    assert run("view", source, "--out", out) == 0
    assert digest(source) == before
    assert list(out.glob("pixelcheck-*.png"))
    assert "picture: " in capsys.readouterr().out


def test_out_inside_the_checked_folder_is_refused(tmp_path):
    save(tmp_path, "n.png", noisy())
    assert run("check", tmp_path, "--style", "flat", "--out", tmp_path / "out") == 2
    assert not (tmp_path / "out").exists()


def test_json_report(tmp_path, capsys):
    path = save(tmp_path / "art", "n.png", noisy())
    assert run("check", path, "--style", "flat", "--json", "--out", tmp_path / "o") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["images"] == 1 and data["pictures"]
    assert any(f["check"] == "soft-shading" and f["level"] == "WARN" for f in data["findings"])


def test_report_cap_keeps_the_worst(tmp_path):
    for i in range(60):
        save(tmp_path, f"noisy_{i:02}.png", noisy(seed=i))
    text = text_report(run_check(tmp_path, style="flat"))
    assert len(text) <= MAX_CHARS and text.endswith(CUT)
    assert text.splitlines()[1].startswith("WARN")


def test_marks_show_on_a_dark_sprite_and_stay_off_the_spot(tmp_path):
    image = canvas()
    rect(image, 10, 10, 30, 30, (8, 8, 10, 255))
    image[50, 50] = (10, 10, 12, 255)
    result = run_check(save(tmp_path, "dark.png", image))
    pictures = dict(marked_pictures(result, None, 8))
    loose = next(img for name, img in pictures.items() if "loose-pixels" in name)
    pixels = np.array(loose.convert("RGBA"))
    marked = np.all(pixels == MARK, axis=-1)
    assert marked.any()
    assert max(loose.size) <= 1600
    ys, xs = np.nonzero(marked)
    inside = pixels[(ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2]
    assert tuple(inside[:3]) == (10, 10, 12)


def test_huge_sheet_picture_is_cropped_not_shrunk(tmp_path):
    sheet = canvas(2048, 64)
    for i in range(32):
        rect(sheet, i * 64 + 10, 10, 20, 40, OUTLINE)
        sheet[5, i * 64 + 50] = MID
    result = run_check(save(tmp_path, "wide.png", sheet))
    for _, picture in marked_pictures(result, None, 3):
        assert max(picture.size) <= 1600


def test_animated_gif_frames_are_sprites(tmp_path):
    frames = [Image.fromarray(body(x=10 + i), "RGBA") for i in range(3)]
    path = tmp_path / "a.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], disposal=2)
    result = run_check(path)
    assert any("3 animation frames" in n for n in result.notes)


def test_mcp_round_trip(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    path = save(tmp_path, "n.png", noisy())
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "blondie_pixelcheck", "mcp"], env=dict(os.environ)
    )

    async def talk():
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                checked = await session.call_tool(
                    "check_sprites", {"path": str(path), "style": "flat"})
                viewed = await session.call_tool("view_sprites", {"path": str(path)})
                bad = await session.call_tool("check_sprites", {"path": str(tmp_path / "no.png")})
                return tools, checked, viewed, bad

    tools, checked, viewed, bad = asyncio.run(asyncio.wait_for(talk(), 60))
    assert sorted(t.name for t in tools.tools) == ["check_sprites", "view_sprites"]
    assert not checked.is_error and "soft-shading" in checked.content[0].text
    images = [c for c in checked.content if c.type == "image"]
    assert 1 <= len(images) <= 3 and images[0].mime_type == "image/png"
    assert viewed.content[1].type == "image"
    assert bad.is_error and "no such file" in bad.content[0].text
