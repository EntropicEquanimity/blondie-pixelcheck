"""Pictures, where they are written, and which paths are accepted."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from art import MID, body, canvas, noisy, save

from blondie_pixelcheck.check import Result, run_check
from blondie_pixelcheck.cli import main
from blondie_pixelcheck.finding import WARN, Finding
from blondie_pixelcheck.load import Unreadable
from blondie_pixelcheck.picture import MARK, marked_pictures
from blondie_pixelcheck.server import create_server


def run(*args) -> int:
    with pytest.raises(SystemExit) as exit_:
        main([str(a) for a in args])
    return exit_.value.code


def test_a_spot_bigger_than_the_picture_is_still_marked(tmp_path):
    path = save(tmp_path, "big.png", canvas(1800, 1800, MID))
    finding = Finding(WARN, "x", "t", [(0, 100, 100, 1600, 1600)], file="big.png")
    result = Result(tmp_path, [finding], paths={"big.png": path})
    ((_, picture),) = marked_pictures(result, None, 1)
    assert (np.array(picture.convert("RGBA")) == MARK).all(axis=-1).sum() > 200
    assert max(picture.size) <= 1600


def test_files_already_in_out_are_kept(tmp_path, capsys):
    path = save(tmp_path / "art", "n.png", body())
    out = tmp_path / "out"
    out.mkdir()
    (out / "pixelcheck-view.png").write_bytes(b"mine")
    assert run("view", path, "--out", out) == 0
    assert (out / "pixelcheck-view.png").read_bytes() == b"mine"
    assert (out / "pixelcheck-view-2.png").exists()


@pytest.mark.parametrize("inside", ["", "sub"])
def test_out_in_the_source_folder_is_refused_for_one_file(tmp_path, inside):
    path = save(tmp_path, "n.png", noisy())
    assert run("check", path, "--style", "flat", "--out", tmp_path / inside) == 2
    assert [p.name for p in tmp_path.rglob("*")] == ["n.png"]


def test_empty_paths_are_refused(tmp_path, monkeypatch):
    path = save(tmp_path, "n.png", body())
    monkeypatch.chdir(tmp_path)
    assert run("check", "") == 2
    assert run("view", "") == 2
    assert run("check", path, "--out", "") == 2
    for options in ({"target": ""}, {"target": path, "palette": ""}):
        with pytest.raises(Unreadable, match="empty"):
            run_check(**options)


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("check_sprites", {"path": "n.png"}),
        ("view_sprites", {"path": "n.png"}),
        ("check_sprites", {"path": "ABSOLUTE", "palette": "p.hex"}),
        ("check_sprites", {"path": ""}),
    ],
)
def test_server_refuses_relative_and_empty_paths(tmp_path, monkeypatch, tool, arguments):
    path = save(tmp_path, "n.png", body())
    (tmp_path / "p.hex").write_text("000000\n")
    monkeypatch.chdir(tmp_path)
    arguments = {k: str(path) if v == "ABSOLUTE" else v for k, v in arguments.items()}
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="absolute|empty"):
        asyncio.run(create_server().call_tool(tool, arguments))


