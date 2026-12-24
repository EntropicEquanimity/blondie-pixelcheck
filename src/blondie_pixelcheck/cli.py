"""The blondie-pixelcheck command: check, view, mcp."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from . import __version__
from .check import STYLES, as_path, list_images, reason, run_check
from .load import Unreadable, open_art, parse_frame
from .picture import contact_sheet, marked_pictures
from .report import json_report, text_report

CLI_PICTURES = 8


def view(target, frame: str | None = None, zoom: int | None = None):
    """(picture, note) for a file or folder; damaged images are named in the note."""
    images, notes = list_images(Path(target))
    size = parse_frame(frame)
    if zoom is not None and not 1 <= zoom <= 32:
        raise Unreadable("zoom must be from 1 to 32")
    arts, pixels = [], 0
    for name, path in images:
        try:
            art = open_art(path, name, size)
        except Exception as exc:  # one bad file must not lose the rest
            notes.append(f"{name}: {reason(exc)}")
            continue
        arts.append(art)
        pixels += art.size[0] * art.size[1] * len(art.pages)
        if pixels > 16_000_000:
            notes.append("stopped after 16 million pixels: view fewer files")
            break
    if not arts:
        raise Unreadable("nothing could be opened. " + "; ".join(notes[:3]))
    sheet, note = contact_sheet(arts, zoom)
    layouts = [f"{a.name}: {a.layout}" for a in arts[:10]]
    return sheet, "\n".join([note, *layouts, *notes])


def output_folder(out: str | None, target: Path) -> Path | None:
    """The folder asked for, refused if it is in the source's own folder; None for a temp one."""
    if out is None:
        return None
    folder = as_path(out, "--out folder").resolve()
    source = target.resolve() if target.is_dir() else target.resolve().parent
    if folder.is_relative_to(source):
        raise Unreadable("--out must be outside the folder the source images are in")
    return folder


def _save(picture, folder: Path | None, name: str) -> str:
    """Save under a free name: nothing already there is ever overwritten."""
    if folder is None:
        folder = Path(tempfile.mkdtemp(prefix="pixelcheck-"))
    folder.mkdir(parents=True, exist_ok=True)
    stem, suffix = Path(name).stem, Path(name).suffix
    for number in range(1, 10_000):
        path = folder / (name if number == 1 else f"{stem}-{number}{suffix}")
        try:
            with path.open("xb") as file:
                picture.save(file, "PNG")
        except FileExistsError:
            continue
        return str(path)
    raise Unreadable(f"no free name for {name} in {folder}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blondie-pixelcheck", description="Find what looks wrong in pixel art."
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="report faults and save marked pictures")
    view_ = sub.add_parser("view", help="save an enlarged contact sheet, no judgement")
    for p in (check, view_):
        p.add_argument("target", help="an image or a folder")
        p.add_argument("--frame", help="frame size WxH, for a sprite sheet")
        p.add_argument("--out", help="folder for pictures (default: a new temp folder)")
    check.add_argument("--palette", help=".hex, .gpl, .pal or .png palette")
    check.add_argument("--style", choices=STYLES, default="any")
    check.add_argument("--json", action="store_true", help="print the report as JSON")
    view_.add_argument("--zoom", type=int, help="enlargement (default: as big as fits)")
    sub.add_parser("mcp", help="run the MCP server on stdio")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "mcp":
        from .server import serve

        serve()
        return
    # Redirected output on Windows defaults to a legacy code page that cannot hold most names.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        target = as_path(args.target)
        out = output_folder(args.out, target)
        if args.command == "view":
            picture, note = view(target, args.frame, args.zoom)
            print(note)
            print("picture: " + _save(picture, out, "pixelcheck-view.png"))
            raise SystemExit(0)
        result = run_check(target, args.frame, args.palette, args.style)
        pictures = marked_pictures(result, args.frame, CLI_PICTURES)
        if pictures and out is None:
            out = Path(tempfile.mkdtemp(prefix="pixelcheck-"))
        saved = [_save(img, out, name) for name, img in pictures]
        if args.json:
            print(json_report(result, saved))
        else:
            print(text_report(result))
            for path in saved:
                print("picture: " + path)
    except (Unreadable, OSError) as exc:
        print(f"blondie-pixelcheck: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    raise SystemExit(1 if result.failed else 0)
