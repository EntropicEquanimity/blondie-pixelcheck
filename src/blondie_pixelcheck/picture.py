"""Sharp, enlarged, marked pictures. Sources are only ever read."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .check import Result
from .finding import FAIL, WARN
from .load import Art, open_art, parse_frame
from .report import ordered

MAX_SIDE = 1600
MARK = (255, 40, 220, 255)
EDGE = (0, 0, 0, 255)
CHECKER = ((112, 112, 112), (152, 152, 152))
PAGE = (48, 48, 48, 255)
LABEL = 14  # pixel height of a caption strip
GAP = 6
MAX_PANELS = 6


def _backed(rgba: np.ndarray, zoom: int) -> Image.Image:
    """The pixels enlarged without smoothing, on a two-tone grey checker."""
    big = Image.fromarray(rgba, "RGBA").resize(
        (rgba.shape[1] * zoom, rgba.shape[0] * zoom), Image.Resampling.NEAREST
    )
    square = max(4, zoom)
    ys, xs = np.indices((big.height, big.width))
    odd = ((ys // square) + (xs // square)) % 2
    board = Image.fromarray(np.array(CHECKER, np.uint8)[odd], "RGB").convert("RGBA")
    board.alpha_composite(big)
    return board


def _mark(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    """A frame around a spot, one pixel clear of it: magenta with a black rim."""
    x0, y0, x1, y1 = box
    draw.rectangle((x0 - 4, y0 - 4, x1 + 3, y1 + 3), outline=EDGE, width=1)
    draw.rectangle((x0 - 3, y0 - 3, x1 + 2, y1 + 2), outline=MARK, width=2)


def _crop_box(art: Art, spot) -> tuple[int, int, int, int]:
    """A window of the source around a spot, with room to see its surroundings."""
    index, x, y, w, h = spot
    page = art.page_of(index)
    height, width = page.shape[:2]
    cw, ch = min(width, max(w + 24, 48)), min(height, max(h + 24, 48))
    x0 = min(max(0, x + w // 2 - cw // 2), width - cw)
    y0 = min(max(0, y + h // 2 - ch // 2), height - ch)
    return x0, y0, cw, ch


def _panel(art: Art, spot, spots, room: int) -> Image.Image:
    x0, y0, cw, ch = _crop_box(art, spot)
    zoom = max(1, min(16, room // max(cw, ch)))
    # A window wider than the room is cut down around the spot, never shrunk.
    if max(cw, ch) * zoom > room:
        nw, nh = min(cw, room), min(ch, room)
        x0, y0, cw, ch = x0 + (cw - nw) // 2, y0 + (ch - nh) // 2, nw, nh
    board = _backed(art.page_of(spot[0])[y0 : y0 + ch, x0 : x0 + cw], zoom)
    panel = Image.new("RGBA", (max(board.width + 8, 150), board.height + 8 + LABEL), PAGE)
    panel.paste(board, (4, LABEL + 4))
    draw = ImageDraw.Draw(panel)
    draw.text((4, 1), f"f{spot[0]} ({spot[1]},{spot[2]}) {zoom}x", fill=(255, 255, 255, 255))
    for other in spots:
        index, x, y, w, h = other
        if len(art.pages) > 1 and index != spot[0]:
            continue
        if x + w <= x0 or y + h <= y0 or x >= x0 + cw or y >= y0 + ch:
            continue
        # A spot reaching past the window is marked along the window's own edge, in the margin.
        left, top = max(x - x0, 0), max(y - y0, 0)
        right, bottom = min(x - x0 + w, cw), min(y - y0 + h, ch)
        _mark(draw, (4 + left * zoom, LABEL + 4 + top * zoom,
                     4 + right * zoom, LABEL + 4 + bottom * zoom))
    return panel


def _grid(panels: list[Image.Image], title: str) -> Image.Image:
    """Lay panels out left to right, wrapping at MAX_SIDE; drop what does not fit."""
    x, y, row, width = GAP, LABEL + GAP, 0, 0
    placed = []
    for panel in panels:
        if x + panel.width + GAP > MAX_SIDE and x > GAP:
            x, y, row = GAP, y + row + GAP, 0
        if y + panel.height + GAP > MAX_SIDE:
            break
        placed.append((panel, (x, y)))
        x += panel.width + GAP
        row = max(row, panel.height)
        width = max(width, x)
    width = min(MAX_SIDE, max(width, 8 + 6 * len(title)))
    sheet = Image.new("RGBA", (width, y + row + GAP), PAGE)
    for panel, at in placed:
        sheet.paste(panel, at)
    ImageDraw.Draw(sheet).text((GAP, 2), title, fill=(255, 255, 255, 255))
    return sheet


def marked_pictures(result: Result, frame: str | None, limit: int) -> list[tuple[str, Image.Image]]:
    """(file name, picture) for the worst findings that have somewhere to point."""
    chosen = [f for f in ordered(result) if f.level in (FAIL, WARN) and f.spots]
    pictures = []
    cache: dict[str, Art] = {}
    for number, finding in enumerate(chosen[:limit], 1):
        art = cache.get(finding.file)
        if art is None:
            art = cache[finding.file] = open_art(
                result.paths[finding.file], finding.file, parse_frame(frame)
            )
        spots = finding.spots
        room = 760 if len(spots) <= 2 else 500
        panels = [_panel(art, s, spots, room) for s in spots[:MAX_PANELS]]
        title = f"{finding.level} {finding.id} - {Path(finding.file).name}"
        title = title.encode("ascii", "replace").decode()
        safe = Path(finding.file).stem[:40]
        pictures.append((f"pixelcheck-{number}-{finding.id}-{safe}.png", _grid(panels, title)))
    return pictures


def contact_sheet(arts: list[Art], zoom: int | None = None) -> tuple[Image.Image, str]:
    """Every sprite enlarged and numbered; says what did not fit."""
    cells = [(a, s) for a in arts for s in a.sprites]
    if zoom is None:
        widest = max(max(s.rgba.shape[:2]) for _, s in cells)
        for candidate in range(12, 0, -1):
            area = sum(
                (s.rgba.shape[1] * candidate + 14) * (s.rgba.shape[0] * candidate + 26)
                for _, s in cells
            )
            if widest * candidate <= MAX_SIDE - 20 and area <= MAX_SIDE * MAX_SIDE * 0.75:
                zoom = candidate
                break
        else:
            zoom = 1
    panels, cut = [], 0
    for art, sprite in cells:
        limit = (MAX_SIDE - 40) // zoom
        crop = sprite.rgba[:limit, :limit]
        cut += crop.shape != sprite.rgba.shape
        board = _backed(crop, zoom)
        caption = f"{sprite.index}" if len(arts) == 1 else f"{Path(art.name).stem}:{sprite.index}"
        caption = caption.encode("ascii", "replace").decode()
        panel = Image.new(
            "RGBA", (max(board.width, 6 * len(caption) + 4), board.height + LABEL), PAGE
        )
        panel.paste(board, (0, LABEL))
        ImageDraw.Draw(panel).text((1, 1), caption, fill=(255, 255, 255, 255))
        panels.append(panel)
        if len(panels) >= 600:
            break
    sheet = _grid(panels, f"{zoom}x")
    shown = _count_fit(panels)
    note = f"{shown} of {len(cells)} sprites at {zoom}x"
    if cut:
        note += f"; {cut} too big for the picture, so only their top left is shown"
    if shown < len(cells):
        note += "; the rest did not fit: view fewer files or use a smaller --zoom"
    return sheet, note


def _count_fit(panels: list[Image.Image]) -> int:
    x, y, row, count = GAP, LABEL + GAP, 0, 0
    for panel in panels:
        if x + panel.width + GAP > MAX_SIDE and x > GAP:
            x, y, row = GAP, y + row + GAP, 0
        if y + panel.height + GAP > MAX_SIDE:
            break
        x += panel.width + GAP
        row = max(row, panel.height)
        count += 1
    return count
