"""Open images and find the sprites in them."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .label import label

EXTENSIONS = (".png", ".gif", ".webp", ".bmp")
MAX_PIXELS = 64_000_000
MAX_FILES = 2000
MAX_FRAMES = 4096
LINK_TAGS = (0xA0000003, 0xA000000C)  # Windows junction and symlink
BORDER_SHARE = 0.98  # of the border in one colour before it can be a backdrop
BACKDROP_SHARE = 0.25  # of the image that the backdrop must cover
OBJECT_PIXELS = 64  # art this big is an object, smaller is detail
OBJECT_SHARE = 0.8  # of the art that must be objects

# Pillow's own size warning needs a warnings filter, which is not safe to swap in threads.
# MAX_PIXELS is checked from the header before anything is decoded.
Image.MAX_IMAGE_PIXELS = None


class Unreadable(Exception):
    """A file that cannot be checked; the message is the reason."""


@dataclass
class Sprite:
    index: int
    x: int
    y: int
    rgba: np.ndarray  # the crop, (h, w, 4); at true size when the image was enlarged
    scale: int = 1  # source pixels per pixel of rgba
    dx: int = 0  # where the pixel grid starts inside the crop
    dy: int = 0

    @property
    def solid(self) -> np.ndarray:
        return self.rgba[..., 3] > 0

    def spot(self, x: int, y: int, w: int = 1, h: int = 1) -> tuple[int, int, int, int, int]:
        """A place in this sprite as (sprite index, source x, source y, width, height)."""
        k = self.scale
        return (self.index, self.x + self.dx + int(x) * k, self.y + self.dy + int(y) * k,
                int(w) * k, int(h) * k)


@dataclass
class Art:
    path: Path
    name: str
    pages: list[np.ndarray]  # one (h, w, 4) array per animation frame
    sprites: list[Sprite] = field(default_factory=list)
    layout: str = ""  # how the sprites were found
    background: str = ""  # note about a background colour that was assumed
    opaque: bool = False  # no background could be told apart from the art
    grid: tuple[int, int] | None = None

    @property
    def has_solid(self) -> bool:
        return any((s.rgba[..., 3] == 255).any() for s in self.sprites)

    def semi_note(self) -> str:
        """What the checks of solid pixels left out, to add to their text."""
        count = sum(
            int(((s.rgba[..., 3] > 0) & (s.rgba[..., 3] < 255)).sum()) * s.scale**2
            for s in self.sprites
        )
        return f"; {count} half-transparent pixel(s) not measured" if count else ""

    @property
    def size(self) -> tuple[int, int]:
        return self.pages[0].shape[1], self.pages[0].shape[0]

    def page_of(self, sprite_index: int) -> np.ndarray:
        return self.pages[sprite_index] if len(self.pages) > 1 else self.pages[0]


def is_folder_link(path: str) -> bool:
    """A symlink or a Windows junction: following one can loop or leave the folder."""
    info = os.lstat(path)
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) in LINK_TAGS


def collect(target: Path) -> tuple[list[Path], list[str]]:
    """Every image under the target, and why any part of it was left out."""
    if target.is_file():
        return [target], []
    if not target.is_dir():
        raise Unreadable(f"no such file or folder: {target}")
    found, problems = [], []

    def unreadable(error: OSError) -> None:
        problems.append(f"SKIP a folder that cannot be read: {error.filename}")

    for root, folders, files in os.walk(target, onerror=unreadable):
        keep = []
        for name in folders:
            if is_folder_link(os.path.join(root, name)):
                problems.append(f"SKIP folder link, not followed: {Path(root, name)}")
            else:
                keep.append(name)
        folders[:] = keep
        found += [Path(root, n) for n in files if n.lower().endswith(EXTENSIONS)]
    return sorted(found), problems


def _rgba(image: Image.Image) -> np.ndarray:
    if not image.mode.startswith("I"):
        return np.array(image.convert("RGBA"))
    # 16-bit greyscale: convert() would clip everything above 255 to white.
    deep = np.array(image).astype(np.int64).clip(0, 65535)
    grey = ((deep + 128) // 257).astype(np.uint8)
    out = np.dstack([grey, grey, grey, np.full_like(grey, 255)])
    clear = image.info.get("transparency")
    if isinstance(clear, int):
        out[deep == clear, 3] = 0
    return out


def _read_pages(path: Path) -> list[np.ndarray]:
    try:
        with Image.open(path) as image:
            frames = getattr(image, "n_frames", 1)
            if frames > MAX_FRAMES:
                raise Unreadable(f"{frames} frames is over the limit of {MAX_FRAMES:,} frames")
            if image.width * image.height * frames > MAX_PIXELS:
                raise Unreadable(
                    f"{image.width}x{image.height} with {frames} frame(s) is over "
                    f"{MAX_PIXELS:,} pixels"
                )
            pages = []
            for index in range(frames):
                if frames > 1:
                    image.seek(index)
                # EXIF orientation is left alone on purpose: game engines ignore it too.
                pages.append(_rgba(image))
            return pages
    except Unreadable:
        raise
    except Exception as exc:  # Pillow raises many types for damaged files
        raise Unreadable(f"cannot read the image ({type(exc).__name__})") from exc


def _backdrop(page: np.ndarray, color: np.ndarray) -> np.ndarray | None:
    """The pixels of this colour that reach the border, if they look like a backdrop."""
    same = (page[..., :3] == color).all(axis=-1)
    labels, count = label(np.where(same, 0, -1), diagonal=False)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    reach = np.zeros(count + 1, bool)
    reach[edge] = True  # -1, the art, lands on the spare last entry
    reach[count] = False
    outside = reach[labels]
    if outside.all() or outside.mean() < BACKDROP_SHARE:
        return None
    # A tile is one base colour strewn with small details; a backdrop surrounds solid objects.
    art, parts = label(np.where(outside, -1, 0))
    sizes = np.bincount(art[art >= 0], minlength=parts)
    if sizes[sizes >= OBJECT_PIXELS].sum() < OBJECT_SHARE * sizes.sum():
        return None
    return outside


def _strip_background(art: Art) -> None:
    """With no transparency anywhere, remove a backdrop colour that surrounds the art."""
    if any((page[..., 3] < 255).any() for page in art.pages):
        return
    page = art.pages[0]
    border = np.concatenate([page[0], page[-1], page[1:-1, 0], page[1:-1, -1]])
    colors, counts = np.unique(border[:, :3], axis=0, return_counts=True)
    best = int(counts.argmax())
    color = colors[best]
    if counts[best] < BORDER_SHARE * counts.sum() or _backdrop(page, color) is None:
        art.opaque = True
        art.background = "no transparency and no clear backdrop: whole image treated as art"
        return
    for page in art.pages:
        outside = _backdrop(page, color)
        if outside is not None:
            page[outside, 3] = 0
    art.background = (
        "no transparency: the #%02x%02x%02x connected to the border is taken as backdrop"
        % tuple(color)
    )


def _spans(filled: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True in a 1-D mask as (start, end)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], filled.view(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _merge_scraps(cells: list[list[int]], solid: np.ndarray) -> list[list[int]]:
    """Join small pieces (sparks, dust) to the nearest big cell in the same row."""
    if len(cells) < 2:
        return cells
    weight = [int(solid[y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in cells]
    typical = max(weight)
    big = [c for c, w in zip(cells, weight) if w >= typical * 0.15]
    for cell, w in zip(cells, weight):
        if w >= typical * 0.15:
            continue
        near = min(big, key=lambda b: max(0, b[0] - cell[2], cell[0] - b[2]))
        near[0], near[1] = min(near[0], cell[0]), min(near[1], cell[1])
        near[2], near[3] = max(near[2], cell[2]), max(near[3], cell[3])
    return big


def _gutter_cells(solid: np.ndarray) -> list[list[int]]:
    cells: list[list[int]] = []
    for y0, y1 in _spans(solid.any(axis=1)):
        band = solid[y0:y1]
        row = []
        for x0, x1 in _spans(band.any(axis=0)):
            ys = np.flatnonzero(band[:, x0:x1].any(axis=1))
            row.append([x0, y0 + int(ys[0]), x1, y0 + int(ys[-1]) + 1])
        cells.extend(_merge_scraps(row, solid))
        if len(cells) > 4 * MAX_FRAMES:
            return cells
    return _merge_bands(cells, solid)


def _merge_bands(cells: list[list[int]], solid: np.ndarray) -> list[list[int]]:
    """Join a whole row of scraps (a dotted trail above a sprite) to the row next to it."""
    if len(cells) < 2:
        return cells
    weight = [int(solid[y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in cells]
    limit = float(np.median(sorted(weight)[len(weight) // 2 :])) * 0.05
    big = [c for c, w in zip(cells, weight) if w >= limit]
    for cell, w in zip(cells, weight):
        if w < limit:
            near = min(
                big,
                key=lambda b: max(0, b[0] - cell[2], cell[0] - b[2])
                + max(0, b[1] - cell[3], cell[1] - b[3]),
            )
            near[0], near[1] = min(near[0], cell[0]), min(near[1], cell[1])
            near[2], near[3] = max(near[2], cell[2]), max(near[3], cell[3])
    return big


def _find_sprites(art: Art, frame: tuple[int, int] | None) -> None:
    page = art.pages[0]
    height, width = page.shape[:2]
    if len(art.pages) > 1:
        art.layout = f"{len(art.pages)} animation frames"
        art.sprites = [Sprite(i, 0, 0, p) for i, p in enumerate(art.pages)]
        return
    if frame:
        fw, fh = frame
        art.grid = frame
        count = -(-width // fw) * -(-height // fh)
        if count > MAX_FRAMES:
            raise Unreadable(f"{count:,} frames of {fw}x{fh} is over the limit of 4,096 frames")
        cells = [
            [x, y, min(x + fw, width), min(y + fh, height)]
            for y in range(0, height, fh)
            for x in range(0, width, fw)
        ]
        art.layout = f"{len(cells)} frames of {fw}x{fh} (--frame)"
    else:
        solid = page[..., 3] > 0
        cells = [] if art.opaque else _gutter_cells(solid)
        if len(cells) > MAX_FRAMES:
            cells = [[0, 0, width, height]]
            art.layout = "over 4,096 separate pieces, too many to be sprites: treated as one image"
        elif len(cells) > 1:
            art.layout = f"{len(cells)} sprites found by clear gutters"
        else:
            cells = [[0, 0, width, height]]
            art.layout = "no clear gutters: treated as one image"
    art.sprites = [
        Sprite(i, x0, y0, page[y0:y1, x0:x1]) for i, (x0, y0, x1, y1) in enumerate(cells)
    ]


def open_art(path: Path, name: str, frame: tuple[int, int] | None = None) -> Art:
    art = Art(path=path, name=name, pages=_read_pages(path))
    _strip_background(art)
    _find_sprites(art, frame)
    return art


def parse_frame(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise Unreadable(f"--frame takes WxH (for example 64x64), not {text!r}") from None
    if width < 1 or height < 1:
        raise Unreadable("--frame sizes must be at least 1")
    return width, height
