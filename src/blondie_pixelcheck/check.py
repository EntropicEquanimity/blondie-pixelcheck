"""Run every check on a file or a folder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .alpha import check_alpha
from .finding import FAIL, SKIP, Finding
from .frames import check_frames
from .load import MAX_FILES, Art, Unreadable, collect, open_art, parse_frame
from .palette import check_palette, load_palette
from .pixelsize import check_pixel_size
from .sets import check_set, summarise
from .shapes import check_floating_parts, check_loose_pixels
from .tones import check_colours, check_soft_shading

STYLES = ("any", "flat")


@dataclass
class Result:
    target: Path
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # how each image was read
    paths: dict[str, Path] = field(default_factory=dict)  # readable images by name
    checked: int = 0

    @property
    def failed(self) -> bool:
        return any(f.level == FAIL for f in self.findings)


def as_path(value, what: str = "path") -> Path:
    """A path the caller really named: an empty one would mean the current folder."""
    if str(value) == "":
        raise Unreadable(f"the {what} is empty")
    return Path(value)


def reason(exc: Exception) -> str:
    if isinstance(exc, Unreadable):
        return str(exc)
    return f"could not be checked ({type(exc).__name__}: {exc})"


def list_images(target: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """(name, path) for every image under the target, and why any were left out."""
    paths, notes = collect(target)
    if not paths:
        raise Unreadable(f"no images ({', '.join(('png', 'gif', 'webp', 'bmp'))}) in {target}")
    if len(paths) > MAX_FILES:
        notes.append(f"SKIP {len(paths) - MAX_FILES} images over the {MAX_FILES} limit")
        paths = paths[:MAX_FILES]
    base = target if target.is_dir() else target.parent
    return [(p.relative_to(base).as_posix(), p) for p in paths], notes


def check_image(art: Art, style: str, palette) -> list[Finding]:
    size_finding = check_pixel_size(art)
    findings = [size_finding, check_alpha(art)]
    findings += [check_loose_pixels(art), check_floating_parts(art)]
    if style == "flat":
        findings.append(check_soft_shading(art))
    else:
        findings.append(Finding(SKIP, "soft-shading", "style is 'any'; pass --style flat"))
    findings.append(check_colours(art))
    if palette is not None:
        findings.append(check_palette(art, palette))
    else:
        findings.append(Finding(SKIP, "palette", "no palette given"))
    findings += check_frames(art)
    for finding in findings:
        finding.file = art.name
    return findings


def run_check(target, frame: str | None = None, palette=None, style: str = "any") -> Result:
    """Check a file or folder. Raises Unreadable when nothing could be checked."""
    target = as_path(target)
    if style not in STYLES:
        raise Unreadable(f"style must be one of {', '.join(STYLES)}")
    size = parse_frame(frame)
    colours = None if palette is None else load_palette(as_path(palette, "palette"))
    images, notes = list_images(target)
    result = Result(target, notes=notes)
    summaries = []
    for name, path in images:
        try:
            art = open_art(path, name, size)
            findings = check_image(art, style, colours)
            summary = summarise(art)
        except Exception as exc:  # one bad file must not lose the rest
            result.findings.append(Finding(SKIP, "load", reason(exc), file=name))
            continue
        result.checked += 1
        result.paths[name] = path
        note = f"{name}: {art.size[0]}x{art.size[1]}, {art.layout}"
        result.notes.append(note + (f"; {art.background}" if art.background else ""))
        result.findings += findings
        summaries.append(summary)
    if not result.checked:
        reasons = "; ".join(f"{f.file}: {f.text}" for f in result.findings[:3])
        raise Unreadable(f"nothing could be checked. {reasons}")
    if target.is_dir():
        result.findings += check_set(summaries)
    return result
