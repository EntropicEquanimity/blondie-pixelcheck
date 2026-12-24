"""Sheet and frame faults."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .finding import FAIL, OK, SKIP, WARN, Finding
from .load import Art
from .shapes import labelled

GROUND_JUMP = 2  # source pixels


def _grounds(art: Art) -> dict[int, int]:
    """Lowest row of each sprite's biggest solid area, in source pixels from the frame top."""
    out = {}
    for sprite, labels, count in labelled(art):
        if not count:
            continue
        largest = np.bincount(labels[labels >= 0], minlength=count).argmax()
        lowest = int(np.flatnonzero((labels == largest).any(axis=1))[-1])
        out[sprite.index] = sprite.dy + (lowest + 1) * sprite.scale
    return out


def check_frames(art: Art) -> list[Finding]:
    animated = len(art.pages) > 1
    if not art.grid and not animated:
        return [Finding(SKIP, "frames", "no --frame given, so frame faults were not checked")]
    findings = []
    width, height = art.size
    if art.grid:
        fw, fh = art.grid
        if width % fw or height % fh:
            findings.append(Finding(
                FAIL, "frames",
                f"the {width}x{height} sheet does not divide into {fw}x{fh} frames "
                f"({width % fw}px left over across, {height % fh}px down)",
                [(len(art.sprites) - 1, width - (width % fw), 0, width % fw, height)]
                if width % fw else [(len(art.sprites) - 1, 0, height - height % fh, width, height % fh)],
            ))
    if art.opaque:
        findings.append(Finding(
            SKIP, "frames",
            "no transparency or clear backdrop, so empty frames, cut edges and the ground line "
            "were not checked",
        ))
        if len(findings) == 1 and art.grid:
            findings.append(Finding(
                OK, "frames", f"the sheet divides into {len(art.sprites)} frames of {fw}x{fh}"
            ))
        return findings
    empty = [s for s in art.sprites if not s.solid.any()]
    if empty:
        findings.append(Finding(
            WARN, "frames",
            f"{len(empty)} empty frame(s): " + ", ".join(str(s.index) for s in empty[:20]),
            [s.spot(0, 0, s.rgba.shape[1], s.rgba.shape[0]) for s in empty[:8]],
        ))
    filled = [s for s in art.sprites if s.solid.any()]
    columns = 1 if animated or not art.grid else max(1, -(-width // art.grid[0]))
    rows: dict[int, list] = {}
    for s in filled:
        rows.setdefault(0 if animated else s.index // columns, []).append(s)

    cut, jumps, unmeasured = [], [], 0
    grounds = _grounds(art)
    for row in rows.values():
        ground = {s.index: grounds[s.index] for s in row}
        usual = Counter(ground.values()).most_common(1)[0][0]
        if len(row) < 3:
            unmeasured += 1
        else:
            jumps += [(s, ground[s.index] - usual) for s in row
                      if abs(ground[s.index] - usual) >= GROUND_JUMP]
        for s in row:
            solid = s.solid
            # Standing on the bottom edge is normal; touching another side, or a bottom
            # edge the rest of the row does not reach, is not.
            low = solid[-1].any() and usual != solid.shape[0] * s.scale + s.dy
            if solid[0].any() or solid[:, 0].any() or solid[:, -1].any() or low:
                cut.append(s)
    if cut:
        findings.append(Finding(
            WARN, "frames",
            f"art touches a frame edge and may be cut, in frame(s) "
            + ", ".join(str(s.index) for s in cut[:20]),
            [s.spot(0, 0, s.rgba.shape[1], s.rgba.shape[0]) for s in cut[:8]],
        ))
    if jumps:
        findings.append(Finding(
            WARN, "frames",
            "the ground line jumps (a hop is fine, a slip is not): "
            + ", ".join(f"frame {s.index} by {d:+d}px" for s, d in jumps[:12]),
            [s.spot(0, 0, s.rgba.shape[1], s.rgba.shape[0]) for s, _ in jumps[:8]],
        ))
    ground_note = ""
    if unmeasured:
        ground_note = (
            f"ground line not checked in {unmeasured} of {len(rows)} row(s): "
            "it needs 3 filled frames in a row"
        )
    if not findings:
        what = f"{len(art.sprites)} frames: none empty, no art on a cut edge"
        what += f"; {ground_note}" if ground_note else "; ground line steady"
        return [Finding(OK, "frames", what)]
    if ground_note:
        findings.append(Finding(SKIP, "frames", ground_note))
    return findings
