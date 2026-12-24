"""One thing a check says about one image."""

from __future__ import annotations

from dataclasses import dataclass, field

FAIL, WARN, SKIP, OK = "FAIL", "WARN", "SKIP", "ok"
ORDER = {FAIL: 0, WARN: 1, SKIP: 2, OK: 3}

Spot = tuple[int, int, int, int, int]  # frame, x, y, width, height (source pixels)


@dataclass
class Finding:
    level: str
    id: str
    text: str
    spots: list[Spot] = field(default_factory=list)
    file: str = ""
