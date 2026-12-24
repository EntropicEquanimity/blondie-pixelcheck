"""The text (or JSON) report: worst first, capped."""

from __future__ import annotations

import json
from collections import Counter

from .check import Result
from .finding import FAIL, OK, ORDER, SKIP, WARN

MAX_CHARS = 6000
CUT = "more_available: the report was cut; check fewer images at a time to see the rest"


def ordered(result: Result) -> list:
    return sorted(result.findings, key=lambda f: (ORDER[f.level], f.file, f.id))


def _place(finding, limit: int = 4) -> str:
    if not finding.spots:
        return ""
    shown = " ".join(f"f{f}({x},{y} {w}x{h})" for f, x, y, w, h in finding.spots[:limit])
    extra = len(finding.spots) - limit
    return f" at {shown}" + (f" +{extra} more" if extra > 0 else "")


def _lines(result: Result) -> list[str]:
    counts = Counter(f.level for f in result.findings)
    head = (f"pixelcheck: {result.checked} image(s); "
            f"{counts[FAIL]} FAIL, {counts[WARN]} WARN, {counts[SKIP]} SKIP")
    lines = [head]
    lines += [f"{f.level} {f.id} {f.file}: {f.text}{_place(f)}"
              for f in ordered(result) if f.level in (FAIL, WARN)]
    skipped: dict[tuple[str, str], list[str]] = {}
    for f in result.findings:
        if f.level == SKIP:
            skipped.setdefault((f.id, f.text), []).append(f.file)
    for (check, text), files in skipped.items():
        who = files[0] if len(files) == 1 else f"({len(files)} images)"
        lines.append(f"SKIP {check} {who}: {text}")
    passed = Counter(f.id for f in result.findings if f.level == OK)
    single = result.checked == 1
    for f in result.findings:
        if f.level == OK and (single or f.id == "set"):
            lines.append(f"ok {f.id}: {f.text}")
    if not single:
        rest = ", ".join(f"{k} ({n})" for k, n in passed.items() if k != "set")
        if rest:
            lines.append(f"ok: {rest}")
    lines += ["How the images were read:"] + result.notes
    return lines


def text_report(result: Result, max_chars: int = MAX_CHARS) -> str:
    lines = _lines(result)
    whole = "\n".join(lines)
    if len(whole) <= max_chars:
        return whole
    room = max_chars - len(CUT) - 1
    kept, used = [], 0
    for line in lines:
        if used + len(line) + 1 > room:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept + [CUT])


def json_report(result: Result, pictures: list[str], max_chars: int = MAX_CHARS) -> str:
    findings = [
        {"level": f.level, "check": f.id, "file": f.file, "text": f.text,
         "spots": [list(map(int, s)) for s in f.spots[:8]]}
        for f in ordered(result)
    ]
    data = {"images": result.checked, "findings": findings, "read_as": result.notes,
            "pictures": pictures}
    out = json.dumps(data, ensure_ascii=False)
    while len(out) > max_chars and (data["findings"] or data["read_as"]):
        data["more_available"] = True
        key = "read_as" if data["read_as"] else "findings"
        data[key] = data[key][: len(data[key]) * 3 // 4]
        out = json.dumps(data, ensure_ascii=False)
    return out
