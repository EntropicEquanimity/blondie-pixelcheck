"""Many tiny pieces must not eat memory; every suspect is reported; the worst spot is marked."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
from art import DARK, LIGHT, MID, body, canvas, disk, enlarge, paste, rect, save

# Runs in its own process, which quits if it passes 1.5 GB: a bad change must not freeze the PC.
CHILD = """
    import os, sys, threading, time

    def resident():
        if os.name != "nt":
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in ("peak", "now", "a", "b", "c", "d", "e", "f")
            ]

        kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        found = Counters()
        found.cb = ctypes.sizeof(found)
        psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(found), found.cb)
        return found.peak

    def watch():
        while True:
            if resident() > 1_500_000_000:
                print("over 1.5 GB", flush=True)
                os._exit(3)
            time.sleep(0.02)

    from blondie_pixelcheck.check import run_check

    before = resident()
    threading.Thread(target=watch, daemon=True).start()
    started = time.time()
    found = run_check(sys.argv[1]).findings
    print(resident() - before, time.time() - started)
    print(next(f.text for f in found if f.id == "floating-parts"))
"""


def pieces(size: int) -> np.ndarray:
    """4x4 squares and 2 px slivers on every 5th pixel: thousands of bodies and of parts."""
    image = canvas(size, size)
    for y in range(0, size - 4, 5):
        for x in range(0, size - 4, 5):
            if (x // 5 + y // 5) % 2:
                rect(image, x, y, 4, 4, MID)
            else:
                rect(image, x, y, 2, 1, DARK)
    image[0:4, :] = MID  # joins the top, so no gutter split can take the pieces apart
    return image


def test_thousands_of_tiny_pieces_stay_small_and_quick(tmp_path):
    path = save(tmp_path, "p.png", pieces(1152))
    source = Path(__file__).parents[1] / "src"
    child = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(CHILD), str(path)],
        capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(source)},
    )
    assert child.returncode == 0, child.stdout + child.stderr
    numbers, text = child.stdout.strip().split("\n", 1)
    extra, seconds = (float(v) for v in numbers.split())
    assert extra < 500e6 and seconds < 20, (extra, seconds)
    assert "biggest pieces were compared" in text, text


def test_every_suspect_sprite_is_reported(tmp_path, check):
    sheet = canvas(300, 80, (0, 0, 0, 0))
    for i, k in enumerate((2, 2, 3)):
        sprite = disk(34)
        for n in range(40):
            sprite[20 + (n * 7) % 31, 20 + (n * 13) % 29] = LIGHT
        paste(sprite, enlarge(disk(8 if k == 3 else 12), k), 8, 8)
        paste(sheet, sprite, 4 + i * 90, 4)
    finding = check(save(tmp_path, "s.png", sheet))["pixel-size"]
    assert finding.level == "WARN" and "3 sprite(s)" in finding.text, finding.text
    assert "2x" in finding.text and "3x" in finding.text
    assert {spot[0] for spot in finding.spots} == {0, 1, 2}, finding.spots


def test_ok_says_a_small_scaled_part_would_be_missed(tmp_path, check):
    finding = check(save(tmp_path, "a.png", paste(canvas(96, 80), disk(34), 4, 4)))["pixel-size"]
    assert finding.level == "ok" and "small scaled part would not be noticed" in finding.text


def test_the_widest_spread_sprite_is_marked_first(tmp_path, check):
    sheet = canvas(300, 100)
    noisy_patch = body()
    rng = np.random.default_rng(0)
    for y in range(13, 52):
        for x in range(17, 46):
            if rng.random() < 0.3:
                noisy_patch[y, x] = (146, 94, 205, 255)
    paste(sheet, noisy_patch, 0, 0)
    ramp = canvas(64, 64)
    ramp[..., 3] = 255
    ramp[..., :3] = (np.arange(64) * 3 + 30).astype(np.uint8)[:, None, None]
    paste(sheet, ramp, 150, 4)
    finding = check(save(tmp_path, "w.png", sheet), style="flat")["soft-shading"]
    assert finding.level == "WARN"
    assert finding.spots[0][1:] == (150, 4, 64, 64), finding.spots
    assert "(150,4)" in finding.text


