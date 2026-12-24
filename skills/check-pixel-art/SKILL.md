---
name: check-pixel-art
description: Inspect pixel art for faults that are hard to see at normal size. Use after making or editing sprites, sheets or tiles, before calling pixel art finished, and when someone says art looks noisy, blurry, smooth, broken or "off".
---

# Check pixel art

Agents judge pixel art badly at normal size. Measure it, then look at the enlargement.

## Run it

With the MCP server: `check_sprites` with an absolute `path` (and absolute `palette`), and `view_sprites` to just look.
Without it:

```
uvx blondie-pixelcheck check <png|folder> [--frame 64x64] [--palette pal.hex] [--style flat] [--out DIR]
uvx blondie-pixelcheck view <png|folder> [--frame 64x64] [--zoom 8]
```

- Give `--frame` for a sprite sheet. Without it, sheet and ground-line faults are not checked.
- Give `--palette` when the project has one.
- Use `--style flat` only when the art is meant to have 2 to 3 flat tones per material.

Exit code 0: no FAIL. 1: at least one FAIL. 2: nothing could be checked.

## Then

1. Open every picture it returns and look. The report says where; you judge what.
2. Decide for each WARN whether it is intended. Sparks, dust and speed lines float on purpose;
   glows are half-transparent on purpose; an eye glint is a single pixel. Small sprites (under
   about 32 px) often draw `soft-shading` for ordinary 1 to 2 px detail.
3. Fix every FAIL and each WARN that is a real fault, in the source art. A `pixel-size` warning is a
   question: look at the marked part, and if you scaled it, redraw it at true size.
4. Run again. Say which warnings you left and why.

## What a pass does not prove

It says nothing about whether the art is good, readable, on model or well animated. `SKIP`
means not checked, and `ok` covers only what its text says was measured. Look at the art yourself
before calling it finished.
