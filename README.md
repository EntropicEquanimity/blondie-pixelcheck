# blondie-pixelcheck

<!-- mcp-name: io.github.EntropicEquanimity/blondie-pixelcheck -->

An [MCP](https://modelcontextprotocol.io) server and command that lets an AI agent look closely at pixel art. It measures a sprite, sheet or folder, says what looks wrong and where, and returns a sharp enlarged picture with the spots marked. It never changes your files.

```
WARN soft-shading hero.png: soft or noisy shading in flat style: judged 3 material(s) covering 94% of solid pixels: specks 17.4% of a material (limit 8.5%), ...
WARN floating-parts hero.png: separate solid areas; check whether these are effects or belong to the body. ...
```

## What it checks

| Check | Level | Meaning |
|---|---|---|
| `alpha` | WARN | pixels neither fully clear nor fully solid |
| `pixel-size` | WARN | a part or sprite that looks enlarged beside art at true size (asked as a question, and marked); or a whole image that is an even enlargement (the true size is given) |
| `loose-pixels` | WARN | single pixels matching no neighbour, and lone pixels in empty space |
| `floating-parts` | WARN | solid areas apart from the body, with size and gap |
| `soft-shading` | WARN, `flat` style only | specks of near tones, many blending tones, dithering, or a material spread over more than 12 tones (gradients) |
| `colours` | WARN | colours per sprite, and pairs too close to tell apart |
| `palette` | FAIL, with `--palette` | colours (half-transparent ones too) outside your `.hex`, `.gpl`, JASC `.pal` or `.png` palette |
| `frames` | FAIL / WARN, with `--frame` | sheet not dividing into frames, empty frames, art cut by an edge, a jumping ground line |
| `set` | WARN, folders | images whose colours or pixel size do not match the rest |

FAIL is wrong in any style. WARN is likely wrong or a matter of style. `ok` was measured and is fine; its text says what was measured. `SKIP` was not checked, and says why.

## Setup

Not published yet: the `uvx` commands below work after the first release.

You need [uv](https://docs.astral.sh/uv/).

```powershell
claude mcp add pixelcheck -- uvx blondie-pixelcheck mcp
```

Any other MCP client:

```json
{
  "mcpServers": {
    "pixelcheck": { "command": "uvx", "args": ["blondie-pixelcheck", "mcp"] }
  }
}
```

The server has two tools: `check_sprites` (report and up to 3 marked pictures) and `view_sprites` (an enlarged, numbered contact sheet with no judgement). Paths must be absolute.

## Command line

```
blondie-pixelcheck check <png|folder> [--frame WxH] [--palette FILE] [--style flat|any] [--out DIR] [--json]
blondie-pixelcheck view <png|folder> [--frame WxH] [--zoom N] [--out DIR]
blondie-pixelcheck mcp
```

Exit code 0 means no FAIL, 1 at least one FAIL, 2 it could not run. Pictures go to `--out`, or to a new temporary folder. `--out` must be outside the folder the images are in, and nothing already there is overwritten.

A [skill](skills/check-pixel-art/SKILL.md) tells an agent when to use it and what to do with the results.

## Limits

- It does not judge whether art looks good, tell who or what made it, or check animation timing.
- `soft-shading` is tuned for flat art. On sprites under about 32 px, and on effect sheets with thin streaks, it often warns about deliberate 1 to 2 px detail.
- Anti-aliasing is not judged. The share of in-between colours along edges is printed for information only, because a 1 px bevel or rim looks the same as smoothing.
- A sheet with anti-aliased text, such as a captioned reference sheet, can warn for soft shading.
- "Looks enlarged" is read from curves and slopes drawn in whole k x k blocks, so an enlarged sprite made only of straight blocks passes. Inside true-size art it is looked for at 2x, 3x and 4x. Measured on round shapes: 17 px or more across before enlarging is caught, 11 to 15 px sometimes, under 11 px never. A small scaled part goes unnoticed.
- A short ramp can pass `soft-shading`: about 8 tones in one hue, or about 16 when the hue shifts along it.
- Random blocks in only two tones can look like an enlargement.
- Without `--frame`, sprites are found by clear gutters or the image is treated as one; the report says which. A detached part big enough to pass for a sprite is counted as one.
- With no transparency, a backdrop colour is removed only where it reaches the border and surrounds solid objects. Otherwise the whole image is art, and floating parts, empty frames, cut edges and the ground line are skipped.
- PNG, GIF, WebP and BMP, up to 64 million pixels and 4,096 frames an image and 2,000 images a folder. Linked folders are not followed. EXIF orientation is ignored, as game engines do.
- `floating-parts` compares the 5,000 biggest bodies and the 5,000 biggest parts of a sprite, and says when it left any out.
- Reports are capped at 6,000 characters and end with `more_available` when cut.

## Development

```powershell
uv venv; uv pip install -e ".[dev]"
uv run --no-sync python -m pytest -q
```

## License

MIT
