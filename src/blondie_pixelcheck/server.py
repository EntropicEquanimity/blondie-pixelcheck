"""MCP stdio server: check_sprites and view_sprites."""

from __future__ import annotations

import io
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .check import as_path, run_check
from .cli import view
from .load import Unreadable
from .picture import marked_pictures
from .report import text_report

MCP_PICTURES = 3


def _png(picture) -> Image:
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return Image(data=buffer.getvalue(), format="png")


def _absolute(value: str, what: str) -> Path:
    """The server's own folder means nothing to the caller, so relative paths are refused."""
    path = as_path(value, what)
    if not path.is_absolute():
        raise Unreadable(f"the {what} must be an absolute path, not {value!r}")
    return path


def create_server() -> MCPServer:
    mcp = MCPServer(
        name="blondie-pixelcheck",
        instructions=(
            "Look closely at pixel art. check_sprites reports faults and returns marked "
            "enlargements; view_sprites only enlarges. Look at the pictures yourself: a "
            "warning may be intended, and a pass does not mean the art looks good."
        ),
    )

    @mcp.tool(
        name="check_sprites",
        description=(
            "Check a pixel-art image or folder (absolute path) for loose pixels, floating "
            "parts, soft shading (style='flat'), half-transparency, mixed pixel sizes, "
            "close or off-palette colours and sheet faults (frame='64x64'). Returns a "
            "report and up to 3 marked pictures. Never changes any file."
        ),
        structured_output=False,
    )
    def check_sprites(
        path: str, frame: str | None = None, palette: str | None = None, style: str = "any"
    ) -> list:
        try:
            if palette is not None:
                _absolute(palette, "palette")
            result = run_check(_absolute(path, "path"), frame, palette, style)
            pictures = marked_pictures(result, frame, MCP_PICTURES)
        except (Unreadable, OSError) as exc:
            raise ToolError(str(exc)) from None
        return [text_report(result), *(_png(img) for _, img in pictures)]

    @mcp.tool(
        name="view_sprites",
        description=(
            "Enlarge a pixel-art image or folder (absolute path) into one numbered contact "
            "sheet, without judging it. frame='64x64' splits a sheet; zoom sets the size."
        ),
        structured_output=False,
    )
    def view_sprites(path: str, frame: str | None = None, zoom: int | None = None) -> list:
        try:
            picture, note = view(_absolute(path, "path"), frame, zoom)
        except (Unreadable, OSError) as exc:
            raise ToolError(str(exc)) from None
        return [note, _png(picture)]

    return mcp


def serve() -> None:
    create_server().run(transport="stdio")
