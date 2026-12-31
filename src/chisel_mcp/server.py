# Adapted from frugal-blender-mcp (MIT License, Copyright (c) 2026 Mohak Malviya).
"""Lean FastMCP relay exposing four Chisel tools and on-demand sub-specs."""

from __future__ import annotations

import functools
import json
import os
import sys
import uuid
from pathlib import Path

try:
    from mcp.server.fastmcp import FastMCP as _BaseMCP, Image
    from mcp.server.fastmcp.exceptions import ToolError
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as _BaseMCP, Image
    from mcp.server.mcpserver.exceptions import ToolError

from . import __version__, headless
from .client import Client
from .paths import addon_root


def lean(schema):
    """Trim generated JSON Schema noise; tool definitions are resent every request."""
    if isinstance(schema, list):
        return [lean(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    options = schema.get("anyOf")
    if (
        "default" in schema
        and schema["default"] is None
        and isinstance(options, list)
        and len(options) == 2
    ):
        if {"type": "null"} in options:
            rest = {k: v for k, v in schema.items() if k not in ("anyOf", "default")}
            return lean({**rest, **next(o for o in options if o != {"type": "null"})})
    return {
        key: {name: lean(prop) for name, prop in value.items()}
        if key == "properties"
        else lean(value)
        for key, value in schema.items()
        if key != "title" and not (key == "additionalProperties" and value is True)
    }


class LeanFastMCP(_BaseMCP):
    """MCP server subclass that trims tool descriptions and parameter schemas."""

    def set_instructions(self, text: str) -> None:
        for attr in ("_lowlevel_server", "_mcp_server"):
            srv = getattr(self, attr, None)
            if srv is not None and hasattr(srv, "instructions"):
                srv.instructions = text
                return
        try:
            super().__setattr__("instructions", text)
        except Exception:
            pass

    async def list_tools(self):
        tools = await super().list_tools()
        for tool in tools:
            tool.description = " ".join((tool.description or "").split())
            if hasattr(tool, "input_schema"):
                tool.input_schema = lean(tool.input_schema)
            else:
                tool.inputSchema = lean(tool.inputSchema)
        return tools


def _default_instructions() -> str:
    wf = (
        os.environ.get("CHISEL_WORKFLOW")
        or os.environ.get("CHISEL_OPT_WORKFLOW_MODE")
        or "off"
    ).strip().lower()
    if wf == "factory":
        return "FACTORY ON: eval('?workflow') first. eval('?') spec, eval('?modules') modules. Meters, Z-up."
    return "eval('?') spec, eval('?modules') modules. Meters, Z-up."


mcp = LeanFastMCP(
    "chisel",
    instructions=_default_instructions(),
)


def explain(fn):
    """Pass the reason of a failure on. Newer mcp versions hide it for any other exception."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(str(exc) or type(exc).__name__) from exc

    return wrapped


def compact(result: object) -> str:
    return json.dumps(result, separators=(",", ":"), allow_nan=False)


def _spec_path() -> Path:
    env_spec = os.environ.get("CHISEL_SPEC_PATH")
    if env_spec:
        return Path(env_spec)
    return addon_root() / "chisel" / "spec.md"


def _local_subspec(topic: str) -> str:
    addon_dir = str(addon_root())
    if addon_dir not in sys.path:
        sys.path.insert(0, addon_dir)
    from chisel.modules import subspec_text
    from chisel.prefs import ChiselConfig

    cfg = ChiselConfig.from_env()
    return subspec_text(topic, cfg)


def _local_gbnf() -> str:
    addon_dir = str(addon_root())
    if addon_dir not in sys.path:
        sys.path.insert(0, addon_dir)
    from chisel.lang.gbnf import CHISEL_GBNF

    return CHISEL_GBNF


@mcp.resource("chisel://spec")
def spec() -> str:
    """Chisel pipe language reference."""
    return _spec_path().read_text(encoding="utf-8")


@mcp.tool()
@explain
def eval(code: str, dry_run: bool = False) -> str:
    """Run Chisel DSL. '?' or '?modules'."""
    stripped = code.strip()
    low = stripped.lower()
    if low in ("?", "spec", "help"):
        return _spec_path().read_text(encoding="utf-8")
    if stripped.startswith("?") and len(stripped) > 1:
        topic = stripped[1:].strip()
        try:
            return str(Client().call("spec", {"topic": topic})["text"])
        except Exception:
            return _local_subspec(topic)
    params: dict[str, object] = {"code": code}
    if dry_run:
        params["dry_run"] = True
    return str(Client().call("eval", params)["summary"])


@mcp.tool()
@explain
def inspect(
    names: list[str] | None = None,
    limit: int = 20,
    fields: str | None = None,
    offset: int = 0,
) -> str:
    """Scene metrics (basic/bbox/uv/ascii/rna:T)."""
    params: dict[str, object] = {"names": names, "limit": limit}
    if fields:
        params["fields"] = fields
    if offset:
        params["offset"] = offset
    return compact(Client().call("inspect", params))


@mcp.tool()
@explain
def capture(
    view: str = "iso",
    size: int = 512,
    mode: str = "single",
    overlay: str = "none",
    engine: str = "auto",
    target: str | None = None,
):
    """Render PNG (sheet4/sheet6/frames/compare; wire/xray/clip/labels/clay/sil; cycles/eevee; target obj*)."""
    client = Client()
    params: dict[str, object] = {
        "filename": f"preview-{uuid.uuid4().hex}.png",
        "view": view,
        "size": size,
    }
    if mode != "single":
        params["mode"] = mode
    if overlay != "none":
        params["overlay"] = overlay
    if engine != "auto":
        params["engine"] = engine
    if target:
        params["target"] = target
    result = client.call("capture", params)
    image = Image(path=str(client.image_path(result["file"])))
    return [image, result["say"]] if result.get("say") else image


@mcp.tool()
@explain
def export(path: str, fmt: str = "glb", preset: str = "raw") -> str:
    """Export glb/fbx/obj/stl/blend (raw/unity/unreal/godot/print_mm)."""
    params: dict[str, object] = {"path": path, "fmt": fmt}
    if preset != "raw":
        params["preset"] = preset
    return compact(Client().call("export", params, timeout=900))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="chisel-mcp", description="Run the Chisel MCP stdio relay."
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--profile",
        choices=("lean", "studio", "full"),
        default=None,
        help="Chisel feature profile for headless sessions and sub-specs",
    )
    parser.add_argument(
        "--workflow",
        choices=("off", "factory"),
        default=None,
        help="Toggle Quality Factory workflow mode (off or factory)",
    )
    parser.add_argument(
        "--gbnf",
        action="store_true",
        help="Print Chisel DSL GBNF grammar for local LLM constrained decoding and exit",
    )
    args = parser.parse_args()
    if args.gbnf:
        sys.stdout.write(_local_gbnf())
        return
    if args.profile:
        os.environ["CHISEL_PROFILE"] = args.profile
    if args.workflow:
        os.environ["CHISEL_WORKFLOW"] = args.workflow
        mcp.set_instructions(_default_instructions())
    try:
        mcp.run(transport="stdio")
    finally:
        headless.stop_active()


if __name__ == "__main__":
    main()
