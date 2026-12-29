"""Headless Blender 5.3.0 host for the frugal-blender-mcp baseline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bpy


def clear_scene() -> None:
    """Remove all default objects and unused datablocks so the scene starts empty."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (
        bpy.data.meshes,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.materials,
    ):
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Frugal Blender MCP headless host")
    parser.add_argument("--connection", required=True, help="Path to write conn.json")
    parser.add_argument("--out-blend", required=True, help="Path to save final .blend")
    parser.add_argument("--stop", required=True, help="Path to stop flag file")
    parser.add_argument(
        "--timeout",
        type=float,
        default=480.0,
        help="Safety timeout in seconds",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args(sys.argv)

    addon_parent = Path(__file__).resolve().parents[1] / "vendor" / "frugal-blender-mcp" / "addon"
    if str(addon_parent) not in sys.path:
        sys.path.insert(0, str(addon_parent))

    import compact_blender  # noqa: E402

    clear_scene()

    conn_path = Path(args.connection).resolve()
    out_blend_path = Path(args.out_blend).resolve()
    stop_path = Path(args.stop).resolve()
    export_dir = out_blend_path.parent / "frugal_exports"

    compact_blender.register()
    server = compact_blender.start(
        output_dir=str(export_dir),
        descriptor=str(conn_path),
        permissions=("write", "delete", "save", "python", "render"),
        timer=False,
    )

    stopped_cleanly = False
    deadline = time.monotonic() + args.timeout
    try:
        while time.monotonic() < deadline:
            if stop_path.exists():
                stopped_cleanly = True
                break
            server.poll()
            time.sleep(0.02)

        if stopped_cleanly:
            out_blend_path.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(out_blend_path))
            saved_marker = Path(str(out_blend_path) + ".saved")
            saved_marker.write_text("saved\n", encoding="utf-8")
    finally:
        compact_blender.unregister()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
