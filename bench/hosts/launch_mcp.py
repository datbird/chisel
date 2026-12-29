"""Windows-side stdio launcher for baseline Blender MCP servers on the benchmark machine."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

CHISEL_DIR = Path(__file__).resolve().parents[2]
VENDOR_DIR = CHISEL_DIR / "bench" / "vendor"
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch baseline MCP server on the benchmark machine")
    parser.add_argument("--baseline", required=True, choices=("frugal", "blender-lab", "chisel"))
    parser.add_argument("--conn", required=True, help="conn.json path (frugal) or port (blender-lab)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"

    if args.baseline == "frugal":
        exe = VENDOR_DIR / ".venv-frugal" / "Scripts" / "frugal-blender-mcp.exe"
        env["BLENDER_COMPACT_CONNECTION"] = args.conn
    elif args.baseline == "chisel":
        exe = CHISEL_DIR / ".venv" / "Scripts" / "chisel-mcp.exe"
        env["CHISEL_CONNECTION"] = args.conn
        env["CHISEL_SPEC_PATH"] = str(CHISEL_DIR / "addon" / "chisel" / "spec.md")
    else:
        exe = VENDOR_DIR / ".venv-blmcp" / "Scripts" / "blender-mcp.exe"
        env["BLENDER_MCP_HOST"] = "127.0.0.1"
        env["BLENDER_MCP_PORT"] = str(args.conn)
        env["BLENDER_PATH"] = BLENDER_EXE

    if not exe.is_file():
        sys.stderr.write(f"MCP executable not found: {exe}\n")
        return 1

    # On Windows, os.execv spawns asynchronously and returns early, breaking SSH pipes.
    proc = subprocess.run(
        [str(exe)],
        env=env,
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
        check=False,
    )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
