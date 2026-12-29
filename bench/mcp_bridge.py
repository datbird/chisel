#!/usr/bin/env python3
"""Stdio MCP bridge to a baseline Blender MCP server on the benchmark machine."""

from __future__ import annotations

import argparse
import os


def ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SSH stdio bridge to a remote Blender MCP server")
    parser.add_argument("--baseline", required=True, choices=("frugal", "blender-lab", "chisel"))
    parser.add_argument("--conn", required=True, help="conn.json path (frugal) or TCP port (blender-lab)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    remote_script = os.environ.get("CHISEL_BENCH_REPO", "C:/chisel") + "/bench/hosts/launch_mcp.py"
    remote_cmd = (
        f"python -u {ps_quote(remote_script)} "
        f"--baseline {ps_quote(args.baseline)} "
        f"--conn {ps_quote(args.conn)}"
    )
    os.execvp(
        "ssh",
        [
            "ssh",
            "-T",
            "-q",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            os.environ.get("CHISEL_BENCH_HOST", "blender-pc"),
            remote_cmd,
        ],
    )


if __name__ == "__main__":
    main()
