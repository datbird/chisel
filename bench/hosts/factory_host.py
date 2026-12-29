"""Remote side of the factory benchmark: chisel-mcp with its own background Blender."""

import os
import sys

BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"

os.environ.update(
    CHISEL_HEADLESS="1", CHISEL_BLENDER_EXE=BLENDER, CHISEL_WORKFLOW="factory", PYTHONUTF8="1"
)
sys.argv = ["chisel-mcp", "--profile", "full", "--workflow", "factory"]

from chisel_mcp.server import main  # noqa: E402

main()
