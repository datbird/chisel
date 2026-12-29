"""Clean-install check: drive an installed chisel-mcp over stdio, the way an agent does.

Usage: python scripts/check_install.py <path to chisel-mcp> [output folder]
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client


async def main(exe: str, out: Path) -> None:
    import os

    env = {**get_default_environment(), "CHISEL_HEADLESS": "1"}
    env.update({k: v for k, v in os.environ.items() if k.startswith("CHISEL_")})
    params = StdioServerParameters(command=exe, args=["--profile", "full"], env=env, cwd=str(out))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()

        async def call(tool: str, **args) -> str:
            res = await s.call_tool(tool, args)
            text = res.content[0].text if res.content[0].type == "text" else "<image>"
            assert not getattr(res, "is_error", getattr(res, "isError", False)), (tool, args, text)
            return text

        assert "Primitives" in await call("eval", code="?")
        assert "place_solve" in await call("eval", code="?real")
        assert "ack(" in await call("eval", code="?ack")
        made = await call("eval", code="mug = cyl(.04,.1) | at(z0=0) | evidence('measured','calipers',err_cm=.05)")
        assert made.startswith("ok 1 lines"), made
        assert json.loads(await call("inspect"))["objects"][0]["manifold"]
        assert await call("capture", size=128) == "<image>"
        # an agent can only fix what it is told
        bad = await s.call_tool("export", {"path": str(out / "x.nope"), "fmt": "nope"})
        assert "Unsupported export format" in bad.content[0].text, bad.content[0].text
        info = json.loads(await call("export", path=str(out / "mug.glb")))
        assert info["bytes"] > 500 and info["evidence"]["measured"] == 1, info
        print("install ok:", made.splitlines()[1])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(main(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else d)))
