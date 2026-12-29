"""The version is written in four places. They must agree."""

import re
import tomllib
from pathlib import Path

from chisel_mcp import __version__
from chisel_mcp.paths import addon_root

ROOT = Path(__file__).resolve().parents[1]


def test_versions_match():
    manifest = tomllib.loads((ROOT / "addon/chisel/blender_manifest.toml").read_text())
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    engine = re.search(r'^VERSION = "(.+)"', (ROOT / "addon/chisel/engine.py").read_text(), re.M)
    assert {manifest["version"], project["project"]["version"], engine[1]} == {__version__}


def test_addon_ships_its_spec_and_host():
    for name in ("spec.md", "headless_host.py", "LICENSE"):
        assert (addon_root() / "chisel" / name).is_file()
