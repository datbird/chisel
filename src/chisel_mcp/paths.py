"""Where the add-on lives: inside an installed package, or in the repo."""

from __future__ import annotations

from pathlib import Path


def addon_root() -> Path:
    packaged = Path(__file__).resolve().parent / "_addon"
    return packaged if packaged.is_dir() else Path(__file__).resolve().parents[2] / "addon"
