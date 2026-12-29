#!/usr/bin/env python3
"""Renames the screenshots exported from the test results: $OUT/{light,dark}/<name>.png"""
import json
import re
import shutil
import sys
from pathlib import Path

out = Path(sys.argv[1])
for run, appearance in (("light", "light"), ("dark-other", "dark"), ("dark", "dark")):
    folder = out / "run" / run
    listing = folder / "manifest.json"
    if not listing.exists():
        continue
    target = out / appearance
    target.mkdir(parents=True, exist_ok=True)
    for test in json.loads(listing.read_text()):
        for item in test.get("attachments", []):
            name = re.sub(r"_\d+_[0-9A-F-]{36}(\.\w+)$", r"\1", item.get("suggestedHumanReadableName", ""))
            source = folder / item["exportedFileName"]
            if name.endswith(".png") and re.match(r"\d\d-", name) and source.exists():
                shutil.copy(source, target / name)
    print(f"{run}: {len(list(target.glob('*.png')))} screenshots in {target}")
