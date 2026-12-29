#!/usr/bin/env python3
"""Quality Factory benchmark: several models build the same character scene, side by side.

    python bench/factory.py --models opus,sonnet --tag 2026-12-29

Each run has its own background Blender on the benchmark machine
(ssh name in CHISEL_BENCH_HOST, repo folder in CHISEL_BENCH_REPO). Files land in bench/runs/factory/<tag>/<model>
there, and numbers in bench/results/factory-<tag>.json here.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
from run import extract_metrics, parse_json_from_stdout, parse_usage_percent  # noqa: E402

SERVER = "chisel-factory"
REPO = os.environ.get("CHISEL_BENCH_REPO", "C:/chisel")
HOST = [
    "ssh", "-T", os.environ.get("CHISEL_BENCH_HOST", "blender-pc"), f"{REPO}/.venv/Scripts/python.exe", f"{REPO}/bench/hosts/factory_host.py",
]
CLAUDE = {"opus": "claude-opus-5-6", "fable": "claude-fable-5-2", "sonnet": "claude-sonnet-5-6"}
AGY = {
    "neon": "gemini-4-neon-medium",
    "carbon": "gemini-4-carbon-medium",
    "hydrogen": "gemini-4-hydrogen-medium",
}

PROMPT = """Create an original 3D scene: "Alligator Late for His Train". A stylized-realism alligator \
businessman sprints along an old station platform with a briefcase, tie flying, while a few commuters \
look on and the train is about to leave.

Use only the connected Chisel tools. The Quality Factory is on: call eval('?workflow') first, then \
follow its steps until every gate has passed. The alligator is the hero item. If you cannot start a \
separate critic, judge your own captures as strictly as a stranger would.

When all gates have passed, set a scene camera on the hero's front three-quarter view, then export twice:
export(path='{out}/final.glb', fmt='glb', preset='godot') and export(path='{out}/final.blend', fmt='blend').
Finish with three sentences on what you would still improve."""


def check_quota(model: str) -> None:
    pairs = (
        (["usagegem"], ["usagegem", "--week"]) if model in AGY else (["usage5h"], ["usage7d"])
    )
    for cmd in pairs:
        used = parse_usage_percent(list(cmd))
        if used >= 85:
            raise RuntimeError(f"{' '.join(cmd)} is at {used}%, not starting {model}")


def command(model: str, prompt: str, folder: Path) -> list[str]:
    if model in AGY:
        return [
            "agy", "-p", prompt, "--model", AGY[model], "--output-format", "json",
            "--dangerously-skip-permissions", "--disable-slash-commands", "--print-timeout", "0",
        ]
    cfg = folder / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {SERVER: {"command": HOST[0], "args": HOST[1:]}}}))
    return [
        "claude", "-p", prompt, "--model", CLAUDE[model], "--output-format", "json",
        "--no-session-persistence", "--strict-mcp-config", "--mcp-config", str(cfg),
        "--tools", "", "--dangerously-skip-permissions",
    ]


def run_one(model: str, tag: str, limit_s: int) -> dict:
    out = f"{REPO}/bench/runs/factory/{tag}/{model}"
    row: dict = {"model": CLAUDE.get(model) or AGY[model], "out": out}
    try:
        check_quota(model)
        with tempfile.TemporaryDirectory(prefix="chisel_factory_") as tmp:
            t0 = time.monotonic()
            log = BENCH / "runs" / "factory" / tag / f"{model}.json"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as fh:
                proc = subprocess.run(
                    command(model, PROMPT.format(out=out), Path(tmp)), cwd=tmp, stdout=fh,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=limit_s, check=False,
                )
            data = parse_json_from_stdout(log.read_text())
            row |= extract_metrics("flash" if model in AGY else "sonnet", data, time.monotonic() - t0)
            row["rc"] = proc.returncode
            row["reply"] = str((data or {}).get("result") or (data or {}).get("response") or "")[-1500:]
    except subprocess.TimeoutExpired:
        row["error"] = f"stopped after {limit_s} s"
    except Exception as exc:
        row["error"] = str(exc)
    print(json.dumps({"model": model, **{k: row.get(k) for k in ("rc", "error", "duration_s", "cost_usd")}}), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join([*CLAUDE, *AGY]))
    ap.add_argument("--tag", default=time.strftime("%Y-%m-%d"))
    ap.add_argument("--limit-min", type=int, default=90)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in CLAUDE and m not in AGY:
            ap.error(f"unknown model {m}")
    uses_agy = any(m in AGY for m in models)
    if uses_agy:
        subprocess.run(["agy", "mcp", "add", SERVER, "--", *HOST], check=True, timeout=30)
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            rows = dict(zip(models, pool.map(lambda m: run_one(m, args.tag, args.limit_min * 60), models)))
    finally:
        if uses_agy:
            subprocess.run(["agy", "mcp", "remove", SERVER], check=False, timeout=30)
    path = BENCH / "results" / f"factory-{args.tag}.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    path.write_text(json.dumps({**old, **rows}, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
