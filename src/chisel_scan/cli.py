"""chisel-scan command line. Progress goes to <out>/status.json, the last stdout line is compact JSON."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path


def _limit_cpus(n=4):
    """Leave room for the other things on this machine."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    if hasattr(os, "sched_setaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus[:n])


def _status(out, state, step, pct, error=None):
    tmp = out / "status.json.tmp"
    tmp.write_text(json.dumps({"state": state, "step": step, "pct": pct, "error": error}))
    tmp.replace(out / "status.json")


def parser():
    p = argparse.ArgumentParser(prog="chisel-scan", description="Room scan or phone video to place.json")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("solve", help="capture package, RoomPlan JSON, point cloud, mesh or video")
    s.add_argument("input")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--known", action="append", default=[], help='"floor tile=0.6@x1,y1,x2,y2,frame" or "height=2.5"')
    s.add_argument("--marks", help="marks JSON for the hand-marked solver (video input)")
    s.add_argument("--max-frames", type=int, default=60)
    s.add_argument("--up", default="auto", choices=["auto", "x", "y", "z", "-x", "-y", "-z"],
                   help="up axis of a point cloud or mesh file")
    g = sub.add_parser("grid", help="write frames with a labeled pixel grid")
    g.add_argument("video")
    g.add_argument("--frames", required=True, help="comma separated frame numbers")
    g.add_argument("-o", "--out", required=True)
    g.add_argument("--stored", action="store_true", help="ignore the rotation tag (for --known on a capture package)")
    k = sub.add_parser("ask", help="answer one JSON request (from stdin) about a solved place's scan")
    k.add_argument("place", help="the folder with place.json")
    return p


def ask(folder):
    from . import look
    try:
        result, code = {"ok": True, **look.ask(folder, json.loads(sys.stdin.read()))}, 0
    except Exception as e:                       # the add-on needs the reason in one line
        known = isinstance(e, (ValueError, RuntimeError, OSError))
        result, code = {"ok": False, "error": str(e) if known else f"{type(e).__name__}: {e}"}, 1
        if not known:
            traceback.print_exc()
    print(json.dumps(result, separators=(",", ":")))
    return code


def main(argv=None):
    a = parser().parse_args(argv)
    _limit_cpus()
    if a.command == "ask":
        return ask(a.place)
    out = Path(a.out)
    step = ["starting", 0]

    def note(text, pct):
        step[:] = [text, pct]
        print(f"[{pct:3d}%] {text}", file=sys.stderr, flush=True)
        _status(out, "running", text, pct)

    try:
        out.mkdir(parents=True, exist_ok=True)
        note("starting", 0)
        if a.command == "grid":
            from . import grid
            files = grid.run(a.video, [int(f) for f in a.frames.split(",")], out, a.stored)
            result = {"ok": True, "images": files}
        else:
            from . import pipeline
            path, doc = pipeline.solve(a.input, out, note, a.known, a.marks, a.max_frames, a.up)
            result = {"ok": True, "place": str(path), "source": doc["source"], "objects": len(doc["objects"]),
                      "cameras": len(doc["cameras"]), "scale_known": doc["scale"]["known"],
                      "warnings": len(doc["warnings"])}
    except Exception as e:                       # every failure has to reach the caller
        message = str(e) or type(e).__name__
        if isinstance(e, ModuleNotFoundError):
            message += " (install the extra: pip install 'chisel-mcp[scan]')"
        if not isinstance(e, (ValueError, RuntimeError, OSError)):
            traceback.print_exc()
            message = f"{type(e).__name__}: {message}"
        try:
            _status(out, "failed", step[0], step[1], message)
        except OSError:
            pass
        print(f"error: {message}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": message}, separators=(",", ":")))
        return 1
    _status(out, "done", "done", 100)
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
