#!/usr/bin/env python3
"""Checks capture packages (.chiselcap zips or plain folders) against docs/capture-format.md.

validate_chiselcap.py [--demo] PACKAGE... [--zips ZIP...]
  --demo   also check the exact depth values the simulator demo writes (proves PNG byte order)
  --zips   plain zip files that only need to open cleanly
Needs Pillow and ffprobe.
"""
import datetime
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

MANIFEST = {"format": str, "version": int, "mode": str, "created": str, "device": str, "os": str,
            "lidar": bool, "units": str, "up": str, "known_sizes": list, "notes": str, "warnings": list}
CONTRACT = {"manifest.json", "video.mov", "poses.jsonl", "room.json", "room.usdz", "model.usdz"}
FRAME_PNG = re.compile(r"(depth|confidence)/(\d{6})\.png")


class Bad(Exception):
    pass


def need(ok, message):
    if not ok:
        raise Bad(message)


def open_package(path, work):
    """Returns the folder holding the package, unzipping into work if needed."""
    if path.is_dir():
        return path, {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None, "a file in the zip fails its CRC")
        names = z.namelist()
        need(len(names) == len(set(names)), "duplicate names in zip")
        need(all(not n.startswith("/") and ".." not in n.split("/") for n in names), "unsafe path in zip")
        z.extractall(work)
        return work, set(names)


def check_png(path, mode_bits):
    data = path.read_bytes()
    need(data[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG")
    bits, color = data[24], data[25]
    need(bits == mode_bits and color == 0, f"{path.parent.name}/{path.name}: {bits}-bit, color type {color}")
    return Image.open(io.BytesIO(data))


def check(path, demo):
    with tempfile.TemporaryDirectory() as tmp:
        root, names = open_package(path, Path(tmp))
        if path.is_dir():
            names -= {"capture-info.json", "preview.jpg"}  # the app's own, never shared
        need("manifest.json" in names, "no manifest.json at the top")
        m = json.loads((root / "manifest.json").read_text())
        need(set(m) == set(MANIFEST), f"manifest keys {sorted(set(m) ^ set(MANIFEST))} differ")
        for key, kind in MANIFEST.items():
            need(type(m[key]) is kind, f"manifest {key} is not {kind.__name__}")
        need(m["format"] == "chisel-capture" and m["version"] == 1, "wrong format or version")
        need(m["mode"] in ("room", "subject", "video"), "bad mode")
        need(m["units"] == "m" and m["up"] == "y", "bad units or up")
        datetime.datetime.strptime(m["created"], "%Y-%m-%dT%H:%M:%SZ")
        for size in m["known_sizes"]:
            need(set(size) == {"label", "meters"} and size["meters"] > 0, "bad known size")
        need(all(isinstance(w, str) for w in m["warnings"]), "bad warnings")

        extras = sorted(n for n in names - CONTRACT if not FRAME_PNG.fullmatch(n))
        need(all(n.startswith("images/") or n == "object_poses.json" for n in extras), f"unexpected files {extras}")

        poses, frames = [], 0
        if "poses.jsonl" in names:
            need("video.mov" in names, "poses without video")
            poses = [json.loads(line) for line in (root / "poses.jsonl").read_text().splitlines()]
            frames = len(poses)
            need(frames > 0, "empty poses.jsonl")
            last = -1.0
            for i, p in enumerate(poses):
                need(p["frame"] == i, f"pose {i} has frame {p['frame']}")
                need(p["t"] > last, f"pose {i} time does not increase")
                last = p["t"]
                t = p["transform"]
                need(len(t) == 16 and all(math.isfinite(v) for v in t), "bad transform")
                need(all(abs(a - b) < 1e-5 for a, b in zip((t[3], t[7], t[11], t[15]), (0, 0, 0, 1))),
                     "transform is not column major")    # ARKit rounds the 1 to 0.9999999
                cols = [t[0:3], t[4:7], t[8:11]]
                for a in range(3):
                    for b in range(3):
                        dot = sum(x * y for x, y in zip(cols[a], cols[b]))
                        need(abs(dot - (a == b)) < 1e-3, "rotation is not orthonormal")
                need(len(p["intrinsics"]) == 4 and min(p["intrinsics"]) > 0, "bad intrinsics")
                need(p["tracking"] in ("normal", "limited", "none"), "bad tracking")
                need(p.get("exposure", 1) > 0 and p.get("iso", 1) > 0, "bad exposure or iso")
            need(poses[0]["t"] == 0, "t does not start at 0")
        if "video.mov" in names:
            need(shutil.which("ffprobe"), "ffprobe is needed")
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height,nb_read_frames,codec_name", "-of", "json", str(root / "video.mov")],
                capture_output=True, text=True, check=True).stdout
            v = json.loads(out)["streams"][0]
            need(int(v["nb_read_frames"]) == frames, f"video has {v['nb_read_frames']} frames, poses {frames}")
            need((v["width"], v["height"]) == (poses[0]["width"], poses[0]["height"]), "video size differs from poses")

        depth, confidence = {}, {}
        for n in names:
            match = FRAME_PNG.fullmatch(n)
            if match:
                (depth if match[1] == "depth" else confidence)[int(match[2])] = root / n
        need(set(depth) == set(confidence), "depth and confidence frames differ")
        for frame, file in sorted(depth.items()):
            need(frame < frames, f"depth for frame {frame} beyond the video")
            d = check_png(file, 16)
            c = check_png(confidence[frame], 8)
            need(d.size == c.size, "depth and confidence sizes differ")
            values = set(c.getdata())
            need(values <= {0, 1, 2}, f"confidence values {values}")
            if demo:
                need(d.size == (256, 192), "demo depth size")
                need(d.getpixel((0, 0)) == 0 and c.getpixel((0, 0)) == 0, "demo empty corner")
                need(d.getpixel((0, 20)) == 1000 and d.getpixel((255, 20)) == 3000,
                     f"demo depth ramp reads {d.getpixel((0, 20))}, {d.getpixel((255, 20))}")
                need(c.getpixel((0, 20)) == 2 and c.getpixel((200, 20)) == 1, "demo confidence")
        rate = ""
        if len(depth) > 3:
            seconds = poses[max(depth)]["t"] - poses[min(depth)]["t"]
            per_second = (len(depth) - 1) / seconds
            need(2 < per_second < 6.5, f"depth rate {per_second:.1f} a second")
            rate = f" ({per_second:.1f}/s)"
        for n in ("room.usdz", "model.usdz"):
            if n in names:
                need(zipfile.is_zipfile(root / n), f"{n} is not a usdz")
        if m["mode"] == "subject":
            need(any(n.startswith("images/") for n in names), "object capture without photos")
        print(f"ok  {m['mode']:7} frames={frames} depth={len(depth)}{rate} files={len(names)}  {path.name}")


def main(argv):
    demo = "--demo" in argv
    argv = [a for a in argv if a != "--demo"]
    split = argv.index("--zips") if "--zips" in argv else len(argv)
    failed = 0
    for arg in argv[:split]:
        try:
            check(Path(arg), demo)
        except (Bad, KeyError, ValueError, OSError, zipfile.BadZipFile, subprocess.CalledProcessError) as e:
            failed += 1
            print(f"BAD {arg}: {e}")
    for arg in argv[split + 1:]:
        try:
            with zipfile.ZipFile(arg) as z:
                need(z.testzip() is None and len(z.namelist()) == 2, "bad zip")
                print(f"ok  zip     {Path(arg).name} {[i.file_size for i in z.infolist()]}")
        except (Bad, OSError, zipfile.BadZipFile) as e:
            failed += 1
            print(f"BAD {arg}: {e}")
    if not argv[:split]:
        print("nothing to check")
        failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
