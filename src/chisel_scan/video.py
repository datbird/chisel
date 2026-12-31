"""Frames out of a video with ffmpeg, skipping blurred ones."""
import json
import subprocess
from pathlib import Path

import numpy as np

THREADS = "4"


def probe(path):
    """Frame times, stored size, rotation."""
    run = lambda *a: subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", *a, "-of", "json",
                                     str(path)], capture_output=True, text=True)
    r = run("-show_streams")
    if r.returncode or not json.loads(r.stdout or "{}").get("streams"):
        raise ValueError(f"ffprobe cannot read a video stream from {path}: {r.stderr.strip()[:200]}")
    s = json.loads(r.stdout)["streams"][0]
    packets = json.loads(run("-show_entries", "packet=pts_time").stdout)["packets"]
    times = sorted(float(p["pts_time"]) for p in packets if p.get("pts_time", "N/A") != "N/A")
    if not times:
        raise ValueError(f"{path} has no frames")
    rot = 0
    for d in s.get("side_data_list", []):
        rot = int(d.get("rotation", rot))
    return {"times": [t - times[0] for t in times], "width": s["width"], "height": s["height"], "rotation": rot}


def _decode(path, autorotate):
    return ["ffmpeg", "-v", "error", "-threads", THREADS] + ([] if autorotate else ["-noautorotate"]) \
        + ["-i", str(path)]


_SHARP = {}


def sharpness(path, info, autorotate=True):
    """Variance of the Laplacian per frame. Decodes the whole video, so the answer is kept."""
    key = (str(path), autorotate)
    if key not in _SHARP:
        _SHARP[key] = _sharpness(path, info, autorotate)
    return _SHARP[key]


def _sharpness(path, info, autorotate):
    w, h = info["width"], info["height"]
    if autorotate and abs(info["rotation"]) % 180 == 90:
        w, h = h, w
    sw = min(320, w)
    sh = max(2, round(h * sw / w / 2) * 2)
    proc = subprocess.Popen(_decode(path, autorotate) + ["-vf", f"scale={sw}:{sh}", "-fps_mode", "passthrough",
                                                        "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                            stdout=subprocess.PIPE)
    out = []
    while True:
        buf = proc.stdout.read(sw * sh)
        if len(buf) < sw * sh:
            break
        g = np.frombuffer(buf, np.uint8).reshape(sh, sw).astype(np.float32)
        lap = g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]
        out.append(float(lap.var()))
    if proc.wait() or not out:
        raise ValueError(f"ffmpeg could not decode {path}")
    return np.array(out)


def choose(scores, count, allowed=None):
    """The sharpest frame in each of `count` equal stretches. Returns frames and how many were too blurred."""
    idx = np.arange(len(scores)) if allowed is None else np.array(sorted(f for f in allowed if f < len(scores)))
    parts = np.array_split(idx, min(count, len(idx)))
    best = [int(p[scores[p].argmax()]) for p in parts if len(p)]
    # compare with the neighbors: what is in view changes sharpness far more slowly than blur does
    s = scores[best]
    good = [f for i, f in enumerate(best) if s[i] >= 0.35 * np.median(s[max(0, i - 4):i + 5])]
    return good, len(best) - len(good)


def extract(path, frames, outdir, autorotate=True, long_side=None):
    """Write the chosen frames as <outdir>/<frame>.jpg. Returns {frame: path}."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frames = sorted(set(frames))
    vf = "select='" + "+".join(f"eq(n\\,{f})" for f in frames) + "'"
    if long_side:
        vf += f",scale='if(gt(iw,ih),min(iw,{long_side}),-2)':'if(gt(iw,ih),-2,min(ih,{long_side}))'"
    r = subprocess.run(_decode(path, autorotate) + ["-vf", vf, "-fps_mode", "passthrough", "-q:v", "2",
                                                   str(outdir / "tmp_%05d.jpg"), "-y"],
                       capture_output=True, text=True)
    out = {}
    for i, f in enumerate(frames, 1):
        src = outdir / f"tmp_{i:05d}.jpg"
        if src.exists():
            out[f] = src.replace(outdir / f"{f:06d}.jpg")
    if r.returncode or not out:
        raise ValueError(f"ffmpeg extracted no frames: {r.stderr.strip()[:200]}")
    return out
