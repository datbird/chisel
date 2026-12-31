"""Look at a solved scan again: any video frame, close-ups, LiDAR views, and positions from pixels.

The solver keeps the scan in <place>/scan. All pixels here are pixels of the UPRIGHT full-size video frame
(x right, y down), however the phone was held. Positions are meters in the place's own axes.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import geom, place, video

UP = np.array([0, 0, 1.0])


# ---------- written by the solver ----------

def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def keep(doc, out, cap=None, clip=None, note=lambda *a: None):
    """Save the whole scan beside the place file, so an agent can go back to it."""
    if not doc["cameras"]:
        return
    root = Path(out) / "scan"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    source = clip or (cap.video if cap else None)
    times, sharp = [], []
    if source is not None:
        _link(source, root / f"video{Path(source).suffix.lower()}")
        info = video.probe(source)
        times = info["times"]
        sharp = video.sharpness(source, info, autorotate=cap is None).tolist()
    if cap is not None:
        ref = next(c for c in doc["cameras"] if c["frame"] in cap.poses)
        T = np.array(ref["matrix"]) @ np.linalg.inv(place.arkit_matrix(cap.poses[ref["frame"]]["transform"]))
        U, _, Vt = np.linalg.svd(T[:3, :3])
        T[:3, :3] = U @ Vt
        cams = []
        for f, p in sorted(cap.poses.items()):
            if p.get("tracking", "normal") == "none":
                continue
            c = cap.camera(f)
            c["matrix"] = np.round(T @ np.array(c["matrix"]), 6).tolist()
            cams.append(c)
        for kind in ("depth", "confidence"):
            for f in sorted((cap.root / kind).glob("*.png")):
                _link(f, root / kind / f.name)
    else:
        cams = [dict(c) for c in doc["cameras"]]
    for c in cams:
        f = c["frame"]
        c.pop("image", None)
        if f < len(times):
            c["vt"], c["sharp"] = round(times[f], 5), round(sharp[f], 1)
    data = {"format": "chisel-scan", "version": 1, "autorotate": cap is None, "cameras": cams}
    if source is not None:
        data["video"] = f"video{Path(source).suffix.lower()}"
    (root / "scan.json").write_text(json.dumps(data, separators=(",", ":")))
    note("coloring the LiDAR points", 90)
    scan = Scan(out)
    if scan.depths:
        pts, col = scan.fuse()
        np.savez(root / "cloud.npz", p=pts.astype(np.float32), c=col.astype(np.uint8))


# ---------- reading ----------

def _upright(cam, k, w, h):
    """Turn a camera about its view axis by k quarter turns, as np.rot90 turns the picture."""
    M = np.array(cam["matrix"], float)
    fx, fy, cx, cy = cam["intrinsics"]
    sx, sy = w / cam["width"], h / cam["height"]
    fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
    r, u = M[:3, 0].copy(), M[:3, 1].copy()
    if k == 1:
        M[:3, 0], M[:3, 1], fx, fy, cx, cy, w, h = -u, r, fy, fx, cy, w - cx, h, w
    elif k == 2:
        M[:3, 0], M[:3, 1], cx, cy = -r, -u, w - cx, h - cy
    elif k == 3:
        M[:3, 0], M[:3, 1], fx, fy, cx, cy, w, h = u, -r, fy, fx, h - cy, cx, h, w
    return {"frame": cam["frame"], "M": M, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": w, "h": h, "k": k,
            "sharp": cam.get("sharp", 0.0)}


def _quarter(M, usual=0):
    """Quarter turns that put the ceiling at the top of the picture."""
    right, up = M[2][0], M[2][1]
    if max(abs(right), abs(up)) < 0.25:           # looking straight up or down
        return usual
    if abs(up) >= abs(right):
        return 0 if up > 0 else 2
    return 1 if right > 0 else 3


class Scan:
    def __init__(self, folder):
        self.out = Path(folder)
        self.root = self.out / "scan"
        if not (self.root / "scan.json").is_file():
            raise ValueError("this place has no scan data: solve the capture or video again with Chisel 0.3.2 or newer")
        self.data = json.loads((self.root / "scan.json").read_text())
        raw = self.data["cameras"]
        turns = [_quarter(c["matrix"]) for c in raw]
        usual = max(set(turns), key=turns.count)
        self.cams = {}
        for c in raw:
            self.cams[c["frame"]] = _upright(c, _quarter(c["matrix"], usual), c["width"], c["height"])
        self.vt = {c["frame"]: c["vt"] for c in raw if "vt" in c}
        self.frames = np.array(sorted(self.cams))
        have = {int(f.stem) for f in (self.root / "depth").glob("*.png")} if (self.root / "depth").is_dir() else set()
        self._depth = {}
        self.depths = sorted(have & set(self.cams))

    def nearest(self, frame):
        return int(self.frames[np.abs(self.frames - int(frame)).argmin()])

    def cam(self, frame):
        if int(frame) not in self.cams:
            raise ValueError(f"frame {frame} has no camera position, the nearest one that has is {self.nearest(frame)}")
        return self.cams[int(frame)]

    # pictures

    def images(self, frames):
        """Upright full-size pictures as arrays. Decoded frames are kept in scan/frames."""
        from PIL import Image
        if "video" not in self.data:
            raise ValueError("this scan has no video")
        store = self.root / "frames"
        store.mkdir(exist_ok=True)
        path = lambda f: store / f"{f:06d}.jpg"
        todo = sorted({int(f) for f in frames if not path(f).exists()})
        clip = self.root / self.data["video"]
        if len(todo) > 30:
            for f, p in video.extract(clip, todo, store / "new", self.data["autorotate"]).items():
                p.replace(path(f))
        else:
            for f in todo:
                grab(clip, self.vt[f], path(f), self.data["autorotate"])
        return {int(f): np.rot90(np.asarray(Image.open(path(f)).convert("RGB")), self.cams[int(f)]["k"]) for f in frames}

    # LiDAR

    def depth(self, frame):
        """Upright depth in meters and confidence 0 to 2."""
        if frame not in self._depth:
            self._depth[frame] = self._read_depth(frame)
        return self._depth[frame]

    def _read_depth(self, frame):
        from PIL import Image
        k = self.cams[frame]["k"]
        d = np.asarray(Image.open(self.root / "depth" / f"{frame:06d}.png"), float) / 1000
        c = self.root / "confidence" / f"{frame:06d}.png"
        conf = np.asarray(Image.open(c)) if c.exists() else np.full(d.shape, 2)
        return np.rot90(d, k), np.rot90(conf, k)

    def lidar(self, frame, least=1):
        """World points one depth map saw, with their pixel in that frame and confidence."""
        d, conf = self.depth(frame)
        c = self.cams[frame]
        h, w = d.shape
        jump = np.zeros_like(d)
        jump[1:-1, 1:-1] = np.maximum(np.abs(d[2:, 1:-1] - d[:-2, 1:-1]), np.abs(d[1:-1, 2:] - d[1:-1, :-2]))
        v, u = np.nonzero((d > 0.1) & (d < 8) & (conf >= least) & (jump < 0.08 * np.maximum(d, 0.5)))
        px = np.stack([(u + 0.5) * c["w"] / w, (v + 0.5) * c["h"] / h], 1)
        return unproject(c, px, d[v, u]), px, conf[v, u]

    def fuse(self, voxel=0.01):
        """All depth maps as one cloud, colored from the video."""
        chunks, colors, counts = [], [], []
        pics = {}
        if "video" in self.data:
            small = video.extract(self.root / self.data["video"], self.depths, self.root / "small",
                                  self.data["autorotate"], long_side=960)
            from PIL import Image
            pics = {f: np.rot90(np.asarray(Image.open(p).convert("RGB")), self.cams[f]["k"]) for f, p in small.items()}
            shutil.rmtree(self.root / "small", ignore_errors=True)
        for f in self.depths:
            p, px, _ = self.lidar(f)
            if not len(p):
                continue
            if f in pics:
                im, c = pics[f], self.cams[f]
                col = im[(px[:, 1] * im.shape[0] / c["h"]).astype(int).clip(0, im.shape[0] - 1),
                         (px[:, 0] * im.shape[1] / c["w"]).astype(int).clip(0, im.shape[1] - 1)].astype(float)
            else:
                col = np.full((len(p), 3), 128.0)
            chunks.append(p)
            colors.append(col)
            counts.append(np.ones(len(p)))
            if sum(map(len, chunks)) > 4_000_000:
                a, b, n = _thin(np.vstack(chunks), np.vstack(colors), np.concatenate(counts), voxel)
                chunks, colors, counts = [a], [b], [n]
        p, c, n = _thin(np.vstack(chunks), np.vstack(colors), np.concatenate(counts), voxel)
        sure = n >= 2                     # a point only one depth map saw is mostly noise
        if sure.sum() > 1000:
            p, c = p[sure], c[sure]
        return p, c

    def cloud(self):
        f = self.root / "cloud.npz"
        if not f.is_file():
            raise ValueError("this scan has no LiDAR depth")
        with np.load(f) as z:
            return z["p"].astype(float), z["c"]


def _thin(p, c, n, voxel):
    k = np.floor(p / voxel).astype(np.int64) + (1 << 20)      # one number per cell sorts far faster than rows
    _, inv = np.unique(k[:, 0] << 42 | k[:, 1] << 21 | k[:, 2], return_inverse=True)
    total = np.bincount(inv, n)
    mean = lambda x: np.stack([np.bincount(inv, x[:, i] * n) / total for i in range(3)], 1)
    return mean(p), mean(c), total


def grab(clip, t, dest, autorotate):
    """One full-size frame. Seeks by time, so it does not decode the whole video."""
    tmp = dest.with_suffix(".tmp.jpg")
    cmd = ["ffmpeg", "-v", "error", "-threads", video.THREADS] + ([] if autorotate else ["-noautorotate"])
    r = subprocess.run([*cmd, "-ss", f"{max(0.0, t - 0.004):.5f}", "-i", str(clip), "-frames:v", "1", "-q:v", "2",
                        str(tmp), "-y"], capture_output=True, text=True)
    if r.returncode or not tmp.exists():
        raise ValueError(f"cannot read the video at {t:.2f} s: {r.stderr.strip()[:200]}")
    tmp.replace(dest)


def unproject(c, px, z):
    """Pixels plus depth along the view axis -> world."""
    px = np.atleast_2d(px)
    q = np.stack([(px[:, 0] - c["cx"]) / c["fx"] * z, -(px[:, 1] - c["cy"]) / c["fy"] * z, -np.ones(len(px)) * z], 1)
    return q @ c["M"][:3, :3].T + c["M"][:3, 3]


def project(c, p):
    """World -> pixels and depth. Depth is negative behind the camera."""
    q = (np.atleast_2d(p) - c["M"][:3, 3]) @ c["M"][:3, :3]
    z = -q[:, 2]
    s = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return np.stack([c["cx"] + c["fx"] * q[:, 0] / s, c["cy"] - c["fy"] * q[:, 1] / s], 1), z


def ray(c, x, y):
    return c["M"][:3, 3], geom.unit(unproject(c, [[x, y]], np.ones(1))[0] - c["M"][:3, 3])


def _on_picture(c, x, y):
    if not (0 <= x <= c["w"] and 0 <= y <= c["h"]):
        raise ValueError(f"pixel ({x:g},{y:g}) is outside frame {c['frame']}, which is {c['w']}x{c['h']}")


# ---------- answers ----------

def _near_depth(scan, frame, count=5, reach=20):
    near = sorted(scan.depths, key=lambda d: abs(d - frame))[:count]
    return [d for d in near if abs(d - frame) <= reach]


def _seen(scan, frame):
    """LiDAR points around one moment, as pixels of `frame`."""
    if not scan.depths:
        raise ValueError("this scan has no LiDAR depth: give the same spot in two or more frames, or use on=")
    maps = _near_depth(scan, frame)
    if not maps:
        raise ValueError(f"no depth map near frame {frame}")
    got = [scan.lidar(d) for d in maps]
    p = np.vstack([g[0] for g in got])
    conf = np.concatenate([g[2] for g in got])
    px, z = project(scan.cam(frame), p)
    return p, px, z, conf


def _surfaces(z, gap=0.12):
    """Split depths into separate surfaces, nearest first. Returns index arrays."""
    order = np.argsort(z)
    cuts = np.nonzero(np.diff(z[order]) > gap)[0] + 1
    return np.split(order, cuts)


def _surrounds(d):
    """True when readings lie on all sides of a pixel (or right on it), not just along one side."""
    if np.sort(np.hypot(*d.T))[:3].max() < 3:
        return True
    a = np.sort(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.diff(np.append(a, a[0] + 2 * np.pi)).max()) < np.radians(170)


def _depth_at(d, z):
    """Depth right at the pixel on a surface that may slant away, and how far the readings scatter."""
    mid = float(np.median(z))
    if len(z) >= 8:                               # 1/depth is linear across a flat surface
        A = np.c_[d / 100, np.ones(len(z))]
        keep = np.ones(len(z), bool)
        for _ in range(3):
            fit = np.linalg.lstsq(A[keep], 1 / z[keep], rcond=None)[0]
            miss = np.abs(1 / np.maximum(A @ fit, 1e-3) - z)
            keep = miss <= max(0.004, 2.5 * np.median(miss))
            if keep.sum() < 6:
                break
        at = 1 / max(fit[2], 1e-3)
        if z.min() - 0.02 <= at <= z.max() + 0.02:
            return float(at), float(np.median(miss) * 1.5)
    return mid, float(np.median(np.abs(z - mid)) * 1.5)


def point(scan, spots):
    """One spot: from LiDAR. The same spot in several frames: where the lines of sight meet."""
    for f, x, y in spots:
        _on_picture(scan.cam(f), x, y)
    if len(spots) == 1:
        f, x, y = spots[0]
        c = scan.cam(f)
        p, px, z, conf = _seen(scan, f)
        off = np.hypot(*(px - [x, y]).T)
        for r in (0.008, 0.016, 0.03):
            near = np.nonzero((off < r * max(c["w"], c["h"])) & (z > 0))[0]
            if len(near) >= 6:
                break
        else:
            raise ValueError(f"LiDAR saw nothing at ({x:g},{y:g}) in frame {f} (glass, shiny, or too far): give the "
                             "same spot in two or more frames, or use on=")
        parts = [near[i] for i in _surfaces(z[near]) if len(i) >= 3] or [near]
        # only a surface with readings on all sides of the pixel is what the pixel shows
        around = [i for i in parts if _surrounds(px[i] - [x, y])]
        best = min(around or parts, key=lambda i: np.median(np.sort(off[i])[:5]))
        depth, spread = _depth_at(px[best] - [x, y], z[best])
        weak = float((conf[best] < 2).mean()) > 0.5
        pos = unproject(c, [[x, y]], np.array([depth]))[0]
        out = {"pos": pos, "err_cm": 100 * max(0.01, spread) * (4 if weak else 1), "how": "LiDAR"}
        if not around:                            # typical for a TV or a window beside a wall
            out["err_cm"] = max(out["err_cm"], 30.0)
            out["warn"] = ("LiDAR has no reading on this spot, only beside it, so this may be the surface next to it: "
                           "give the same spot in two frames, or use on=")
        elif weak:
            out["warn"] = "LiDAR is unsure here (shiny, dark or an edge), check it from two frames"
        if len(parts) > 1 and around:
            out["warn"] = "this is an edge, surfaces at " + " and ".join(
                f"{np.median(z[i]):.2f}" for i in parts[:3]) + f" m from the camera; used {depth:.2f}"
        return out
    A, b, rays = np.zeros((3, 3)), np.zeros(3), []
    for f, x, y in spots:
        o, d = ray(scan.cam(f), x, y)
        Q = np.eye(3) - np.outer(d, d)
        A, b = A + Q, b + Q @ o
        rays.append((o, d))
    angle = max(np.degrees(np.arccos(np.clip(p[1] @ q[1], -1, 1))) for p in rays for q in rays)
    if angle < 0.3:
        raise ValueError(f"frames {', '.join(str(s[0]) for s in spots)} look at it from the same place: use frames "
                         "further apart (scan_find names some)")
    pos = np.linalg.solve(A, b)
    miss = [float(np.linalg.norm(np.cross(pos - o, d))) for o, d in rays]
    out = {"pos": pos, "err_cm": 100 * max(0.005, max(miss) / np.sin(np.radians(min(angle, 90)))),
           "how": f"{len(spots)} frames"}
    if angle < 3:                                # a pixel or two off already moves it a lot
        off = 3 / scan.cam(spots[0][0])["fx"] * np.linalg.norm(pos - rays[0][0]) / np.radians(angle)
        out["err_cm"] = max(out["err_cm"], 100 * float(off))
        out["warn"] = f"the frames are only {angle:.1f} degrees apart, use frames further apart"
    if max(miss) > 0.05:
        out["warn"] = f"the lines of sight miss each other by {max(miss) * 100:.0f} cm: the spots are not the same thing"
    return out


def box(scan, frame, rect):
    """Size and place of the thing in the middle of a pixel rectangle, from what LiDAR saw of it."""
    x0, y0, x1, y1 = rect
    p, px, z, _ = _seen(scan, frame)
    m = np.nonzero((px[:, 0] > x0) & (px[:, 0] < x1) & (px[:, 1] > y0) & (px[:, 1] < y1) & (z > 0))[0]
    if len(m) < 30:
        raise ValueError("LiDAR saw too little in that rectangle")
    mid = np.hypot((px[m, 0] - (x0 + x1) / 2) / (x1 - x0), (px[m, 1] - (y0 + y1) / 2) / (y1 - y0))
    parts = [m[i] for i in _surfaces(z[m], 0.1) if len(i) >= 15] or [m]
    inner = set(m[mid < 0.25].tolist())
    best = max(parts, key=lambda i: (len(inner.intersection(i.tolist())), len(i)))
    lo, hi = np.percentile(p[best], [2, 98], axis=0)
    out = {"lo": lo, "hi": hi, "points": len(best)}
    if len(parts) > 1:
        out["warn"] = f"{len(parts)} separate surfaces in the rectangle, used the one in the middle"
    return out


def plane(scan, frame, pts):
    """The flat surface behind an outline: normal toward the camera, a point on it, and how flat it is."""
    from PIL import Image, ImageDraw
    c = scan.cam(frame)
    p, px, z, _ = _seen(scan, frame)
    mask = Image.new("L", (c["w"], c["h"]))
    ImageDraw.Draw(mask).polygon([tuple(q) for q in pts], fill=1)
    ok = (z > 0) & (px >= 0).all(1) & (px[:, 0] < c["w"]) & (px[:, 1] < c["h"])
    ok[ok] = np.asarray(mask)[px[ok, 1].astype(int), px[ok, 0].astype(int)] > 0
    m = np.nonzero(ok)[0]
    if len(m) < 12:
        raise ValueError("LiDAR saw too little inside that outline (glass, shiny, small or far): use on=")
    q = p[max((m[i] for i in _surfaces(z[m], 0.1)), key=len)]
    for _ in range(4):                            # fit, drop what sticks out, fit again
        at = np.median(q, axis=0)
        n = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]
        off = (q - at) @ n
        keep = np.abs(off - np.median(off)) < max(0.01, 2.0 * np.median(np.abs(off - np.median(off))))
        if keep.sum() < 12:
            break
        q = q[keep]
    if abs(n[2]) < 0.2:                           # hanging things hang straight
        n = geom.unit([n[0], n[1], 0])
        turn = np.abs(n).argmax()
        if abs(n[turn]) > np.cos(np.radians(8)):  # and flat against the wall
            n = np.eye(3)[turn] * np.sign(n[turn])
    elif abs(n[2]) > 0.98:
        n = UP * np.sign(n[2])
    if n @ (c["M"][:3, 3] - at) < 0:
        n = -n
    return {"normal": n, "at": at, "err_cm": 100 * float(np.sqrt(np.mean(((q - at) @ n) ** 2)))}


def find(scan, pos, count=5, normal=None):
    """Frames that show a position well: sharp, close, not hidden. Spread over different places."""
    pos = np.asarray(pos, float)
    rows = []
    ref = np.median([c["sharp"] for c in scan.cams.values()]) or 1.0
    depths = np.array(scan.depths)
    for f, c in scan.cams.items():
        px, z = project(c, pos)
        x, y = px[0]
        if z[0] < 0.2 or not (0.04 * c["w"] < x < 0.96 * c["w"] and 0.04 * c["h"] < y < 0.96 * c["h"]):
            continue
        score = min(1.5, c["sharp"] / ref + 0.2) * c["fx"] / 1000 / max(0.4, z[0])
        score *= 1 - 0.5 * max(abs(x / c["w"] - 0.5), abs(y / c["h"] - 0.5))
        rows.append((score, f, x, y, z[0]))
    rows.sort(reverse=True)
    out, cache = [], {}
    for score, f, x, y, z in rows[:600]:
        o = scan.cams[f]["M"][:3, 3]
        if any(np.linalg.norm(o - scan.cams[g["frame"]]["M"][:3, 3]) < 0.25 and abs(f - g["frame"]) < 45 for g in out):
            continue
        if len(depths):
            d = int(depths[np.abs(depths - f).argmin()])
            if abs(d - f) <= 6:
                if d not in cache:
                    cache[d] = scan.depth(d)
                px, zd = project(scan.cams[d], pos)
                D, conf = cache[d]
                i, j = int(px[0, 1] * D.shape[0] / scan.cams[d]["h"]), int(px[0, 0] * D.shape[1] / scan.cams[d]["w"])
                if 0 <= i < D.shape[0] and 0 <= j < D.shape[1] and conf[i, j] > 0 and 0 < D[i, j] < zd[0] - 0.15:
                    continue                       # something stands in front
        out.append({"frame": f, "x": round(float(x)), "y": round(float(y)), "m": round(float(z), 2)})
        if len(out) >= count:
            break
    return out


# ---------- pictures ----------

def _ticks(lo, hi, room):
    span = hi - lo
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        if span / step <= max(3, room / 55):
            break
    return [round(t * step, 2) for t in range(int(np.ceil(lo / step)), int(np.floor(hi / step)) + 1)]


def _ruled(im, xs, ys, dest, grid=False):
    """Save a picture with rulers in a margin, so nothing is covered. xs, ys = (value at start, at end)."""
    from PIL import Image, ImageDraw
    h, w = im.shape[:2]
    L, T = 44, 18
    page = Image.new("RGB", (w + L, h + T), (20, 20, 20))
    page.paste(Image.fromarray(im.astype(np.uint8)), (L, T))
    draw = ImageDraw.Draw(page, "RGBA")
    for t in _ticks(min(xs), max(xs), w):
        x = L + (t - xs[0]) / (xs[1] - xs[0]) * w
        draw.line([(x, T - 5), (x, T + (h if grid else 0))], fill=(255, 235, 0, 110 if grid else 255))
        draw.text((x + 2, 2), f"{t:g}", fill=(255, 235, 0, 255))
    for t in _ticks(min(ys), max(ys), h):
        y = T + (t - ys[0]) / (ys[1] - ys[0]) * h
        draw.line([(L - 5, y), (L + (w if grid else 0), y)], fill=(0, 235, 255, 110 if grid else 255))
        draw.text((2, y - 6), f"{t:g}", fill=(0, 235, 255, 255))
    page.save(dest)
    return page.size


MARGIN = (44, 18)                                 # left and top, where _ruled() draws


def _readable(w, h, size):
    """Picture size that vision models take as it is. They shrink bigger ones, and then pixels read off are wrong."""
    return min(size / max(w, h), 1560 / max(w, h), (1.15e6 / (w * h)) ** 0.5)


def _fit(c, rect):
    if rect is None:
        return 0, 0, c["w"], c["h"]
    x0, y0, x1, y1 = rect
    x0, x1 = max(0, min(x0, x1)), min(c["w"], max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(c["h"], max(y0, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError(f"that area is outside frame {c['frame']}, which is {c['w']}x{c['h']}")
    return x0, y0, x1, y1


def _crop(scan, frame, rect, size):
    from PIL import Image
    c = scan.cam(frame)
    x0, y0, x1, y1 = _fit(c, rect)
    im = Image.fromarray(scan.images([frame])[frame])
    sx, sy = im.width / c["w"], im.height / c["h"]
    s = _readable(x1 - x0, y1 - y0, size)
    out = (max(16, round((x1 - x0) * s)), max(16, round((y1 - y0) * s)))
    im = im.resize(out, Image.LANCZOS, box=(x0 * sx, y0 * sy, x1 * sx, y1 * sy))
    return c, (x0, y0, x1, y1), im


def frame_view(scan, frame, rect, size, dest, grid=False):
    from PIL import ImageDraw
    c, (x0, y0, x1, y1), im = _crop(scan, frame, rect, size)
    if grid:                                      # labeled in the picture's own pixels
        draw = ImageDraw.Draw(im, "RGBA")
        for t in range(100, im.width, 100):
            draw.line([(t, 0), (t, im.height)], fill=(255, 235, 0, 90))
            draw.text((t + 2, 1), str(t), fill=(255, 235, 0, 255))
        for t in range(100, im.height, 100):
            draw.line([(0, t), (im.width, t)], fill=(0, 235, 255, 90))
            draw.text((2, t + 1), str(t), fill=(0, 235, 255, 255))
    im.save(dest)
    return {"width": im.width, "height": im.height, "frame": frame, "full": [c["w"], c["h"]],
            "map": {"frame": frame, "x0": x0, "y0": y0, "sx": (x1 - x0) / im.width, "sy": (y1 - y0) / im.height}}


def compare_view(scan, frame, rect, size, dest):
    """A cut of a frame, and the camera that renders exactly the same cut."""
    c, (x0, y0, x1, y1), im = _crop(scan, frame, rect, size)
    im.save(dest)
    s = im.width / (x1 - x0)
    return {"width": im.width, "height": im.height, "frame": frame, "matrix": c["M"].tolist(),
            "focal": c["fx"] * s, "cx": (c["cx"] - x0) * s, "cy": (c["cy"] - y0) * s}


PER_PAGE, PAGES = 12, 4


def overview_frames(scan):
    """The sharpest frame of each of 48 equal stretches of the video."""
    frames = [f for f in scan.frames if f in scan.vt] or list(scan.frames)
    parts = np.array_split(np.array(frames), min(PER_PAGE * PAGES, len(frames)))
    return [int(max(p, key=lambda f: scan.cams[int(f)]["sharp"])) for p in parts]


def overview(scan, page, size, dest):
    from PIL import Image, ImageDraw
    all_frames = overview_frames(scan)
    pages = int(np.ceil(len(all_frames) / PER_PAGE))
    if not 1 <= page <= pages:
        raise ValueError(f"there are {pages} overview pages")
    # each page covers the whole walk, later pages fill in between
    frames = all_frames[page - 1::pages]
    pics = scan.images(frames)
    cols = 4
    tw = size // cols
    th = round(tw * np.median([p.shape[0] / p.shape[1] for p in pics.values()]))
    rows = int(np.ceil(len(frames) / cols))
    sheet = Image.new("RGB", (tw * cols, th * rows), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(frames):
        im = Image.fromarray(pics[f])
        im.thumbnail((tw - 2, th - 2))
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 8 + 7 * len(str(f)), y + 13], fill=(0, 0, 0))
        draw.text((x + 4, y + 1), str(f), fill=(255, 235, 0))
    sheet.save(dest)
    return {"width": sheet.width, "height": sheet.height, "frames": frames, "pages": pages}


def _surface(scan, name):
    doc = json.loads((scan.out / "place.json").read_text())
    clean = lambda n: re.sub(r"\W+", "_", str(n)).strip("_").lower()
    flat = [o for o in doc["objects"] if o["kind"] in ("wall", "floor", "ceiling")]
    for o in flat:
        if clean(o["name"]) == clean(name):
            return o
    raise ValueError(f"no wall, floor or ceiling '{name}'; there are " + ", ".join(o["name"] for o in flat))


def _facing(scan, name):
    """Center of the inner face, axes (right, up) as seen from inside, the way toward the room, and half size."""
    o = _surface(scan, name)
    R, c, s = geom.rot_z(o["rot_z"]), np.array(o["center"], float), np.array(o["size"], float) / 2
    if o["kind"] == "wall":
        return c - R[:, 1] * s[1], R[:, 0], UP, -R[:, 1], (s[0], s[2])
    if o["kind"] == "floor":
        return c + UP * s[2], R[:, 0], R[:, 1], UP, (s[0], s[1])
    return c - UP * s[2], R[:, 0], -R[:, 1], -UP, (s[0], s[1])


def _axis_ruler(origin, axis, half):
    """World coordinate along a picture axis. Walls are lined up with x and y, so this is exact."""
    i = int(np.abs(axis).argmax())
    return origin[i] - axis[i] * half, origin[i] + axis[i] * half, "xyz"[i]


def _flat_map(corner, across, down, toward, name):
    """How a picture's pixels lie in space, with the ruler margin taken off."""
    corner = corner - across * MARGIN[0] - down * MARGIN[1]
    return {"at": [float(v) for v in corner], "across": [float(v) for v in across], "down": [float(v) for v in down],
            "toward": [float(v) for v in toward], "name": name}


def pick(scan, m, x, y):
    """The LiDAR point one sees at a pixel of a LiDAR picture."""
    p, _ = scan.cloud()
    at, across, down, toward = (np.array(m[k]) for k in ("at", "across", "down", "toward"))
    if m.get("clip"):
        p = p[((p >= m["clip"][:3]) & (p <= m["clip"][3:])).all(1)]
    p = p[p @ toward <= m["top"] + 1e-6]
    step = across @ across
    q = p - at
    off = np.hypot(q @ across / step - x, q @ down / step - y)
    for r in (2, 5, 10):
        near = p[off < r]
        if len(near):
            best = near[(near @ toward).argmax()]
            same = near[near @ toward > best @ toward - 0.03]
            pos = np.median(same, axis=0)
            return {"pos": pos, "err_cm": 100 * max(0.01, r * step ** 0.5), "how": "LiDAR"}
    raise ValueError(f"no LiDAR point at ({x:g},{y:g}) in that picture")


def surface_view(scan, name, rect, size, dest, grid=False):
    """A wall, floor or ceiling as one flat photo, put together from many frames, with a ruler in meters."""
    from . import paint
    c, right, up, normal, (hu, hv) = _facing(scan, name)
    ux, uy = _axis_ruler(c, right, hu), _axis_ruler(c, up, hv)
    a, b = (-hu, hu), (-hv, hv)
    if rect is not None:
        x0, y0, x1, y1 = rect
        to = lambda v, r, h: (v - (r[0] + r[1]) / 2) / (r[1] - r[0]) * 2 * h
        a, b = sorted(np.clip([to(x0, ux, hu), to(x1, ux, hu)], -hu, hu)), sorted(np.clip([to(y0, uy, hv), to(y1, uy, hv)], -hv, hv))
        if a[1] - a[0] < 0.02 or b[1] - b[0] < 0.02:
            raise ValueError(f"that area is outside {name}: {ux[2]} {ux[0]:.2f}..{ux[1]:.2f}, {uy[2]} {uy[0]:.2f}..{uy[1]:.2f}")
    s = _readable(a[1] - a[0], b[1] - b[0], size - 44)
    w, h = max(16, round((a[1] - a[0]) * s)), max(16, round((b[1] - b[0]) * s))
    U, V = np.meshgrid(a[0] + (np.arange(w) + 0.5) / s, b[1] - (np.arange(h) + 0.5) / s)
    P = c + U.ravel()[:, None] * right + V.ravel()[:, None] * up
    # things may stand in front of the wall, and they should show
    col, seen = paint.sample(scan, P, np.broadcast_to(normal, P.shape), hide=0.6)
    im = np.where(seen[:, None], col, 20).reshape(h, w, 3)
    along = lambda r, half, t: (r[0] + r[1]) / 2 + (r[1] - r[0]) / 2 * t / half
    size_out = _ruled(im, (along(ux, hu, a[0]), along(ux, hu, a[1])), (along(uy, hv, b[1]), along(uy, hv, b[0])), dest, grid)
    return {"width": size_out[0], "height": size_out[1], "across": ux[2], "down": uy[2],
            "map": _flat_map(c + right * a[0] + up * b[1], right / s, -up / s, normal, name), "seen": round(float(seen.mean()), 2)}


SIDES = {"top": (0, 1, -1), "front": (0, 2, 1), "back": (0, 2, -1), "right": (1, 2, -1), "left": (1, 2, 1)}


def cloud_view(scan, name, clip, size, dest, grid=False):
    """Straight-on picture of the colored LiDAR points with a ruler in meters."""
    p, col = scan.cloud()
    if clip is not None:
        lo, hi = np.minimum(clip[:3], clip[3:]), np.maximum(clip[:3], clip[3:])
        m = ((p >= lo) & (p <= hi)).all(1)
        p, col = p[m], col[m]
    side = name.lower()
    if side in SIDES:
        if side == "top":
            right, up, toward = np.eye(3)[0], np.eye(3)[1], UP
            if clip is None:                       # take the ceiling off
                m = p[:, 2] < np.percentile(p[:, 2], 99) - 0.35
                p, col = p[m], col[m]
        else:                                      # as Blender names its views: front looks along +y
            toward = {"front": [0, -1, 0], "back": [0, 1, 0], "right": [1, 0, 0], "left": [-1, 0, 0]}[side]
            toward = np.array(toward, float)
            right, up = np.cross(UP, toward), UP
    else:
        c, right, up, toward, (hu, hv) = _facing(scan, name)
        q = p - c
        far = 1.0 if clip is None else 9.0
        m = (np.abs(q @ right) < hu + 0.05) & (np.abs(q @ up) < hv + 0.05) & (q @ toward > -0.3) & (q @ toward < far)
        p, col = p[m], col[m]
    if len(p) < 50:
        raise ValueError("no LiDAR points there")
    u, v, near = p @ right, p @ up, p @ toward
    u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
    s = _readable(u1 - u0, v1 - v0, size - 44)
    w, h = max(16, round((u1 - u0) * s)), max(16, round((v1 - v0) * s))
    im = np.full((h, w, 3), 20, np.uint8)
    order = np.argsort(near)
    dot = max(1, int(np.ceil(0.011 * s)))
    for dy in range(dot):
        for dx in range(dot):
            im[((v1 - v[order]) * s + dy).astype(int).clip(0, h - 1), ((u[order] - u0) * s + dx).astype(int).clip(0, w - 1)] = col[order]
    i, j = int(np.abs(right).argmax()), int(np.abs(up).argmax())
    size_out = _ruled(im, (u0 * right[i], u1 * right[i]), (v1 * up[j], v0 * up[j]), dest, grid)
    box = None if clip is None else [float(v) for v in (*lo, *hi)]
    return {"width": size_out[0], "height": size_out[1], "across": "xyz"[i], "down": "xyz"[j],
            "map": {**_flat_map(right * u0 + up * v1, right / s, -up / s, toward, name), "cloud": True, "clip": box,
                    "top": float(near.max())}}


# ---------- one request ----------

def _plain(v):
    if isinstance(v, np.ndarray):
        return [round(float(x), 4) for x in v]
    if isinstance(v, (np.floating, float)):
        return round(float(v), 4)
    return int(v) if isinstance(v, np.integer) else v


def ask(folder, q):
    """Answer one JSON request about a solved scan. The add-on talks to the scan through this."""
    if q["do"] == "texture":
        from . import texture
        return {k: _plain(v) for k, v in texture.make(None if q.get("colors") else Scan(folder), q).items()}
    scan, do = Scan(folder), q["do"]
    if do == "frame":
        out = frame_view(scan, int(q["frame"]), q.get("rect"), q["size"], q["dest"], q.get("grid", False))
    elif do == "compare":
        out = compare_view(scan, int(q["frame"]), q.get("rect"), q["size"], q["dest"])
    elif do == "overview":
        out = overview(scan, q.get("page", 1), q["size"], q["dest"])
    elif do == "surface":
        out = surface_view(scan, q["name"], q.get("rect"), q["size"], q["dest"], q.get("grid", False))
    elif do == "cloud":
        out = cloud_view(scan, q["name"], q.get("clip"), q["size"], q["dest"], q.get("grid", False))
    elif do == "point":
        out = point(scan, [(int(f), float(x), float(y)) for f, x, y in q["spots"]])
    elif do == "pick":
        out = pick(scan, q["map"], float(q["x"]), float(q["y"]))
    elif do == "rays":
        out = {"rays": []}
        for f, x, y in q["spots"]:
            _on_picture(scan.cam(f), x, y)
            o, d = ray(scan.cam(f), x, y)
            out["rays"].append([_plain(o), [float(v) for v in d]])
    elif do == "box":
        out = box(scan, int(q["frame"]), q["rect"])
    elif do == "plane":
        out = plane(scan, int(q["frame"]), q["pts"])
    elif do == "find":
        out = {"found": [find(scan, p, q.get("count", 5)) for p in q["at"]]}
    elif do == "paint":
        from . import paint
        out = paint.mesh(scan, q)
    else:
        raise ValueError(f"unknown request {do!r}")
    return {k: _plain(v) for k, v in out.items()}
