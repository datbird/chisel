"""Write RoomPlan JSON and capture packages for a made-up room."""
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np

import scan_synth as synth
from chisel_scan.place import ARKIT_TO_BLENDER

TO_ARKIT = np.linalg.inv(ARKIT_TO_BLENDER)
SURFACE_COLORS = np.array([(200, 60, 60), (60, 170, 70), (60, 80, 200), (210, 190, 60), (110, 100, 90), (230, 230, 230)])
BOX_COLORS = np.array([(170, 40, 160), (40, 170, 170), (230, 130, 30), (90, 90, 230)])


def column_major(M_blender):
    return (TO_ARKIT @ M_blender).T.ravel().tolist()


def _surface(center, x, y, width, height, category, ident, parent=None):
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, np.cross(x, y), center
    out = {"identifier": ident, "category": {category: {}}, "confidence": {"high": {}},
           "dimensions": [width, height, 0], "transform": column_major(M)}
    if parent:
        out["parentIdentifier"] = parent
    return out


def roomplan(room, noise=0.0, seed=0):
    """A CapturedRoom as RoomPlan would encode it, with a door on the first wall."""
    rng = np.random.default_rng(seed)
    R, w, d, h = room.R, room.w, room.d, room.h
    up = np.array([0, 0, 1.0])
    walls = []
    for i, (mid, along, width) in enumerate(((room.world([0, -d / 2, h / 2]), R[:, 0], w),
                                             (room.world([w / 2, 0, h / 2]), R[:, 1], d),
                                             (room.world([0, d / 2, h / 2]), -R[:, 0], w),
                                             (room.world([-w / 2, 0, h / 2]), -R[:, 1], d))):
        walls.append(_surface(mid + rng.normal(0, noise, 3), along, up, width, h, "wall", f"w{i}"))
    door = _surface(room.world([0.5, -d / 2, 1.0]), R[:, 0], up, 0.9, 2.0, "door", "d0", "w0")
    door["category"] = {"door": {"isOpen": False}}
    objects = []
    for i, (c, s, r) in enumerate(room.boxes):
        B = synth.Rz(r)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = B[:, 0], up, -B[:, 1], c
        objects.append({"identifier": f"o{i}", "category": {"table": {}}, "confidence": {"medium": {}},
                        "dimensions": [s[0], s[2], s[1]], "transform": column_major(M)})
    return {"walls": walls, "doors": [door], "windows": [], "openings": [], "objects": objects, "version": 2}


def shade(room, M, K, width, height):
    """Flat-colored view of the room with faint stripes, plus z depth."""
    d = synth.rays(M, K, width, height)
    t, _, sid = room.cast(M[:3, 3], d)
    col = np.where((sid < 6)[:, None], SURFACE_COLORS[np.minimum(sid, 5)],
                   BOX_COLORS[(np.maximum(sid - 6, 0) // 6) % len(BOX_COLORS)])
    return col.reshape(height, width, 3).astype(np.uint8), t.reshape(height, width)


def capture(path, room, frames=40, video=True, depth=True, with_roomplan=False, noise=0.005, seed=3,
            poses=True, zipped=True):
    """Write a .chiselcap. Returns the true camera matrices."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    path = Path(path)
    root = path.with_suffix(".d")
    (root / "depth").mkdir(parents=True, exist_ok=True)
    (root / "confidence").mkdir(exist_ok=True)
    cams = synth.walk(room, frames)
    w, h = 640, 480
    K = [430.0, 430.0, 320.0, 240.0]
    (root / "manifest.json").write_text(json.dumps({"format": "chisel-capture", "version": 1, "mode": "room",
                                                    "lidar": depth, "units": "m", "up": "y"}))
    if poses:
        (root / "poses.jsonl").write_text("".join(json.dumps({
            "frame": i, "t": i / 10, "transform": column_major(M), "intrinsics": K, "width": w, "height": h,
            "tracking": "normal", "exposure": 0.008, "iso": 200}) + "\n" for i, M in enumerate(cams)))
    pipe = None
    if video:
        pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{w}x{h}", "-r", "10", "-i", "-", "-threads", "2", "-c:v", "libx264", "-crf", "14",
                                 "-pix_fmt", "yuv420p", str(root / "video.mov")], stdin=subprocess.PIPE)
    dk = [K[0] * 0.4, K[1] * 0.4, K[2] * 0.4, K[3] * 0.4]
    for i, M in enumerate(cams):
        if pipe:
            pipe.stdin.write(shade(room, M, K, w, h)[0].tobytes())
        if depth:
            z = shade(room, M, dk, 256, 192)[1]
            z = z + rng.normal(0, noise, z.shape)
            Image.fromarray(np.clip(z * 1000, 0, 65535).astype(np.uint16)).save(root / "depth" / f"{i:06d}.png")
            Image.fromarray(np.full(z.shape, 2, np.uint8)).save(root / "confidence" / f"{i:06d}.png")
    if pipe:
        pipe.stdin.close()
        assert pipe.wait() == 0
    if with_roomplan:
        (root / "room.json").write_text(json.dumps(roomplan(room)))
    if not zipped:
        return root, cams
    with zipfile.ZipFile(path, "w") as z:
        for f in root.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(root))
    return path, cams
