"""Colors for objects and points, sampled from frames with known cameras."""
import numpy as np

from . import geom


def _faces(o, n=9):
    """Sample points on the faces of an object that can be seen from inside the room."""
    s = np.array(o["size"]) / 2
    g = (np.arange(n) + 0.5) / n * 1.8 - 0.9
    a, b = (x.ravel() for x in np.meshgrid(g, g))
    out = []
    pick = {"wall": [(1, -1)], "floor": [(2, 1)], "ceiling": [(2, -1)], "door": [(1, -1)],
            "window": [(1, -1)], "opening": [(1, -1)]}.get(o["kind"], [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1)])
    for axis, side in pick:
        i, j = [k for k in range(3) if k != axis]
        p = np.zeros((len(a), 3))
        p[:, axis] = side * (s[axis] + 0.004)
        p[:, i], p[:, j] = a * s[i], b * s[j]
        out.append(p)
    return np.vstack(out) @ geom.rot_z(o["rot_z"]).T + o["center"]


def sample(points, cameras, root, boxes=()):
    """Median color of each point over the frames that see it. NaN where none does."""
    from PIL import Image
    seen = []
    cams = [c for c in cameras if c.get("image")]
    cams = [cams[i] for i in np.unique(np.linspace(0, len(cams) - 1, 40).astype(int))] if cams else []
    for c in cams:
        img = np.asarray(Image.open(root / c["image"]).convert("RGB"), float) / 255
        M = np.array(c["matrix"])
        q = (points - M[:3, 3]) @ M[:3, :3]
        z = -q[:, 2]
        fx, fy, cx, cy = c["intrinsics"]
        front = z > 0.05
        u = np.where(front, fx * q[:, 0] / np.where(front, z, 1) + cx, -1)
        v = np.where(front, cy - fy * q[:, 1] / np.where(front, z, 1), -1)
        ok = front & (u >= 0) & (v >= 0) & (u < img.shape[1] - 1) & (v < img.shape[0] - 1)
        if boxes and ok.any():
            d = points[ok] - M[:3, 3]
            dist = np.linalg.norm(d, axis=1)
            t, _ = geom.box_hit(M[:3, 3], d / dist[:, None], boxes)
            idx = np.flatnonzero(ok)
            ok[idx[t < dist - 0.06]] = False
        col = np.full((len(points), 3), np.nan)
        col[ok] = img[v[ok].astype(int), u[ok].astype(int)]
        seen.append(col)
    if not seen:
        return np.full((len(points), 3), np.nan)
    stack = np.stack(seen)
    out = np.full((len(points), 3), np.nan)
    any_ = np.isfinite(stack[:, :, 0]).any(0)
    out[any_] = np.nanmedian(stack[:, any_], axis=0)
    return out


def apply(doc, root):
    """Set each object's color from the frames, occlusion included."""
    boxes = [(np.array(o["center"]), o["size"], o["rot_z"]) for o in doc["objects"]
             if o["kind"] not in ("door", "window", "opening")]
    for o in doc["objects"]:
        col = sample(_faces(o), doc["cameras"], root, boxes)
        col = col[np.isfinite(col[:, 0])]
        if len(col) >= 8:
            o["color"] = [round(float(v), 3) for v in np.median(col, axis=0)]
