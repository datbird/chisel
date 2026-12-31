"""The place file: building objects, coordinate changes, writing. numpy only."""
import json
from pathlib import Path

import numpy as np

# ARKit (Y up) to Blender (Z up): (x, y, z) -> (x, -z, y)
ARKIT_TO_BLENDER = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])

LEVELS = ("measured", "estimated", "guessed")


def evidence(level, reason, err_cm=None):
    assert level in LEVELS
    if level == "measured" and err_cm is None:
        raise ValueError("measured needs err_cm")
    out = {"level": level, "reason": reason}
    if err_cm is not None:
        out["err_cm"] = round(float(err_cm), 1)
    return out


def obj(name, kind, center, size, rot, ev, **extra):
    rot = (float(rot) + 180) % 360 - 180
    o = {"name": name, "kind": kind, "center": [round(float(v), 4) for v in center],
         "size": [round(float(v), 4) for v in size], "rot_z": round(rot, 3), "evidence": ev}
    o.update({k: v for k, v in extra.items() if v is not None})
    return o


def arkit_matrix(transform):
    """16 column-major floats in ARKit world -> 4x4 camera to world in Blender world."""
    return ARKIT_TO_BLENDER @ np.asarray(transform, float).reshape(4, 4).T


def camera(frame, t, matrix, intrinsics, width, height, exposure=None, iso=None, image=None):
    c = {"frame": int(frame), "t": round(float(t), 4), "matrix": np.round(matrix, 6).tolist(),
         "intrinsics": [round(float(v), 3) for v in intrinsics], "width": int(width), "height": int(height)}
    c.update({k: v for k, v in (("exposure", exposure), ("iso", iso), ("image", image)) if v is not None})
    return c


def make(source, scale_known, scale_source, error_pct, objects, cameras=(), warnings=(), **extra):
    scale = {"known": bool(scale_known), "source": scale_source}
    if error_pct is not None:
        scale["error_pct"] = round(float(error_pct), 2)
    warnings = list(warnings)
    if not scale_known and not any("relative" in w for w in warnings):
        warnings.insert(0, "sizes are relative: no known size was given (err_cm is in hundredths of a scene unit)")
    return {"format": "chisel-place", "version": 1, "units": "m", "up": "z", "source": source, "scale": scale,
            "objects": list(objects), "cameras": list(cameras), "warnings": warnings,
            **{k: v for k, v in extra.items() if v is not None}}


def scale_place(place, s):
    """Resize a whole place about the origin."""
    for o in place["objects"]:
        o["center"] = [round(v * s, 4) for v in o["center"]]
        o["size"] = [round(v * s, 4) for v in o["size"]]
        if "err_cm" in o["evidence"]:
            o["evidence"]["err_cm"] = round(o["evidence"]["err_cm"] * s, 1)
    for c in place["cameras"]:
        for row in c["matrix"][:3]:
            row[3] = round(row[3] * s, 6)


def square_up(place):
    """Turn the place so its longest wall runs along x or y. Returns the 3x3 turn, or None if there is no wall."""
    walls = [o for o in place["objects"] if o["kind"] == "wall"]
    if not walls:
        return None
    deg = -((max(walls, key=lambda o: o["size"][0])["rot_z"] + 45) % 90 - 45)
    place["turned"] = round(deg, 4)
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    for o in place["objects"]:
        o["center"] = np.round(R @ o["center"], 4).tolist()
        o["rot_z"] = round((o["rot_z"] + deg + 180) % 360 - 180, 3)
    T = np.eye(4)
    T[:3, :3] = R
    for c in place["cameras"]:
        c["matrix"] = np.round(T @ np.array(c["matrix"]), 6).tolist()
    return R


def write(out, place):
    path = Path(out) / "place.json"
    path.write_text(json.dumps(place, indent=1))
    return path
