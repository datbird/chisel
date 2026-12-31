"""Compare a solved place.json to the made-up room it came from."""
import json
from pathlib import Path

import numpy as np

import scan_synth as synth


def align(doc, room, poses):
    """Video solves have their own origin and heading: fit a turn and slide in plan using the cameras."""
    cams = doc["cameras"]
    A = np.array([np.array(c["matrix"])[:3, 3] for c in cams])
    B = np.array([poses[c["frame"]][:3, 3] for c in cams])
    a, b = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A[:, :2] - a[:2]).T @ (B[:, :2] - b[:2]))
    R = np.eye(3)
    R[:2, :2] = (U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    t = b - R @ a
    t[2] = 0                                  # the floor is zero in both
    return R, t


def moved(doc, R, t):
    deg = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    out = []
    for o in doc["objects"]:
        o = dict(o)
        o["center"] = (R @ o["center"] + t).tolist()
        o["rot_z"] = o["rot_z"] + deg
        out.append(o)
    return out


def unturned(doc):
    """Undo the turn that lines the walls up with x and y, to compare with the room as it was made."""
    a = -np.radians(doc.get("turned", 0))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    walls = [o["rot_z"] for o in doc["objects"] if o["kind"] == "wall"]
    assert not walls or min(abs((w + 45) % 90 - 45) for w in walls) < 0.01, "no wall runs along x or y"
    doc = dict(doc, objects=moved(doc, R, np.zeros(3)), cameras=[dict(c) for c in doc["cameras"]])
    for c in doc["cameras"]:
        M = np.array(c["matrix"])
        M[:3] = R @ M[:3]
        c["matrix"] = M.tolist()
    return doc


def evaluate(path, room, poses, register=False):
    doc = unturned(json.loads(Path(path).read_text()))
    R, t = (align(doc, room, poses) if register and doc["cameras"] else (np.eye(3), np.zeros(3)))
    objects = moved(doc, R, t)
    walls = synth.match_walls(room, objects)
    boxes = synth.match_boxes(room, objects)
    ceil = next((o for o in objects if o["kind"] == "ceiling"), None)
    cam = []
    rot = []
    for c in doc["cameras"]:
        M = np.array(c["matrix"])
        T = poses[c["frame"]]
        cam.append(np.linalg.norm(R @ M[:3, 3] + t - T[:3, 3]))
        cosang = (np.trace((R @ M[:3, :3]).T @ T[:3, :3]) - 1) / 2
        rot.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    return {
        "source": doc["source"], "scale": doc["scale"],
        "wall_offset_cm": [None if w is None else round(w[0] * 100, 1) for w in walls],
        "wall_length_cm": [None if w is None else round(w[1] * 100, 1) for w in walls],
        "wall_levels": [None if w is None else w[2]["evidence"]["level"] for w in walls],
        "height_cm": None if ceil is None else round((ceil["center"][2] - ceil["size"][2] / 2 - room.h) * 100, 1),
        "box_center_cm": [None if b is None else round(b[0] * 100, 1) for b in boxes],
        "box_size_cm": [None if b is None else round(b[1] * 100, 1) for b in boxes],
        "box_levels": [None if b is None else b[2]["evidence"]["level"] for b in boxes],
        "boxes_found": sum(o["kind"] == "box" for o in objects), "boxes_true": len(room.boxes),
        "cameras": len(doc["cameras"]),
        "cam_pos_cm": [round(float(np.median(cam)) * 100, 1), round(float(np.max(cam)) * 100, 1)] if cam else None,
        "cam_rot_deg": round(float(np.median(rot)), 2) if rot else None,
        "warnings": doc["warnings"],
    }
