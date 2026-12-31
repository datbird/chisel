"""Apple RoomPlan CapturedRoom JSON -> place objects. numpy only.

RoomPlan gives no residuals, so on its own everything is `estimated`. verify() upgrades what raw
depth points agree with to `measured`.
"""
import math

import numpy as np

from . import geom, place
from .fit import SLAB_T, WALL_T

TYPICAL_CM = {"high": 3.0, "medium": 8.0, "low": 20.0}


def _name(value, default="unknown"):
    """Swift enums encode as {"table": {}} or plain strings."""
    if isinstance(value, dict):
        return next(iter(value), default)
    return value or default


def _frame(item):
    """Center and local axes of a surface or object, in Blender world."""
    M = np.asarray(item["transform"], float).reshape(4, 4).T
    B = place.ARKIT_TO_BLENDER @ M
    return B[:3, 3], B[:3, 0], B[:3, 1], B[:3, 2]


def _angle(x_axis):
    return math.degrees(math.atan2(x_axis[1], x_axis[0]))


def _inside(point, polygon):
    x, y = point[:2]
    hit = False
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, 0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def _floor_rect(floor, M):
    """Corners of the whole scanned floor. The outline stops at the walls, so in an open-plan room it
    leaves out the part with no wall around it, while `dimensions` covers everything."""
    w, d = (floor.get("dimensions") or [0, 0])[:2]
    local = np.array([[x * w / 2, y * d / 2, 0, 1] for x, y in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
    return (local @ (place.ARKIT_TO_BLENDER @ M).T)[:, :2]


def _ev(item):
    conf = _name(item.get("confidence"), "medium")
    # the scanner measured it; the error is Apple's typical one until depth confirms it
    return place.evidence("estimated" if conf == "low" else "measured",
                          f"RoomPlan LiDAR scan, {conf} confidence; err_cm is typical, not checked",
                          TYPICAL_CM.get(conf, 8.0))


def parse(room):
    """Returns objects (floor at z = 0), the height the floor was at, and warnings."""
    walls = room.get("walls") or []
    if not walls:
        raise ValueError("room.json has no walls")
    warnings = []
    frames = [_frame(w) for w in walls]
    floor = min(f[0][2] - w["dimensions"][1] / 2 for f, w in zip(frames, walls))
    top = max(f[0][2] + w["dimensions"][1] / 2 for f, w in zip(frames, walls))
    centroid = np.mean([f[0] for f in frames], axis=0)

    polygon = floor_ring = None
    for fl in room.get("floors") or []:
        corners = fl.get("polygonCorners") or []
        if len(corners) >= 3:
            M = np.asarray(fl["transform"], float).reshape(4, 4).T
            p = np.c_[np.asarray(corners, float)[:, :3], np.ones(len(corners))]
            polygon = (p @ (place.ARKIT_TO_BLENDER @ M).T)[:, :2]
            floor_ring = np.r_[polygon, _floor_rect(fl, M)]
            break

    objects, by_id, ring = [], {}, []
    for i, (w, (c, x, _, z)) in enumerate(zip(walls, frames), 1):
        n = geom.unit([z[0], z[1], 0])
        probe = c + 0.15 * n
        inward = n if (_inside(probe, polygon) if polygon is not None else (centroid - c) @ n > 0) else -n
        along = geom.unit([x[0], x[1], 0])
        if np.cross([0, 0, 1], along) @ inward > 0:    # local +y points out of the room
            along = -along
        width, height = w["dimensions"][0], w["dimensions"][1]
        center = c - inward * WALL_T / 2 - [0, 0, floor]
        o = place.obj(f"Wall_{i}", "wall", center, [width, WALL_T, height], _angle(along), _ev(w))
        objects.append(o)
        by_id[w.get("identifier")] = o
        ring += [c[:2] + along[:2] * width / 2, c[:2] - along[:2] * width / 2]

    for kind, key in (("door", "doors"), ("window", "windows"), ("opening", "openings")):
        for i, s in enumerate(room.get(key) or [], 1):
            c, x, _, _ = _frame(s)
            host = by_id.get(s.get("parentIdentifier"))
            if host is None:
                def gap(o):
                    r = (c - np.array(o["center"]) - [0, 0, floor]) @ geom.rot_z(o["rot_z"])
                    return abs(r[1]) + max(0, abs(r[0]) - o["size"][0] / 2)
                host = min((o for o in objects if o["kind"] == "wall"), key=gap)
            R = geom.rot_z(host["rot_z"])
            q = (c - [0, 0, floor] - host["center"]) @ R
            q[1] = 0                                    # sit in the wall
            center = R @ q + host["center"]
            objects.append(place.obj(f"{kind.title()}_{i}", kind, center,
                                     [s["dimensions"][0], host["size"][1] + 0.01, s["dimensions"][1]],
                                     host["rot_z"], _ev(s), wall=host["name"]))

    angle = max((o for o in objects if o["kind"] == "wall"), key=lambda o: o["size"][0])["rot_z"]
    A = geom.rot_z(angle)[:2, :2]
    ext = (floor_ring if floor_ring is not None else np.array(ring)) @ A
    lo, hi = ext.min(0), ext.max(0)
    mid = A @ ((lo + hi) / 2)
    size = hi - lo
    fev = (place.evidence("measured", "RoomPlan LiDAR scan, floor; err_cm is typical, not checked", 3.0))
    objects.append(place.obj("Floor", "floor", [*mid, -SLAB_T / 2], [*size, SLAB_T], angle, fev))
    objects.append(place.obj("Ceiling", "ceiling", [*mid, top - floor + SLAB_T / 2], [*size, SLAB_T], angle,
                             place.evidence("guessed", "RoomPlan has no ceiling: placed at the wall tops")))

    count = {}
    for item in room.get("objects") or []:
        c, x, _, _ = _frame(item)
        cat = _name(item.get("category"))
        count[cat] = count.get(cat, 0) + 1
        w, h, d = item["dimensions"][:3]
        objects.append(place.obj(f"{cat.title()}_{count[cat]}", "box", c - [0, 0, floor], [w, d, h],
                                 _angle(x), _ev(item), category=cat))
    return objects, float(floor), warnings


def _distances(points, o):
    R = geom.rot_z(o["rot_z"])
    return (points - np.array(o["center"])) @ R, np.array(o["size"]) / 2


def verify(objects, points, reach=0.1):
    """Compare each object with the depth points (place coordinates) and record the real residual."""
    for o in objects:
        if o["kind"] in ("door", "window", "opening"):
            continue
        q, h = _distances(points, o)
        need = 100
        if o["kind"] == "wall":
            m = (np.abs(q[:, 0]) < h[0] - 0.05) & (np.abs(q[:, 1] + h[1]) < reach) & (np.abs(q[:, 2]) < h[2] - 0.08)
            off = q[m, 1] + h[1]
        elif o["kind"] in ("floor", "ceiling"):
            s = 1 if o["kind"] == "floor" else -1
            if s < 0:                                   # RoomPlan has no ceiling, so put it where depth saw one
                over = q[(np.abs(q[:, :2]) < h[:2] - 0.05).all(1) & (np.abs(q[:, 2] + h[2]) < 0.25), 2] + h[2]
                if len(over) > 300:
                    lift = float(np.median(over))
                    o["center"][2] = round(o["center"][2] + lift, 4)
                    q = q - [0, 0, lift]
            m = (np.abs(q[:, :2]) < h[:2] - 0.05).all(1) & (np.abs(q[:, 2] - s * h[2]) < reach)
            off = q[m, 2] - s * h[2]
        else:
            near = (np.abs(q) < h + reach).all(1) & (points[:, 2] > 0.04)
            d = np.abs(q[near]) - h
            off = np.where((d < 0).all(1), -d.max(1), np.linalg.norm(np.maximum(d, 0), axis=1))
            off = off[off < reach]
            need = 60
        if len(off) < need:
            continue
        rms = float(np.sqrt(np.mean(off ** 2)))
        if rms < 0.05:
            what = "RoomPlan, checked against" if o["kind"] != "ceiling" else "wall tops, confirmed by"
            o["evidence"] = place.evidence("measured", f"{what} {len(off)} depth points",
                                           max(1.0, math.hypot(rms * 100, 0.5)))
        else:
            o["evidence"]["reason"] += f"; depth points disagree by {rms * 100:.0f} cm"
            o["evidence"]["err_cm"] = round(rms * 100, 1)
            o["evidence"]["level"] = "estimated"
