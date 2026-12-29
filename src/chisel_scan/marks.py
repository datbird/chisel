"""Marked points (scene.json format of blender-anything) -> place objects and cameras.

Extra key "boxes": [{"name": "Desk", "points": ["desk a", "desk b", ...]}] turns marked points into a box.
"""
import math

import numpy as np

from . import geom, place
from .fit import SLAB_T, WALL_T
from .marks_solver import solve


def _rests_on(cfg, surface):
    out = []
    for name, p in cfg["points"].items():
        on = p.get("on", [])
        on = [s.strip() for s in on.split("+")] if isinstance(on, str) else on
        if surface in on:
            out.append(name)
    return out


def _evidence(sol, names, need=3):
    good = [n for n in names if sol["seen_in"].get(n, 0) >= 2]
    if not names or not [n for n in names if n in sol["points"]]:
        return place.evidence("guessed", "no marked point was placed here: taken from the starting room shape")
    err = [float(np.linalg.norm(sol["stderr"][n])) * 100 for n in (good or names) if n in sol["stderr"]]
    cm = max(1.0, float(np.median(err))) if err else 10.0
    if len(good) >= need:
        return place.evidence("measured", f"bundle solve over {len(good)} points marked in 2 or more frames", cm)
    return place.evidence("estimated", "too few points marked in 2 or more frames", max(cm, 5.0))


def scale_source(cfg):
    if cfg.get("grids"):
        return "marked grid pitch"
    for r in cfg.get("relations", []):
        if r["type"] in ("distance", "z") or (r["type"] == "from_surface" and abs(r["value"]) > 0.25):
            return "marked distance"
    return None


def to_place(cfg, sol, times):
    """Objects, cameras (without images) and warnings from a solution."""
    objects, warnings = [], []
    if "room" in sol:
        C = np.array(sol["room"]["corners"])
        H = float(sol["room"]["height"])
        for i, name in enumerate(sol["room"]["names"]):
            a, b = C[i], C[(i + 1) % len(C)]
            d = geom.unit(b - a)
            outward = np.array([d[1], -d[0]])            # corners run counter-clockwise
            along = np.array([outward[1], -outward[0]])
            mid = (a + b) / 2 + outward * WALL_T / 2
            objects.append(place.obj(name.title(), "wall", [*mid, H / 2], [np.linalg.norm(b - a), WALL_T, H],
                                     math.degrees(math.atan2(along[1], along[0])),
                                     _evidence(sol, _rests_on(cfg, name))))
        angle = objects[0]["rot_z"]
        A = geom.rot_z(angle)[:2, :2]
        lo, hi = (C @ A).min(0), (C @ A).max(0)
        mid = A @ ((lo + hi) / 2)
        floor = _rests_on(cfg, "floor") + _rests_on(cfg, "ground")
        fev = _evidence(sol, floor)
        if fev["level"] == "guessed" and cfg.get("grids"):
            fev = place.evidence("measured", "floor grid joints marked", max(1.0, sol["median_px"]))
        objects.append(place.obj("Floor", "floor", [*mid, -SLAB_T / 2], [*(hi - lo), SLAB_T], angle, fev))
        objects.append(place.obj("Ceiling", "ceiling", [*mid, H + SLAB_T / 2], [*(hi - lo), SLAB_T], angle,
                                 _evidence(sol, _rests_on(cfg, "ceiling"))))
    else:
        warnings.append('no "room" in the marks file: no walls or floor were built')

    for b in cfg.get("boxes", []):
        names = [n for n in b["points"] if n in sol["points"]]
        if len(names) < 2:
            warnings.append(f"box {b['name']}: fewer than 2 of its points were placed, skipped")
            continue
        P = np.array([sol["points"][n] for n in names])
        angle = b.get("rot_z", geom.box_angle(P[:, :2]) if len(P) > 2 else 0.0)
        R = geom.rot_z(angle)
        q = P @ R
        lo, hi = q.min(0), q.max(0)
        lo[2] = 0.0 if b.get("on_floor", True) else lo[2]
        size = np.maximum(hi - lo, 0.02)
        ev = _evidence(sol, names, need=4)
        if (hi - lo).min() < 0.05 and ev["level"] == "measured":
            ev = place.evidence("estimated", "the marked points are flat: one side of the box is unknown",
                                ev["err_cm"])
        objects.append(place.obj(b["name"], "box", R @ ((lo + hi) / 2), size, angle, ev,
                                 category=b.get("category")))

    W, H = sol["image_size"]
    cameras = []
    for key, c in sorted(sol["cameras"].items(), key=lambda kv: int(kv[0])):
        right, down, fwd = np.array(c["R"])
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, -down, -fwd, c["pos"]
        f = int(key)
        cameras.append(place.camera(f, times[f] if f < len(times) else 0, M, [sol["f"], sol["f"], W / 2, H / 2], W, H))
    return objects, cameras, warnings


def run(cfg, times):
    log = []
    for key in ("points",):
        if key not in cfg:
            raise ValueError(f'marks file needs "{key}"')
    sol = solve(cfg, log.append)
    objects, cameras, warnings = to_place(cfg, sol, times)
    marked = {int(f) for p in cfg["points"].values() for f in p.get("obs", {})} \
        | {int(o["frame"]) for g in cfg.get("grids", []) for o in g["obs"]}
    lost = sorted(marked - {c["frame"] for c in cameras})
    if lost:
        warnings.append(f"marked frames that could not be solved: {lost}; add marks shared with solved frames")
    warnings.append(f"marks solve: points miss by {sol['median_px']:.1f} px median")
    return sol, objects, cameras, warnings, "\n".join(log)
