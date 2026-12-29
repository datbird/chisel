"""Close-up character details: eyelids that wrap an eye, and a necktie that hangs on a chest."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector

from ..lang.ops import _apply_angle_smooth
from ..lang.runtime import (
    BatchContext,
    GeometryError,
    Shape,
    boolean_op,
    check_bmesh_manifold,
    create_mesh_object,
)
from . import require_flag
from .sculpt import _parse_vec3, _resolve_mesh_obj


def _frame(look: Any) -> tuple[Vector, Vector, Vector]:
    """Forward, left-right and up axes for a facing direction."""
    fwd = _parse_vec3(look, "look")
    if fwd.length < 1e-6:
        raise ValueError("look must not be zero")
    fwd.normalize()
    side = fwd.cross(Vector((0, 0, 1)))
    if side.length < 1e-3:
        raise ValueError("look must not point straight up or down")
    side.normalize()
    return fwd, side, side.cross(fwd)


def _add_rings(bm: Any, rings: list[list[Vector]]) -> None:
    grid = [[bm.verts.new(p) for p in ring] for ring in rings]
    n = len(grid[0])
    for a, b in zip(grid, grid[1:]):
        for k in range(n):
            bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    bm.faces.new(list(reversed(grid[0])))
    bm.faces.new(grid[-1])


def _finish(ctx: BatchContext, bm: Any, label: str) -> Shape:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _apply_angle_smooth(bm, angle_deg=50.0)
    ok, reason = check_bmesh_manifold(bm)
    if not ok:
        raise GeometryError(f"{label} produced non-manifold mesh ({reason})")
    return create_mesh_object(ctx, ctx.next_name(label), bm, btype="solid")


def _unit(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not lo <= val <= hi:
        raise ValueError(f"{name} must be a number from {lo:g} to {hi:g}")
    return float(val)


def _lid_rings(
    center: Vector, r: float, axes: tuple[Vector, Vector, Vector], edge: float, back: float, thick: float
) -> list[list[Vector]]:
    fwd, side, up = axes
    across, along, nose = 33, 18, 5
    rings = []
    for i in range(across):
        theta = math.radians(12) + (math.pi - 2 * math.radians(12)) * i / (across - 1)
        bow = math.sin(theta)
        start = edge * bow  # almond opening, the lids meet toward the corners
        turn = 1.0 if back > edge else -1.0

        def point(phi: float, rad: float) -> Vector:
            d = side * math.cos(theta) + (fwd * math.cos(phi) + up * math.sin(phi)) * math.sin(theta)
            return center + d * rad

        inner, outer = [], []
        for k in range(along):
            t = (k / (along - 1)) ** 1.5  # denser near the lash line
            phi = start + (back - start) * t
            away = abs(phi - start)
            # full rim at the lash line, then the crease above it
            puff = 0.55 * math.exp(-((away / 0.16) ** 2)) - 0.45 * math.exp(-(((away - 0.42) / 0.09) ** 2))
            inner.append(point(phi, r * 1.012))
            outer.append(point(phi, r * (1.012 + thick * (1 + puff * bow))))
        mid = r * (1.012 + thick * (1 + 0.55 * bow) / 2)
        half = r * thick * (1 + 0.55 * bow) / 2
        rim = []
        for k in range(1, nose + 1):
            a = math.pi * k / (nose + 1)
            rim.append(point(start - turn * math.sin(a) * half / r * 0.8, mid + math.cos(a) * half))
        rings.append(list(reversed(outer)) + rim + inner)
    return rings


def op_eyelids(
    ctx: BatchContext,
    eye: Any,
    open: float = 0.6,
    look: Any = (0, -1, 0),
    thick: float = 0.12,
    lower: float = 0.35,
) -> Shape:
    """Upper and lower lids with a rolled rim and crease, fitted around a round eyeball."""
    require_flag(ctx.config, "module_mesh_uv", "eyelids")
    _, obj = _resolve_mesh_obj(ctx, eye, "eyelids")
    opening = _unit(open, "open", 0.0, 1.0)
    share = _unit(lower, "lower", 0.0, 1.0)
    thickness = _unit(thick, "thick", 0.02, 0.5)
    axes = _frame(look)
    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    lo = Vector(min(p[i] for p in pts) for i in range(3))
    hi = Vector(max(p[i] for p in pts) for i in range(3))
    size = hi - lo
    if min(size) < 0.8 * max(size):
        raise GeometryError("eyelids needs a round eyeball, e.g. sphere(r)")
    r = max(size) / 2
    span = math.radians(95) * opening
    top, bottom = span * (1 - share), -span * share
    # leave a hairline gap so closed lids do not cut into each other
    gap = thickness * 0.75
    top, bottom = max(top, gap), min(bottom, -gap)
    bm = bmesh.new()
    try:
        for edge, back in ((top, math.radians(115)), (bottom, math.radians(-100))):
            _add_rings(bm, _lid_rings((lo + hi) / 2, r, axes, edge, back, thickness))
        return _finish(ctx, bm, "eyelids")
    finally:
        bm.free()


def _hang(target: Any, origin: Vector, fwd: Vector, clearance: float) -> float | None:
    """How far forward of `origin` the target's surface is."""
    start = target.matrix_world.inverted() @ (origin + fwd * 100.0)
    aim = (target.matrix_world.inverted().to_3x3() @ -fwd).normalized()
    hit, loc, _n, _i = target.ray_cast(start, aim)
    if not hit:
        return None
    return (target.matrix_world @ loc - origin).dot(fwd) + clearance


def op_necktie(
    ctx: BatchContext,
    pos: Any = (0, 0, 0),
    length: float = 0.45,
    width: float = 0.085,
    look: Any = (0, -1, 0),
    drape: Any = None,
    swing: float = 0.0,
) -> Shape:
    """Knot, dimple and tapered blade in one solid. `pos` is the top of the knot."""
    require_flag(ctx.config, "module_mesh_uv", "necktie")
    top = _parse_vec3(pos, "pos")
    fwd, side, _up = _frame(look)
    fwd = Vector((fwd.x, fwd.y, 0)).normalized()
    wide = _unit(width, "width", 0.001, 100)
    long = _unit(length, "length", wide * 2, 1000)
    sway = _unit(swing, "swing", -long, long)
    target = _resolve_mesh_obj(ctx, drape, "necktie drape")[1] if drape is not None else None
    bpy.context.view_layer.update()

    knot_h, knot_w = wide * 0.55, wide * 0.62
    thick = wide * 0.075
    down = Vector((0, 0, -1))
    n = 24

    def surface(z: float, last: float) -> float:
        if target is None:
            return 0.0
        found = _hang(target, top + down * z, fwd, thick * 1.2)
        # below the hem cloth hangs straight down
        return last if found is None else found

    # blade
    stations = 44
    start = knot_h * 0.72
    rings, lean = [], surface(start, 0.0)
    for i in range(stations):
        t = i / (stations - 1)
        z = start + (long - start) * t
        lean = surface(z, lean)
        body = 0.42 + 0.58 * min(1.0, t / 0.8) ** 0.8
        tip_at = (long - wide * 0.5 - start) / (long - start)
        if t > tip_at:
            body *= max(0.03, 1 - (t - tip_at) / (1 - tip_at))
        half = wide / 2 * body
        dimple = thick * 1.5 * math.exp(-t / 0.12)
        fade = max(0.25, min(1.0, half / (wide * 0.2)))
        mid = top + down * z + side * (sway * t * t)
        ring = []
        for k in range(n):
            a = 2 * math.pi * k / n
            x = math.cos(a)
            depth = thick * fade * math.copysign(abs(math.sin(a)) ** 0.6, math.sin(a))
            if math.sin(a) > 0:
                depth -= dimple * math.exp(-((x / 0.3) ** 2)) * fade * 0.6
            depth += dimple * 0.5 * x * x
            ring.append(mid + side * (half * x) + fwd * (lean + depth))
        rings.append(ring)

    # knot, wide at the collar and tucked in where the blade leaves it
    knot = []
    base = surface(knot_h * 0.5, 0.0)
    rows = 13
    for i in range(rows):
        t = i / (rows - 1)
        puff = math.sin(math.pi * (0.12 + 0.76 * t)) ** 0.5
        half = knot_w / 2 * (1.0 - 0.38 * t) * (0.75 + 0.25 * puff)
        deep = wide * 0.17 * puff
        skew = wide * 0.035 * (t - 0.5)
        mid = top + down * (knot_h * t) + side * skew
        ring = []
        for k in range(n):
            a = 2 * math.pi * k / n
            x, y = math.cos(a), math.sin(a)
            ring.append(
                mid
                + side * (half * math.copysign(abs(x) ** 0.75, x))
                + fwd * (base + deep * 0.6 + deep * math.copysign(abs(y) ** 0.75, y))
            )
        knot.append(ring)

    parts = []
    for part in (rings, knot):
        bm = bmesh.new()
        try:
            _add_rings(bm, part)
            parts.append(_finish(ctx, bm, "necktie"))
        finally:
            bm.free()
    return boolean_op(ctx, "UNION", parts[0], parts[1])
