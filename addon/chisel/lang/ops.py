"""Chisel primitives and mesh operations."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import select
from .runtime import (
    BatchContext,
    GeometryError,
    Shape,
    check_bmesh_manifold,
    create_mesh_object,
    evaluate_modifier_to_mesh,
    replace_mesh_from_bmesh,
)


def _axis_rotation_matrix(axis: str) -> Matrix:
    ax = axis.lower()
    if ax == "z":
        return Matrix.Identity(4)
    if ax == "x":
        return Matrix.Rotation(math.pi * 0.5, 4, "Y")
    if ax == "y":
        return Matrix.Rotation(-math.pi * 0.5, 4, "X")
    raise ValueError(f"invalid axis '{axis}'; expected 'x', 'y', or 'z'")


def _positive(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return f


def _nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return f


def _srgb_to_linear(c: float) -> float:
    """Convert a single 0..1 sRGB channel value to Blender linear RGB (IEC 61966-2-1)."""
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _parse_color(color: Any) -> tuple[float, float, float, float]:
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) == 6:
            r = _srgb_to_linear(int(s[0:2], 16) / 255.0)
            g = _srgb_to_linear(int(s[2:4], 16) / 255.0)
            b = _srgb_to_linear(int(s[4:6], 16) / 255.0)
            return (r, g, b, 1.0)
        if len(s) == 8:
            r = _srgb_to_linear(int(s[0:2], 16) / 255.0)
            g = _srgb_to_linear(int(s[2:4], 16) / 255.0)
            b = _srgb_to_linear(int(s[4:6], 16) / 255.0)
            a = int(s[6:8], 16) / 255.0
            return (r, g, b, a)
        raise ValueError(f"invalid hex color '{color}'")
    if isinstance(color, (tuple, list)):
        if len(color) == 3:
            return (float(color[0]), float(color[1]), float(color[2]), 1.0)
        if len(color) == 4:
            return (float(color[0]), float(color[1]), float(color[2]), float(color[3]))
    raise ValueError(f"invalid color {color!r}")


def _apply_angle_smooth(bm: bmesh.types.BMesh, angle_deg: float = 35.0) -> None:
    """Smooth curved faces while keeping edges sharper than angle_deg crisp (4.2 & 5.3)."""
    bm.normal_update()
    deg = max(0.0, min(180.0, float(angle_deg)))
    thresh = math.radians(deg)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            n0 = e.link_faces[0].normal
            n1 = e.link_faces[1].normal
            e.smooth = (
                n0.length > 1e-8 and n1.length > 1e-8 and n0.angle(n1, 0.0) <= thresh
            )
        else:
            e.smooth = False
    for f in bm.faces:
        f.smooth = (deg >= 180.0) or any(e.smooth for e in f.edges)


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def prim_box(
    ctx: BatchContext,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    *,
    w: float | None = None,
    d: float | None = None,
    h: float | None = None,
) -> Shape:
    dx = x if x is not None else w
    dy = y if y is not None else d
    dz = z if z is not None else h
    if dx is None:
        raise ValueError("box requires at least one dimension")
    if dy is None and dz is None:
        dy = dz = dx
    elif dy is None or dz is None:
        raise ValueError("box takes 1 or 3 dimensions (x[, y, z])")

    sx = _positive(dx, "x")
    sy = _positive(dy, "y")
    sz = _positive(dz, "z")

    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x *= sx
            v.co.y *= sy
            v.co.z *= sz
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return create_mesh_object(ctx, ctx.next_name("box"), bm, btype="solid")
    finally:
        bm.free()


def prim_cyl(
    ctx: BatchContext,
    r: float | None = None,
    h: float | None = None,
    segs: int = 48,
    axis: str = "z",
    *,
    radius: float | None = None,
    height: float | None = None,
) -> Shape:
    rv = _positive(r if r is not None else radius, "r")
    hv = _positive(h if h is not None else height, "h")
    if isinstance(segs, bool) or not isinstance(segs, int) or segs < 3:
        raise ValueError(f"segs must be an integer >= 3, got {segs}")
    rot_mat = _axis_rotation_matrix(axis)

    bm = bmesh.new()
    try:
        hz = hv * 0.5
        bot_ring = []
        top_ring = []
        for k in range(segs):
            theta = (2.0 * math.pi * k) / segs
            cx = rv * math.cos(theta)
            cy = rv * math.sin(theta)
            bot_ring.append(bm.verts.new((cx, cy, -hz)))
            top_ring.append(bm.verts.new((cx, cy, hz)))

        for k in range(segs):
            kn = (k + 1) % segs
            bm.faces.new((bot_ring[k], bot_ring[kn], top_ring[kn], top_ring[k]))
        bm.faces.new(list(reversed(bot_ring)))
        bm.faces.new(top_ring)

        if axis.lower() != "z":
            bmesh.ops.transform(bm, matrix=rot_mat, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_angle_smooth(bm)
        return create_mesh_object(ctx, ctx.next_name("cyl"), bm, btype="solid")
    finally:
        bm.free()


def prim_cone(
    ctx: BatchContext,
    r1: float,
    r2: float,
    h: float,
    segs: int = 48,
    axis: str = "z",
) -> Shape:
    rv1 = _nonneg(r1, "r1")
    rv2 = _nonneg(r2, "r2")
    if rv1 == 0.0 and rv2 == 0.0:
        raise ValueError("cone r1 and r2 cannot both be 0")
    hv = _positive(h, "h")
    if isinstance(segs, bool) or not isinstance(segs, int) or segs < 3:
        raise ValueError(f"segs must be an integer >= 3, got {segs}")
    rot_mat = _axis_rotation_matrix(axis)

    bm = bmesh.new()
    try:
        hz = hv * 0.5
        bot_pole = bm.verts.new((0.0, 0.0, -hz)) if rv1 <= 1e-8 else None
        top_pole = bm.verts.new((0.0, 0.0, hz)) if rv2 <= 1e-8 else None
        bot_ring = (
            [
                bm.verts.new((rv1 * math.cos(2.0 * math.pi * k / segs), rv1 * math.sin(2.0 * math.pi * k / segs), -hz))
                for k in range(segs)
            ]
            if bot_pole is None
            else None
        )
        top_ring = (
            [
                bm.verts.new((rv2 * math.cos(2.0 * math.pi * k / segs), rv2 * math.sin(2.0 * math.pi * k / segs), hz))
                for k in range(segs)
            ]
            if top_pole is None
            else None
        )

        if bot_pole is not None and top_ring is not None:
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((bot_pole, top_ring[kn], top_ring[k]))
            bm.faces.new(top_ring)
        elif top_pole is not None and bot_ring is not None:
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((bot_ring[k], bot_ring[kn], top_pole))
            bm.faces.new(list(reversed(bot_ring)))
        elif bot_ring is not None and top_ring is not None:
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((bot_ring[k], bot_ring[kn], top_ring[kn], top_ring[k]))
            bm.faces.new(list(reversed(bot_ring)))
            bm.faces.new(top_ring)

        if axis.lower() != "z":
            bmesh.ops.transform(bm, matrix=rot_mat, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_angle_smooth(bm)
        return create_mesh_object(ctx, ctx.next_name("cone"), bm, btype="solid")
    finally:
        bm.free()


def prim_sphere(
    ctx: BatchContext,
    r: float,
    segs: int = 32,
    rings: int = 16,
) -> Shape:
    rv = _positive(r, "r")
    if isinstance(segs, bool) or not isinstance(segs, int) or segs < 3:
        raise ValueError(f"segs must be >= 3, got {segs}")
    if isinstance(rings, bool) or not isinstance(rings, int) or rings < 3:
        raise ValueError(f"rings must be >= 3, got {rings}")

    bm = bmesh.new()
    try:
        bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=rv)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_angle_smooth(bm)
        return create_mesh_object(ctx, ctx.next_name("sphere"), bm, btype="solid")
    finally:
        bm.free()


def prim_torus(
    ctx: BatchContext,
    R: float,
    r: float,
    segs: int = 48,
    minor_segs: int = 24,
    axis: str = "z",
) -> Shape:
    major_r = _positive(R, "R")
    minor_r = _positive(r, "r")
    if minor_r >= major_r:
        raise ValueError(f"torus minor radius r ({minor_r}) must be < major radius R ({major_r})")
    if isinstance(segs, bool) or not isinstance(segs, int) or segs < 3:
        raise ValueError(f"segs must be >= 3, got {segs}")
    if isinstance(minor_segs, bool) or not isinstance(minor_segs, int) or minor_segs < 3:
        raise ValueError(f"minor_segs must be >= 3, got {minor_segs}")
    rot_mat = _axis_rotation_matrix(axis)

    bm = bmesh.new()
    try:
        rings: list[list[bmesh.types.BMVert]] = []
        for i in range(segs):
            u = (2.0 * math.pi * i) / segs
            cu, su = math.cos(u), math.sin(u)
            ring: list[bmesh.types.BMVert] = []
            for j in range(minor_segs):
                v = (2.0 * math.pi * j) / minor_segs
                rad = major_r + minor_r * math.cos(v)
                ring.append(bm.verts.new((rad * cu, rad * su, minor_r * math.sin(v))))
            rings.append(ring)

        for i in range(segs):
            inext = (i + 1) % segs
            for j in range(minor_segs):
                jnext = (j + 1) % minor_segs
                bm.faces.new(
                    (
                        rings[i][j],
                        rings[inext][j],
                        rings[inext][jnext],
                        rings[i][jnext],
                    )
                )

        if axis.lower() != "z":
            bmesh.ops.transform(bm, matrix=rot_mat, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_angle_smooth(bm)
        return create_mesh_object(ctx, ctx.next_name("torus"), bm, btype="solid")
    finally:
        bm.free()


def prim_plane(ctx: BatchContext, x: float, y: float | None = None) -> Shape:
    sx = _positive(x, "x")
    sy = _positive(x if y is None else y, "y")
    hx, hy = sx * 0.5, sy * 0.5

    bm = bmesh.new()
    try:
        verts = [
            bm.verts.new((-hx, -hy, 0.0)),
            bm.verts.new((hx, -hy, 0.0)),
            bm.verts.new((hx, hy, 0.0)),
            bm.verts.new((-hx, hy, 0.0)),
        ]
        bm.faces.new(verts)
        bm.normal_update()
        return create_mesh_object(ctx, ctx.next_name("plane"), bm, btype="sheet")
    finally:
        bm.free()


def prim_profile(ctx: BatchContext, pts: list[Any]) -> Shape:
    if not isinstance(pts, (list, tuple)) or len(pts) < 3:
        raise ValueError("profile requires at least 3 (x, y) points")
    coords: list[tuple[float, float]] = []
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            raise ValueError(f"invalid profile point {pt!r}")
        coords.append((float(pt[0]), float(pt[1])))
    if len(coords) >= 2 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) < 1e-7:
        coords.pop()
    if len(coords) < 3:
        raise ValueError("profile requires at least 3 distinct points")

    area2 = 0.0
    for i, (x0, y0) in enumerate(coords):
        x1, y1 = coords[(i + 1) % len(coords)]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) < 1e-12:
        raise ValueError("profile polygon has zero area")
    if area2 < 0.0:
        coords.reverse()

    bm = bmesh.new()
    try:
        verts = [bm.verts.new((px, py, 0.0)) for px, py in coords]
        bm.faces.new(verts)
        bm.normal_update()
        return create_mesh_object(ctx, ctx.next_name("profile"), bm, btype="sheet")
    finally:
        bm.free()


def prim_revolve(
    ctx: BatchContext,
    pts: list[Any],
    segs: int = 64,
    angle: float = 360.0,
) -> Shape:
    if not isinstance(pts, (list, tuple)) or len(pts) < 2:
        raise ValueError("revolve requires at least 2 (r, z) points")
    if isinstance(segs, bool) or not isinstance(segs, int) or segs < 3:
        raise ValueError(f"segs must be >= 3, got {segs}")
    ang_deg = float(angle)
    if not math.isfinite(ang_deg) or ang_deg <= 0.0 or ang_deg > 360.0:
        raise ValueError(f"angle must be in (0, 360], got {angle}")

    cleaned: list[tuple[float, float]] = []
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"revolve point must be (r, z), got {pt!r}")
        r, z = float(pt[0]), float(pt[1])
        if r < -1e-6:
            raise ValueError(f"revolve radius r must be >= 0, got {r}")
        if r < 0.0:
            r = 0.0
        if cleaned and math.hypot(r - cleaned[-1][0], z - cleaned[-1][1]) < 1e-7:
            continue
        cleaned.append((r, z))

    if len(cleaned) < 2:
        raise ValueError("revolve requires at least 2 distinct points")

    axis_tol = 1e-6
    is_full = abs(ang_deg - 360.0) <= 1e-5
    axis_to_axis = cleaned[0][0] <= axis_tol and cleaned[-1][0] <= axis_tol

    if not axis_to_axis:
        if math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 1e-7:
            cleaned.pop()
        if len(cleaned) < 3:
            raise ValueError("closed revolve cross-section requires at least 3 distinct points")

    bm = bmesh.new()
    try:
        if is_full:
            angles = [(2.0 * math.pi * k) / segs for k in range(segs)]
            slices: list[bmesh.types.BMVert | list[bmesh.types.BMVert]] = []
            for r, z in cleaned:
                if r <= axis_tol:
                    slices.append(bm.verts.new((0.0, 0.0, z)))
                else:
                    slices.append(
                        [bm.verts.new((r * math.cos(t), r * math.sin(t), z)) for t in angles]
                    )

            seg_pairs = list(zip(slices, slices[1:]))
            if not axis_to_axis:
                seg_pairs.append((slices[-1], slices[0]))

            for a, b in seg_pairs:
                if not isinstance(a, list) and not isinstance(b, list):
                    continue
                if not isinstance(a, list) and isinstance(b, list):
                    for k in range(segs):
                        kn = (k + 1) % segs
                        bm.faces.new((a, b[k], b[kn]))
                elif isinstance(a, list) and not isinstance(b, list):
                    for k in range(segs):
                        kn = (k + 1) % segs
                        bm.faces.new((a[k], b, a[kn]))
                else:
                    assert isinstance(a, list) and isinstance(b, list)
                    for k in range(segs):
                        kn = (k + 1) % segs
                        bm.faces.new((a[k], a[kn], b[kn], b[k]))
        else:
            max_rad = math.radians(ang_deg)
            angles = [(max_rad * k) / segs for k in range(segs + 1)]
            slices_p: list[bmesh.types.BMVert | list[bmesh.types.BMVert]] = []
            for r, z in cleaned:
                if r <= axis_tol:
                    slices_p.append(bm.verts.new((0.0, 0.0, z)))
                else:
                    slices_p.append(
                        [bm.verts.new((r * math.cos(t), r * math.sin(t), z)) for t in angles]
                    )

            seg_pairs_p = list(zip(slices_p, slices_p[1:]))
            if not axis_to_axis:
                seg_pairs_p.append((slices_p[-1], slices_p[0]))

            for a, b in seg_pairs_p:
                if not isinstance(a, list) and not isinstance(b, list):
                    continue
                if not isinstance(a, list) and isinstance(b, list):
                    for k in range(segs):
                        bm.faces.new((a, b[k], b[k + 1]))
                elif isinstance(a, list) and not isinstance(b, list):
                    for k in range(segs):
                        bm.faces.new((a[k], b, a[k + 1]))
                else:
                    assert isinstance(a, list) and isinstance(b, list)
                    for k in range(segs):
                        bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))

            start_cap = [s if not isinstance(s, list) else s[0] for s in slices_p]
            end_cap = [s if not isinstance(s, list) else s[-1] for s in slices_p]
            if len(start_cap) >= 3:
                bm.faces.new(start_cap)
            if len(end_cap) >= 3:
                bm.faces.new(list(reversed(end_cap)))

        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        degen = [f for f in bm.faces if len(set(f.verts)) < 3 or f.calc_area() < 1e-12]
        if degen:
            bmesh.ops.delete(bm, geom=degen, context="FACES")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        ok, reason = check_bmesh_manifold(bm)
        if not ok:
            raise GeometryError(f"revolve produced non-manifold mesh ({reason})")
        _apply_angle_smooth(bm)
        return create_mesh_object(ctx, ctx.next_name("revolve"), bm, btype="solid")
    finally:
        bm.free()


def prim_tube(
    ctx: BatchContext,
    pts: list[Any],
    r: float | list[float] | tuple[float, ...],
    segs: int = 24,
    smooth: int = 0,
    cap: bool = True,
) -> Shape:
    if isinstance(r, (list, tuple)):
        if len(r) < 2:
            raise ValueError("tube radius list must have at least 2 positive values")
        r_profile = [_positive(v, "r") for v in r]
    else:
        r_profile = [_positive(r, "r")]
    if isinstance(segs, bool) or not isinstance(segs, int) or segs < 3:
        raise ValueError(f"segs must be >= 3, got {segs}")
    if isinstance(smooth, bool) or not isinstance(smooth, int) or smooth < 0:
        raise ValueError(f"smooth must be an integer >= 0, got {smooth}")
    if not isinstance(pts, (list, tuple)) or len(pts) < 2:
        raise ValueError("tube requires at least 2 (x, y, z) points")

    path: list[Vector] = []
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) != 3:
            raise ValueError(f"tube point must be (x, y, z), got {pt!r}")
        vec = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
        if not path or (vec - path[-1]).length > 1e-7:
            path.append(vec)
    if len(path) < 2:
        raise ValueError("tube requires at least 2 distinct points")

    # Endpoint-preserving Chaikin corner cutting.
    for _ in range(smooth):
        refined = [path[0]]
        for a, b in zip(path, path[1:]):
            refined.append(a * 0.75 + b * 0.25)
            refined.append(a * 0.25 + b * 0.75)
        refined.append(path[-1])
        deduped = [refined[0]]
        for p in refined[1:]:
            if (p - deduped[-1]).length > 1e-7:
                deduped.append(p)
        path = deduped

    n_pts = len(path)
    tangents: list[Vector] = []
    for i in range(n_pts):
        if i == 0:
            t = (path[1] - path[0]).normalized()
        elif i == n_pts - 1:
            t = (path[-1] - path[-2]).normalized()
        else:
            t_in = (path[i] - path[i - 1]).normalized()
            t_out = (path[i + 1] - path[i]).normalized()
            t_sum = t_in + t_out
            t = t_sum.normalized() if t_sum.length > 1e-7 else t_out
        tangents.append(t)

    # Parallel-transport rotation-minimizing frames along the polyline.
    ref = Vector((0.0, 0.0, 1.0)) if abs(tangents[0].z) < 0.9 else Vector((1.0, 0.0, 0.0))
    normals: list[Vector] = []
    binormals: list[Vector] = []
    n0 = (ref - tangents[0] * ref.dot(tangents[0])).normalized()
    b0 = tangents[0].cross(n0).normalized()
    normals.append(n0)
    binormals.append(b0)

    for i in range(1, n_pts):
        q = tangents[i - 1].rotation_difference(tangents[i])
        ni = q @ normals[-1]
        ni = ni - tangents[i] * ni.dot(tangents[i])
        if ni.length < 1e-7:
            alt = Vector((0.0, 0.0, 1.0)) if abs(tangents[i].z) < 0.9 else Vector((1.0, 0.0, 0.0))
            ni = (alt - tangents[i] * alt.dot(tangents[i])).normalized()
        else:
            ni.normalize()
        bi = tangents[i].cross(ni).normalized()
        normals.append(ni)
        binormals.append(bi)

    # Sample radius smoothly by normalized arc length along the refined path.
    cum_len = [0.0]
    for a, b in zip(path, path[1:]):
        cum_len.append(cum_len[-1] + (b - a).length)
    total_len = cum_len[-1] if cum_len[-1] > 1e-12 else 1.0

    def _radius_at(idx: int) -> float:
        if len(r_profile) == 1:
            return r_profile[0]
        u = (cum_len[idx] / total_len) * (len(r_profile) - 1)
        lo = int(math.floor(u))
        hi = min(len(r_profile) - 1, lo + 1)
        frac = u - lo
        return r_profile[lo] * (1.0 - frac) + r_profile[hi] * frac

    bm = bmesh.new()
    try:
        rings: list[list[bmesh.types.BMVert]] = []
        for i, center in enumerate(path):
            ni = normals[i]
            bi = binormals[i]
            ri = _radius_at(i)
            ring: list[bmesh.types.BMVert] = []
            for k in range(segs):
                theta = (2.0 * math.pi * k) / segs
                offset = ni * (ri * math.cos(theta)) + bi * (ri * math.sin(theta))
                ring.append(bm.verts.new(center + offset))
            rings.append(ring)

        for i in range(n_pts - 1):
            r0 = rings[i]
            r1 = rings[i + 1]
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

        if cap:
            bm.faces.new(list(reversed(rings[0])))
            bm.faces.new(rings[-1])

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_angle_smooth(bm)
        return create_mesh_object(ctx, ctx.next_name("tube"), bm, btype="solid" if cap else "sheet")
    finally:
        bm.free()


# ---------------------------------------------------------------------------
# Mesh Ops
# ---------------------------------------------------------------------------


def op_bevel(
    ctx: BatchContext,
    shape: Shape,
    sel: Any,
    d: float | None = None,
    segs: int = 1,
    *,
    width: float | None = None,
    segments: int | None = None,
) -> Shape:
    dist = _positive(d if d is not None else width, "d")
    seg_val = segments if segments is not None else segs
    if isinstance(seg_val, bool) or not isinstance(seg_val, int) or seg_val < 1:
        raise ValueError(f"segs must be an integer >= 1, got {seg_val}")

    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"bevel requires a MESH object, got '{obj.name}'")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        target_edges = select.resolve_edges(bm, sel, shape)
        bmesh.ops.bevel(
            bm,
            geom=target_edges,
            offset=dist,
            offset_type="OFFSET",
            segments=seg_val,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_shell(
    ctx: BatchContext,
    shape: Shape,
    d: float,
    open: Any = None,
    floor: float | None = None,
) -> Shape:
    thickness = _positive(d, "d")
    floor_val = _positive(floor, "floor") if floor is not None else None
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"shell requires a MESH object, got '{obj.name}'")

    bmin_orig, bmax_orig = shape.bbox
    is_open_top = open is not None and (
        open is select.SEL_TOP
        or (isinstance(open, select.Selector) and open.kind == "top")
        or open == "top"
    )

    if open is not None:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            open_faces = select.resolve_faces(bm, open, shape)
            bmesh.ops.delete(bm, geom=open_faces, context="FACES")
            replace_mesh_from_bmesh(ctx, shape, bm)
        finally:
            bm.free()

    mod = obj.modifiers.new(name="_ChiselShell", type="SOLIDIFY")
    mod.thickness = thickness
    mod.offset = -1.0
    mod.use_even_offset = True
    mod.use_rim = True
    mod.use_rim_only = False
    evaluate_modifier_to_mesh(ctx, obj, mod)

    bm_post = bmesh.new()
    try:
        bm_post.from_mesh(obj.data)
        if floor_val is not None and is_open_top:
            height = bmax_orig[2] - bmin_orig[2]
            if floor_val >= height:
                raise ValueError(f"shell floor ({floor_val}) must be < height ({height})")
            expected_z = bmin_orig[2] + thickness
            tol = max(1e-3, thickness * 0.25)
            floor_verts: set[bmesh.types.BMVert] = set()
            for f in bm_post.faces:
                cz = f.calc_center_median().z
                if f.normal.z > 0.7 and abs(cz - expected_z) <= tol and cz < bmax_orig[2] - 1e-3:
                    for v in f.verts:
                        floor_verts.add(v)
            if not floor_verts:
                raise GeometryError("shell could not locate interior floor vertices to adjust")
            target_z = bmin_orig[2] + floor_val
            for v in floor_verts:
                v.co.z = target_z

        bmesh.ops.recalc_face_normals(bm_post, faces=bm_post.faces)
        ok, reason = check_bmesh_manifold(bm_post)
        if not ok:
            raise GeometryError(f"shell produced non-manifold mesh ({reason})")
        replace_mesh_from_bmesh(ctx, shape, bm_post)
    finally:
        bm_post.free()

    shape.btype = "solid"
    return shape


def op_extrude(
    ctx: BatchContext,
    shape: Shape,
    sel_or_d: Any,
    d: float | None = None,
) -> Shape:
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"extrude requires a MESH object, got '{obj.name}'")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if d is None:
            if shape.btype != "sheet":
                raise ValueError("extrude(sel, d) requires a face selector on 3D solids")
            dist = float(sel_or_d)
            if abs(dist) <= 1e-9:
                raise ValueError("extrude height must be non-zero")
            geom = list(bm.faces) + list(bm.edges) + list(bm.verts)
            ret = bmesh.ops.extrude_face_region(bm, geom=geom, use_keep_orig=True)
            verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
            bmesh.ops.translate(bm, verts=verts, vec=Vector((0.0, 0.0, dist)))
            shape.btype = "solid"
        else:
            dist = float(d)
            if abs(dist) <= 1e-9:
                raise ValueError("extrude distance must be non-zero")
            target_faces = select.resolve_faces(bm, sel_or_d, shape)
            bm.normal_update()
            avg_norm = Vector((0.0, 0.0, 0.0))
            for f in target_faces:
                avg_norm += f.normal
            if avg_norm.length < 1e-7:
                # Extrude discrete faces along their own normals when normals oppose.
                for f in list(target_faces):
                    n = f.normal.copy()
                    geom = [f] + list(f.edges) + list(f.verts)
                    ret = bmesh.ops.extrude_face_region(bm, geom=geom, use_keep_orig=False)
                    verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
                    bmesh.ops.translate(bm, verts=verts, vec=n * dist)
            else:
                avg_norm.normalize()
                f_edges = list({e for f in target_faces for e in f.edges})
                f_verts = list({v for f in target_faces for v in f.verts})
                geom = list(target_faces) + f_edges + f_verts
                ret = bmesh.ops.extrude_face_region(bm, geom=geom, use_keep_orig=False)
                verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
                bmesh.ops.translate(bm, verts=verts, vec=avg_norm * dist)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_inset(
    ctx: BatchContext,
    shape: Shape,
    sel: Any,
    d: float,
    depth: float = 0.0,
) -> Shape:
    thickness = _positive(d, "d")
    depth_val = float(depth)
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"inset requires a MESH object, got '{obj.name}'")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        target_faces = select.resolve_faces(bm, sel, shape)
        bmesh.ops.inset_region(
            bm,
            faces=target_faces,
            thickness=thickness,
            depth=depth_val,
            use_even_offset=True,
        )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_subdivide(
    ctx: BatchContext,
    shape: Shape,
    n: int = 1,
    smooth: bool = True,
) -> Shape:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or n > 6:
        raise ValueError(f"subdivide levels n must be 1..6, got {n}")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"subdivide requires a MESH object, got '{obj.name}'")

    mod = obj.modifiers.new(name="_ChiselSubsurf", type="SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK" if smooth else "SIMPLE"
    mod.levels = n
    mod.render_levels = n
    if not ctx.config.prefer_modifiers:
        evaluate_modifier_to_mesh(ctx, obj, mod)
    return shape


def op_smooth(
    ctx: BatchContext,
    shape: Shape,
    n: int = 1,
    factor: float = 0.5,
) -> Shape:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"smooth iterations n must be >= 1, got {n}")
    fac = float(factor)
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"smooth requires a MESH object, got '{obj.name}'")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        for _ in range(n):
            bmesh.ops.smooth_vert(
                bm,
                verts=bm.verts[:],
                factor=fac,
                use_axis_x=True,
                use_axis_y=True,
                use_axis_z=True,
            )
        for f in bm.faces:
            f.smooth = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_mirror(
    ctx: BatchContext,
    shape: Shape,
    axis: str = "x",
    merge: bool = True,
) -> Shape:
    ax = axis.lower() if isinstance(axis, str) else ""
    if ax not in ("x", "y", "z"):
        raise ValueError(f"mirror axis must be 'x', 'y', or 'z', got {axis!r}")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"mirror requires a MESH object, got '{obj.name}'")

    mod = obj.modifiers.new(name="_ChiselMirror", type="MIRROR")
    mod.use_axis = (ax == "x", ax == "y", ax == "z")
    mod.use_mirror_merge = bool(merge)
    if not ctx.config.prefer_modifiers:
        evaluate_modifier_to_mesh(ctx, obj, mod)
    return shape


def op_array(
    ctx: BatchContext,
    shape: Shape,
    n: int,
    offset: Any,
) -> Shape:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"array count n must be >= 1, got {n}")
    if not isinstance(offset, (tuple, list)) or len(offset) != 3:
        raise ValueError(f"array offset must be a 3-tuple (dx, dy, dz), got {offset!r}")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"array requires a MESH object, got '{obj.name}'")

    mod = obj.modifiers.new(name="_ChiselArray", type="ARRAY")
    mod.fit_type = "FIXED_COUNT"
    mod.count = n
    mod.use_relative_offset = False
    mod.use_constant_offset = True
    mod.constant_offset_displace = (float(offset[0]), float(offset[1]), float(offset[2]))
    if not ctx.config.prefer_modifiers:
        evaluate_modifier_to_mesh(ctx, obj, mod)
    return shape


def op_decimate(
    ctx: BatchContext,
    shape: Shape,
    ratio: float,
) -> Shape:
    r = float(ratio)
    if not math.isfinite(r) or r <= 0.0 or r > 1.0:
        raise ValueError(f"decimate ratio must be in (0, 1], got {ratio}")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"decimate requires a MESH object, got '{obj.name}'")

    mod = obj.modifiers.new(name="_ChiselDecimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = r
    if not ctx.config.prefer_modifiers:
        evaluate_modifier_to_mesh(ctx, obj, mod)
    return shape


def op_shade_smooth(
    ctx: BatchContext,
    shape: Shape,
    smooth: bool = True,
    angle: float = 35.0,
) -> Shape:
    """Set angle-based smooth shading (or flat shading when smooth=False) on a mesh."""
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"shade_smooth requires a MESH object, got '{obj.name}'")
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if smooth:
            _apply_angle_smooth(bm, angle_deg=float(angle))
        else:
            for e in bm.edges:
                e.smooth = False
            for f in bm.faces:
                f.smooth = False
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_mat(
    ctx: BatchContext,
    shape: Shape,
    name: str,
    color: Any = None,
    rough: float = 0.5,
    metal: float = 0.0,
) -> Shape:
    if not isinstance(name, str) or not name:
        raise ValueError("mat name must be a non-empty string")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"mat requires a MESH object, got '{obj.name}'")

    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
    material.use_nodes = True
    nt = material.node_tree
    bsdf = None
    if nt is not None:
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        from ..compat import set_bsdf_input

        if color is not None:
            set_bsdf_input(bsdf, ("Base Color", "Color"), _parse_color(color))
        set_bsdf_input(bsdf, ("Roughness",), float(rough))
        set_bsdf_input(bsdf, ("Metallic",), float(metal))

    obj.data.materials.clear()
    obj.data.materials.append(material)
    return shape


def op_parent(ctx: BatchContext, shape: Shape, parent_target: Any) -> Shape:
    obj = shape.ensure_linked()
    if isinstance(parent_target, Shape):
        p_obj = parent_target.ensure_linked()
    elif isinstance(parent_target, str):
        p_obj = bpy.context.scene.objects.get(parent_target)
        if p_obj is None:
            raise ValueError(f"parent object '{parent_target}' not found")
    else:
        raise TypeError("parent requires a Shape or object name")

    if p_obj is obj:
        raise ValueError("cannot parent an object to itself")
    obj.parent = p_obj
    obj.matrix_parent_inverse = p_obj.matrix_world.inverted()
    return shape


def op_hide(ctx: BatchContext, shape: Shape) -> Shape:
    obj = shape.ensure_linked()
    obj.hide_set(True)
    obj.hide_render = True
    return shape


def op_delete(ctx: BatchContext, target: Any, confirm: bool = True) -> None:
    if not confirm:
        raise ValueError("delete requires confirm=True")
    if isinstance(target, Shape):
        name = target.name
        ctx.request_approval("delete", f"delete object '{name}'", destructive=True)
        if target._obj is not None:
            try:
                old_mesh = target._obj.data if target._obj.type == "MESH" else None
                bpy.data.objects.remove(target._obj, do_unlink=True)
                if old_mesh is not None:
                    ctx.temp_meshes.add(old_mesh)
            except ReferenceError:
                pass
            target._obj = None
        target._cached_mesh = None
        ctx.record_changed(name)
        return
    if isinstance(target, str):
        obj = bpy.data.objects.get(target)
        if obj is None:
            raise ValueError(f"object '{target}' not found")
        ctx.request_approval("delete", f"delete object '{target}'", destructive=True)
        old_mesh = obj.data if obj.type == "MESH" else None
        bpy.data.objects.remove(obj, do_unlink=True)
        if old_mesh is not None:
            ctx.temp_meshes.add(old_mesh)
        ctx.record_changed(target)
        return
    raise TypeError("delete requires a Shape or object name")


def op_python(ctx: BatchContext, code: str) -> Any:
    if not ctx.allow_python:
        raise PermissionError("python() is disabled (allow_python=False)")
    if not isinstance(code, str):
        raise ValueError("python(code) requires a string")
    if ctx.config.python_ast_sandbox:
        from ..safety import ast_check_python

        ast_check_python(code)
    ns: dict[str, Any] = {
        "bpy": bpy,
        "bmesh": bmesh,
        "math": math,
        "Vector": Vector,
        "Matrix": Matrix,
        "Euler": Euler,
    }
    ns.update(ctx.env)
    exec(code, ns, ns)  # noqa: S102 - gated behind explicit allow_python flag
    return ns.get("result")
