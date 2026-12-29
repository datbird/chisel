"""Chisel placement and transform helpers (world-space baked into vertices)."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .runtime import (
    BatchContext,
    GeometryError,
    Shape,
    _mesh_bbox_local,
    replace_mesh_from_bmesh,
)


def _translate_shape(ctx: BatchContext, shape: Shape, delta: Vector) -> Shape:
    obj = shape.ensure_linked()
    if delta.length <= 1e-12:
        return shape
    if obj.type != "MESH" or obj.data is None:
        obj.location = obj.location + delta
        bpy.context.view_layer.update()
        ctx.record_changed(obj.name)
        return shape
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.translate(bm, verts=bm.verts, vec=delta)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_at(
    ctx: BatchContext,
    shape: Shape,
    *args: Any,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    x0: float | None = None,
    x1: float | None = None,
    y0: float | None = None,
    y1: float | None = None,
    z0: float | None = None,
    z1: float | None = None,
) -> Shape:
    if args:
        if len(args) == 1 and isinstance(args[0], (tuple, list)) and len(args[0]) == 3:
            if any(v is not None for v in (x, y, z, x0, x1, y0, y1, z0, z1)):
                raise ValueError("at() cannot mix positional coordinates with keyword bounds")
            px, py, pz = args[0]
            x, y, z = float(px), float(py), float(pz)
        elif len(args) == 3:
            if any(v is not None for v in (x, y, z, x0, x1, y0, y1, z0, z1)):
                raise ValueError("at() cannot mix positional coordinates with keyword bounds")
            px, py, pz = args
            x, y, z = float(px), float(py), float(pz)
        elif len(args) == 2:
            if any(v is not None for v in (x, x0, x1, y, y0, y1)):
                raise ValueError("at() received conflicting X/Y specifications")
            x, y = float(args[0]), float(args[1])
        elif len(args) == 1:
            if any(v is not None for v in (x, x0, x1)):
                raise ValueError("at() received conflicting X specifications")
            x = float(args[0])
        else:
            raise ValueError("at() accepts (x, y, z), (x, y, z0=...), ((x, y, z)), or keyword coordinates")

    if sum(v is not None for v in (x, x0, x1)) > 1:
        raise ValueError("at() received conflicting X specifications")
    if sum(v is not None for v in (y, y0, y1)) > 1:
        raise ValueError("at() received conflicting Y specifications")
    if sum(v is not None for v in (z, z0, z1)) > 1:
        raise ValueError("at() received conflicting Z specifications")

    shape.ensure_linked()
    bmin, bmax = shape.bbox
    cx, cy, cz = shape.center

    dx = 0.0
    if x is not None:
        dx = float(x) - cx
    elif x0 is not None:
        dx = float(x0) - bmin[0]
    elif x1 is not None:
        dx = float(x1) - bmax[0]

    dy = 0.0
    if y is not None:
        dy = float(y) - cy
    elif y0 is not None:
        dy = float(y0) - bmin[1]
    elif y1 is not None:
        dy = float(y1) - bmax[1]

    dz = 0.0
    if z is not None:
        dz = float(z) - cz
    elif z0 is not None:
        dz = float(z0) - bmin[2]
    elif z1 is not None:
        dz = float(z1) - bmax[2]

    return _translate_shape(ctx, shape, Vector((dx, dy, dz)))


def op_on(ctx: BatchContext, shape: Shape, target: Shape) -> Shape:
    if not isinstance(target, Shape):
        raise TypeError("on() requires a target Shape")
    shape.ensure_linked()
    s_bmin, _ = shape.bbox
    scx, scy, _ = shape.center
    _, t_bmax = target.bbox
    tcx, tcy, _ = target.center
    return _translate_shape(
        ctx,
        shape,
        Vector((tcx - scx, tcy - scy, t_bmax[2] - s_bmin[2])),
    )


def _axis_coord(bmin: tuple[float, float, float], bmax: tuple[float, float, float], axis_idx: int, mode: str) -> float:
    if mode == "min":
        return bmin[axis_idx]
    if mode == "center":
        return (bmin[axis_idx] + bmax[axis_idx]) * 0.5
    if mode == "max":
        return bmax[axis_idx]
    raise ValueError(f"align mode must be 'min', 'center', or 'max', got {mode!r}")


def op_align(
    ctx: BatchContext,
    shape: Shape,
    target: Shape,
    x: str | None = None,
    y: str | None = None,
    z: str | None = None,
) -> Shape:
    if not isinstance(target, Shape):
        raise TypeError("align() requires a target Shape")
    shape.ensure_linked()
    s_min, s_max = shape.bbox
    t_min, t_max = target.bbox
    dx = _axis_coord(t_min, t_max, 0, x) - _axis_coord(s_min, s_max, 0, x) if x is not None else 0.0
    dy = _axis_coord(t_min, t_max, 1, y) - _axis_coord(s_min, s_max, 1, y) if y is not None else 0.0
    dz = _axis_coord(t_min, t_max, 2, z) - _axis_coord(s_min, s_max, 2, z) if z is not None else 0.0
    return _translate_shape(ctx, shape, Vector((dx, dy, dz)))


def op_gap(
    ctx: BatchContext,
    shape: Shape,
    target: Shape,
    d: float,
    axis: str = "+x",
) -> Shape:
    if not isinstance(target, Shape):
        raise TypeError("gap() requires a target Shape")
    dist = float(d)
    ax = axis.strip().lower() if isinstance(axis, str) else ""
    if ax not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError(f"gap axis must be +x/-x/+y/-y/+z/-z, got {axis!r}")

    shape.ensure_linked()
    s_min, s_max = shape.bbox
    t_min, t_max = target.bbox
    delta = Vector((0.0, 0.0, 0.0))
    if ax == "+x":
        delta.x = (t_max[0] + dist) - s_min[0]
    elif ax == "-x":
        delta.x = (t_min[0] - dist) - s_max[0]
    elif ax == "+y":
        delta.y = (t_max[1] + dist) - s_min[1]
    elif ax == "-y":
        delta.y = (t_min[1] - dist) - s_max[1]
    elif ax == "+z":
        delta.z = (t_max[2] + dist) - s_min[2]
    elif ax == "-z":
        delta.z = (t_min[2] - dist) - s_max[2]
    return _translate_shape(ctx, shape, delta)


def op_place(
    ctx: BatchContext,
    shape: Shape,
    pts: list[Any] | tuple[Any, ...],
    inset: float = 0.0,
) -> Shape:
    if not isinstance(pts, (list, tuple)) or len(pts) == 0:
        raise ValueError("place() requires a non-empty list of points")

    parsed: list[tuple[float, float, float | None]] = []
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) not in (2, 3):
            raise ValueError(f"place() point must be (x, y) or (x, y, z), got {pt!r}")
        if len(pt) == 2:
            parsed.append((float(pt[0]), float(pt[1]), None))
        else:
            parsed.append((float(pt[0]), float(pt[1]), float(pt[2])))

    has_z = all(p[2] is not None for p in parsed)
    if any(p[2] is not None for p in parsed) and not has_z:
        raise ValueError("place() cannot mix 2D and 3D points")

    move_z = False
    if has_z:
        zs = [p[2] for p in parsed if p[2] is not None]
        move_z = (max(zs) - min(zs)) > 1e-6

    inset_val = float(inset)
    xs = [p[0] for p in parsed]
    ys = [p[1] for p in parsed]
    cx_pts = (min(xs) + max(xs)) * 0.5
    cy_pts = (min(ys) + max(ys)) * 0.5

    targets: list[tuple[float, float, float | None]] = []
    for px, py, pz in parsed:
        if inset_val != 0.0:
            if px > cx_pts + 1e-9:
                px -= inset_val
            elif px < cx_pts - 1e-9:
                px += inset_val
            if py > cy_pts + 1e-9:
                py -= inset_val
            elif py < cy_pts - 1e-9:
                py += inset_val
        targets.append((px, py, pz))

    tmpl_name = shape.name
    shape.ensure_linked()
    cached_mesh = shape.consume()
    bmin, bmax = _mesh_bbox_local(cached_mesh)
    tmpl_cx = (bmin[0] + bmax[0]) * 0.5
    tmpl_cy = (bmin[1] + bmax[1]) * 0.5
    tmpl_cz = (bmin[2] + bmax[2]) * 0.5

    combined = bmesh.new()
    try:
        for tx, ty, tz in targets:
            tmp_bm = bmesh.new()
            try:
                tmp_bm.from_mesh(cached_mesh)
                dx = tx - tmpl_cx
                dy = ty - tmpl_cy
                dz = (tz - tmpl_cz) if (move_z and tz is not None) else 0.0
                bmesh.ops.translate(tmp_bm, verts=tmp_bm.verts, vec=Vector((dx, dy, dz)))
                tmp_mesh = bpy.data.meshes.new("_chisel_place_tmp")
                try:
                    tmp_bm.to_mesh(tmp_mesh)
                    combined.from_mesh(tmp_mesh)
                finally:
                    bpy.data.meshes.remove(tmp_mesh)
            finally:
                tmp_bm.free()

        out_mesh = bpy.data.meshes.new(f"{tmpl_name}_placed")
        for m in cached_mesh.materials:
            out_mesh.materials.append(m)
        combined.normal_update()
        combined.to_mesh(out_mesh)
        out_mesh.update()
        ctx.temp_meshes.add(out_mesh)
        out_obj = bpy.data.objects.new(f"{tmpl_name}_placed", out_mesh)
        out_obj.matrix_world = Matrix.Identity(4)
        bpy.context.scene.collection.objects.link(out_obj)
        return Shape(out_obj, btype=shape.btype, ctx=ctx)
    finally:
        combined.free()


def op_rot(
    ctx: BatchContext,
    shape: Shape,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
) -> Shape:
    obj = shape.ensure_linked()
    rot_euler = Euler((math.radians(float(x)), math.radians(float(y)), math.radians(float(z))), "XYZ")
    if obj.type != "MESH" or obj.data is None:
        rot_3 = rot_euler.to_matrix()
        mode = obj.rotation_mode if len(obj.rotation_mode) == 3 else "XYZ"
        obj.rotation_euler = (rot_3 @ obj.rotation_euler.to_matrix()).to_euler(mode)
        bpy.context.view_layer.update()
        ctx.record_changed(obj.name)
        return shape
    cx, cy, cz = shape.center
    pivot = Vector((cx, cy, cz))
    rot_mat = rot_euler.to_matrix().to_4x4()
    xform = Matrix.Translation(pivot) @ rot_mat @ Matrix.Translation(-pivot)

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()


def op_scale(
    ctx: BatchContext,
    shape: Shape,
    x: float = 1.0,
    y: float | None = None,
    z: float | None = None,
) -> Shape:
    obj = shape.ensure_linked()
    sx = float(x)
    if y is None and z is None:
        sy = sz = sx
    else:
        sy = float(1.0 if y is None else y)
        sz = float(1.0 if z is None else z)
    if abs(sx) <= 1e-9 or abs(sy) <= 1e-9 or abs(sz) <= 1e-9:
        raise ValueError("scale factors must be non-zero")
    if obj.type != "MESH" or obj.data is None:
        obj.scale = Vector((obj.scale.x * sx, obj.scale.y * sy, obj.scale.z * sz))
        bpy.context.view_layer.update()
        ctx.record_changed(obj.name)
        return shape

    cx, cy, cz = shape.center
    pivot = Vector((cx, cy, cz))
    scale_mat = Matrix.Diagonal((sx, sy, sz, 1.0))
    xform = Matrix.Translation(pivot) @ scale_mat @ Matrix.Translation(-pivot)

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        if sx * sy * sz < 0.0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shape, bm)
        return shape
    finally:
        bm.free()
