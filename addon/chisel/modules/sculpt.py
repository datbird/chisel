"""Organic sculpting, lofting, metaballs, mesh deformers, and 3D typography for Chisel v2."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

from ..lang.ops import _apply_angle_smooth
from ..lang.runtime import (
    BatchContext,
    GeometryError,
    Shape,
    check_bmesh_manifold,
    create_mesh_object,
    evaluate_modifier_to_mesh,
    replace_mesh_from_bmesh,
)
from . import require_flag

_AXIS_IDX = {"x": 0, "y": 1, "z": 2}


def _resolve_mesh_obj(ctx: BatchContext, shape_or_name: Any, op_name: str) -> tuple[Shape, bpy.types.Object]:
    if isinstance(shape_or_name, Shape):
        shape = shape_or_name
    elif isinstance(shape_or_name, str):
        key = shape_or_name.strip()
        env_val = ctx.env.get(key)
        if isinstance(env_val, Shape):
            shape = env_val
        else:
            obj = bpy.context.scene.objects.get(key) or bpy.data.objects.get(key)
            if obj is None:
                raise ValueError(f"{op_name}: object '{key}' not found")
            shape = Shape(obj, btype=ctx.known_btypes.get(obj.name, "solid"), ctx=ctx)
    else:
        raise TypeError(f"{op_name} requires a Shape or object name, got {type(shape_or_name).__name__}")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"{op_name} requires a MESH object, got '{obj.name}'")
    return shape, obj


def _resample_ring(pts: list[Vector], count: int) -> list[Vector]:
    """Uniformly resample a closed 3D polyline to `count` vertices."""
    if len(pts) == count:
        return [p.copy() for p in pts]
    n = len(pts)
    seg_lens = [(pts[(i + 1) % n] - pts[i]).length for i in range(n)]
    total = sum(seg_lens)
    if total <= 1e-12:
        raise ValueError("loft ring has zero perimeter")
    out: list[Vector] = []
    for k in range(count):
        target = (total * k) / count
        acc = 0.0
        for i in range(n):
            sl = seg_lens[i]
            if acc + sl >= target - 1e-12 or i == n - 1:
                t = 0.0 if sl <= 1e-12 else max(0.0, min(1.0, (target - acc) / sl))
                p0 = pts[i]
                p1 = pts[(i + 1) % n]
                out.append(p0.lerp(p1, t))
                break
            acc += sl
    return out


def op_loft(
    ctx: BatchContext,
    rings: list[Any],
    cap: bool = True,
    smooth: bool = True,
) -> Shape:
    """Loft a list of closed 3D point rings [[(x,y,z), ...], ...] into a smooth mesh."""
    require_flag(ctx.config, "module_mesh_uv", "loft")
    if not isinstance(rings, (list, tuple)) or len(rings) < 2:
        raise ValueError("loft requires at least 2 point rings")

    parsed: list[list[Vector]] = []
    for r_idx, ring in enumerate(rings):
        if not isinstance(ring, (list, tuple)) or len(ring) < 3:
            raise ValueError(f"loft ring {r_idx} requires at least 3 (x,y,z) points")
        pts: list[Vector] = []
        for pt in ring:
            if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                raise ValueError(f"loft point must be (x, y, z), got {pt!r}")
            v = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
            if not pts or (v - pts[-1]).length > 1e-7:
                pts.append(v)
        if len(pts) >= 2 and (pts[0] - pts[-1]).length <= 1e-7:
            pts.pop()
        if len(pts) < 3:
            raise ValueError(f"loft ring {r_idx} requires at least 3 distinct points")
        parsed.append(pts)

    n_verts = max(len(r) for r in parsed)
    resampled = [_resample_ring(r, n_verts) for r in parsed]

    bm = bmesh.new()
    try:
        bm_rings: list[list[bmesh.types.BMVert]] = [
            [bm.verts.new(p) for p in ring] for ring in resampled
        ]
        for i in range(len(bm_rings) - 1):
            r0 = bm_rings[i]
            r1 = bm_rings[i + 1]
            for k in range(n_verts):
                kn = (k + 1) % n_verts
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        if cap:
            bm.faces.new(list(reversed(bm_rings[0])))
            bm.faces.new(bm_rings[-1])

        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if smooth:
            _apply_angle_smooth(bm)
        btype = "solid" if cap else "sheet"
        if cap:
            ok, reason = check_bmesh_manifold(bm)
            if not ok:
                raise GeometryError(f"loft produced non-manifold mesh ({reason})")
        return create_mesh_object(ctx, ctx.next_name("loft"), bm, btype=btype)
    finally:
        bm.free()


def op_metaball(
    ctx: BatchContext,
    elems: list[Any],
    res: float = 0.025,
    threshold: float = 0.6,
) -> Shape:
    """Create a smooth organic mesh from blended metaballs [(x,y,z,r[,type]) or (x,y,z,rx,ry,rz)]."""
    require_flag(ctx.config, "module_mesh_uv", "metaball")
    if not isinstance(elems, (list, tuple)) or not elems:
        raise ValueError("metaball requires a non-empty list of elements")
    rv = float(res)
    tv = float(threshold)
    if not math.isfinite(rv) or rv <= 0.0:
        raise ValueError(f"metaball res must be > 0, got {res}")
    if not math.isfinite(tv) or tv <= 0.0:
        raise ValueError(f"metaball threshold must be > 0, got {threshold}")

    mdata = bpy.data.metaballs.new("_chisel_mb_tmp")
    mdata.resolution = rv
    mdata.render_resolution = rv
    mdata.threshold = tv
    mobj = bpy.data.objects.new("_chisel_mb_tmp", mdata)
    bpy.context.scene.collection.objects.link(mobj)

    try:
        for item in elems:
            if not isinstance(item, (list, tuple)) or len(item) not in (4, 5, 6):
                raise ValueError(
                    f"metaball element must be (x,y,z,r), (x,y,z,r,type), or (x,y,z,rx,ry,rz), got {item!r}"
                )
            el = mdata.elements.new()
            el.co = (float(item[0]), float(item[1]), float(item[2]))
            if len(item) == 4:
                el.type = "BALL"
                el.radius = max(1e-4, float(item[3]))
            elif len(item) == 5:
                el.radius = max(1e-4, float(item[3]))
                etype = str(item[4]).strip().upper()
                if etype not in ("BALL", "CAPSULE", "PLANE", "ELLIPSOID", "CUBE"):
                    raise ValueError(f"invalid metaball element type '{item[4]}'")
                el.type = etype
            else:
                el.type = "ELLIPSOID"
                el.radius = 1.0
                el.size_x = max(1e-4, float(item[3]))
                el.size_y = max(1e-4, float(item[4]))
                el.size_z = max(1e-4, float(item[5]))

        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = mobj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        if eval_mesh is None or len(eval_mesh.polygons) == 0:
            eval_obj.to_mesh_clear()
            raise GeometryError("metaball produced empty geometry (try smaller res or larger radius)")

        bm = bmesh.new()
        try:
            bm.from_mesh(eval_mesh)
            eval_obj.to_mesh_clear()
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
            b_edges = [e for e in bm.edges if e.is_boundary]
            if b_edges:
                bmesh.ops.holes_fill(bm, edges=b_edges, sides=0)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            _apply_angle_smooth(bm, angle_deg=60.0)
            ok, reason = check_bmesh_manifold(bm)
            if not ok:
                raise GeometryError(f"metaball mesh is non-manifold ({reason})")
            return create_mesh_object(ctx, ctx.next_name("meta"), bm, btype="solid")
        finally:
            bm.free()
    finally:
        bpy.data.objects.remove(mobj, do_unlink=True)
        bpy.data.metaballs.remove(mdata)


def op_organic_join(
    ctx: BatchContext,
    shapes: list[Any],
    voxel: float = 0.015,
    smooth: int = 4,
    consume: bool = True,
) -> Shape:
    """Fuse multiple shapes via voxel remesh + Laplacian smoothing into one seamless organic mesh."""
    require_flag(ctx.config, "module_mesh_uv", "organic_join")
    if not isinstance(shapes, (list, tuple)) or len(shapes) < 1:
        raise ValueError("organic_join requires a non-empty list of Shapes or object names")
    vsize = float(voxel)
    if not math.isfinite(vsize) or vsize <= 0.0:
        raise ValueError(f"voxel must be > 0, got {voxel}")
    s_iters = int(smooth)
    if isinstance(smooth, bool) or s_iters < 0:
        raise ValueError(f"smooth must be an integer >= 0, got {smooth}")

    resolved: list[tuple[Shape, bpy.types.Object]] = [
        _resolve_mesh_obj(ctx, item, "organic_join") for item in shapes
    ]
    first_mats = [m for m in resolved[0][1].data.materials if m is not None]

    bm = bmesh.new()
    try:
        for _, obj in resolved:
            tmp = bmesh.new()
            try:
                tmp.from_mesh(obj.data)
                if not obj.matrix_world.is_identity:
                    bmesh.ops.transform(tmp, matrix=obj.matrix_world, verts=tmp.verts)
                tmp_mesh = bpy.data.meshes.new("_chisel_oj_part")
                try:
                    tmp.to_mesh(tmp_mesh)
                    bm.from_mesh(tmp_mesh)
                finally:
                    bpy.data.meshes.remove(tmp_mesh)
            finally:
                tmp.free()

        out_shape = create_mesh_object(ctx, ctx.next_name("organic"), bm, btype="solid")
    finally:
        bm.free()

    out_obj = out_shape.ensure_linked()
    for m in first_mats:
        out_obj.data.materials.append(m)

    mod = out_obj.modifiers.new(name="_ChiselOrganicRemesh", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = vsize
    mod.use_smooth_shade = True
    evaluate_modifier_to_mesh(ctx, out_obj, mod)

    if s_iters > 0:
        smod = out_obj.modifiers.new(name="_ChiselOrganicSmooth", type="SMOOTH")
        smod.factor = 0.5
        smod.iterations = s_iters
        evaluate_modifier_to_mesh(ctx, out_obj, smod)

    bm2 = bmesh.new()
    try:
        bm2.from_mesh(out_obj.data)
        bmesh.ops.recalc_face_normals(bm2, faces=list(bm2.faces))
        _apply_angle_smooth(bm2, angle_deg=60.0)
        replace_mesh_from_bmesh(ctx, out_shape, bm2)
    finally:
        bm2.free()

    if consume:
        seen: set[int] = set()
        for shp, obj in resolved:
            ptr = int(obj.as_pointer())
            if ptr in seen:
                continue
            seen.add(ptr)
            old_mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if old_mesh is not None:
                ctx.temp_meshes.add(old_mesh)
            shp._obj = None
            shp._cached_mesh = None

    ctx.record_note(
        f"organic_join '{out_obj.name}': {len(resolved)} parts voxel={vsize} smooth={s_iters} "
        f"faces={len(out_obj.data.polygons)}"
    )
    return out_shape


def op_bend(
    ctx: BatchContext,
    shape: Shape,
    angle: float,
    axis: str = "z",
    toward: str | None = None,
) -> Shape:
    """Bend a mesh smoothly along `axis` by `angle` degrees curving toward `toward`."""
    require_flag(ctx.config, "module_mesh_uv", "bend")
    shp, obj = _resolve_mesh_obj(ctx, shape, "bend")
    ax_key = str(axis).strip().lower()
    if ax_key not in _AXIS_IDX:
        raise ValueError(f"bend axis must be 'x', 'y', or 'z', got {axis!r}")
    a_idx = _AXIS_IDX[ax_key]

    if toward is None:
        t_idx = (a_idx + 1) % 3
    else:
        t_key = str(toward).strip().lower()
        if t_key not in _AXIS_IDX or _AXIS_IDX[t_key] == a_idx:
            raise ValueError(f"bend toward must be an axis orthogonal to '{ax_key}', got {toward!r}")
        t_idx = _AXIS_IDX[t_key]

    rad = math.radians(float(angle))
    if abs(rad) <= 1e-6:
        return shp

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if not bm.verts:
            return shp
        coords_a = [v.co[a_idx] for v in bm.verts]
        coords_t = [v.co[t_idx] for v in bm.verts]
        a_min, a_max = min(coords_a), max(coords_a)
        length = a_max - a_min
        if length <= 1e-8:
            return shp
        a_mid = (a_min + a_max) * 0.5
        t_mid = (min(coords_t) + max(coords_t)) * 0.5
        radius = length / rad

        for v in bm.verts:
            u = v.co[a_idx] - a_mid
            w = v.co[t_idx] - t_mid
            theta = u / radius
            r_eff = radius - w
            new_a = a_mid + r_eff * math.sin(theta)
            new_t = t_mid + radius - r_eff * math.cos(theta)
            v.co[a_idx] = new_a
            v.co[t_idx] = new_t

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shp, bm)
        return shp
    finally:
        bm.free()


def op_taper(
    ctx: BatchContext,
    shape: Shape,
    factor: float,
    axis: str = "z",
) -> Shape:
    """Linearly scale cross-section from 1.0 at axis min to `factor` at axis max."""
    require_flag(ctx.config, "module_mesh_uv", "taper")
    shp, obj = _resolve_mesh_obj(ctx, shape, "taper")
    ax_key = str(axis).strip().lower()
    if ax_key not in _AXIS_IDX:
        raise ValueError(f"taper axis must be 'x', 'y', or 'z', got {axis!r}")
    a_idx = _AXIS_IDX[ax_key]
    fac = float(factor)
    if not math.isfinite(fac) or fac <= 0.0:
        raise ValueError(f"taper factor must be > 0, got {factor}")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if not bm.verts:
            return shp
        other = [i for i in (0, 1, 2) if i != a_idx]
        coords = [[v.co[i] for v in bm.verts] for i in range(3)]
        a_min, a_max = min(coords[a_idx]), max(coords[a_idx])
        span = a_max - a_min
        if span <= 1e-8:
            return shp
        c0 = (min(coords[other[0]]) + max(coords[other[0]])) * 0.5
        c1 = (min(coords[other[1]]) + max(coords[other[1]])) * 0.5

        for v in bm.verts:
            t = (v.co[a_idx] - a_min) / span
            s = 1.0 + (fac - 1.0) * t
            v.co[other[0]] = c0 + (v.co[other[0]] - c0) * s
            v.co[other[1]] = c1 + (v.co[other[1]] - c1) * s

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shp, bm)
        return shp
    finally:
        bm.free()


def op_twist(
    ctx: BatchContext,
    shape: Shape,
    angle: float,
    axis: str = "z",
) -> Shape:
    """Twist a mesh smoothly around `axis` by `angle` degrees from min to max."""
    require_flag(ctx.config, "module_mesh_uv", "twist")
    shp, obj = _resolve_mesh_obj(ctx, shape, "twist")
    ax_key = str(axis).strip().lower()
    if ax_key not in _AXIS_IDX:
        raise ValueError(f"twist axis must be 'x', 'y', or 'z', got {axis!r}")
    a_idx = _AXIS_IDX[ax_key]
    rad = math.radians(float(angle))
    if abs(rad) <= 1e-6:
        return shp

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if not bm.verts:
            return shp
        other = [i for i in (0, 1, 2) if i != a_idx]
        coords = [[v.co[i] for v in bm.verts] for i in range(3)]
        a_min, a_max = min(coords[a_idx]), max(coords[a_idx])
        span = a_max - a_min
        if span <= 1e-8:
            return shp
        c0 = (min(coords[other[0]]) + max(coords[other[0]])) * 0.5
        c1 = (min(coords[other[1]]) + max(coords[other[1]])) * 0.5

        for v in bm.verts:
            t = (v.co[a_idx] - a_min) / span - 0.5
            theta = rad * t
            ct, st = math.cos(theta), math.sin(theta)
            x0 = v.co[other[0]] - c0
            y0 = v.co[other[1]] - c1
            v.co[other[0]] = c0 + x0 * ct - y0 * st
            v.co[other[1]] = c1 + x0 * st + y0 * ct

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shp, bm)
        return shp
    finally:
        bm.free()


def op_displace(
    ctx: BatchContext,
    shape: Shape,
    scale: float = 8.0,
    strength: float = 0.01,
    detail: int = 3,
    seed: float = 0.0,
) -> Shape:
    """Displace mesh vertices along smoothed normals using deterministic 3D fractal noise."""
    require_flag(ctx.config, "module_mesh_uv", "displace")
    shp, obj = _resolve_mesh_obj(ctx, shape, "displace")
    sc = float(scale)
    st = float(strength)
    octaves = max(1, min(8, int(detail)))
    if not math.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"displace scale must be > 0, got {scale}")
    if not math.isfinite(st):
        raise ValueError(f"displace strength must be finite, got {strength}")

    seed_vec = Vector((float(seed) * 13.7, float(seed) * 29.3, float(seed) * 7.1))
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.normal_update()
        offsets = []
        for v in bm.verts:
            val = noise.fractal(v.co * sc + seed_vec, 1.0, 2.0, octaves)
            offsets.append((v, v.normal.copy() * (val * st)))
        for v, delta in offsets:
            v.co += delta
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        replace_mesh_from_bmesh(ctx, shp, bm)
        return shp
    finally:
        bm.free()


def op_text(
    ctx: BatchContext,
    body: str,
    size: float = 0.2,
    depth: float = 0.02,
    bevel: float = 0.002,
    align: str = "CENTER",
    res: int = 6,
) -> Shape:
    """Create a 3D extruded typography mesh centered on X/Y at z0=0."""
    require_flag(ctx.config, "module_mesh_uv", "text")
    text_str = str(body)
    if not text_str.strip():
        raise ValueError("text body must be non-empty")
    sz = float(size)
    dp = max(0.0, float(depth))
    bv = max(0.0, float(bevel))
    al = str(align).strip().upper()
    if al not in ("LEFT", "CENTER", "RIGHT"):
        al = "CENTER"
    if not math.isfinite(sz) or sz <= 0.0:
        raise ValueError(f"text size must be > 0, got {size}")

    cdata = bpy.data.curves.new(name="_chisel_txt_tmp", type="FONT")
    cdata.body = text_str
    cdata.size = sz
    cdata.extrude = dp * 0.5
    cdata.bevel_depth = bv
    cdata.bevel_resolution = 2 if bv > 0 else 0
    cdata.align_x = al
    cdata.align_y = "CENTER"
    cdata.resolution_u = max(1, min(24, int(res)))

    cobj = bpy.data.objects.new("_chisel_txt_tmp", cdata)
    bpy.context.scene.collection.objects.link(cobj)
    try:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = cobj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        if eval_mesh is None or len(eval_mesh.polygons) == 0:
            eval_obj.to_mesh_clear()
            raise GeometryError(f"text('{text_str}') produced empty geometry")

        bm = bmesh.new()
        try:
            bm.from_mesh(eval_mesh)
            eval_obj.to_mesh_clear()
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
            # Center on X/Y and sit bottom at Z=0
            xs = [v.co.x for v in bm.verts]
            ys = [v.co.y for v in bm.verts]
            zs = [v.co.z for v in bm.verts]
            shift = Vector((-(min(xs) + max(xs)) * 0.5, -(min(ys) + max(ys)) * 0.5, -min(zs)))
            bmesh.ops.translate(bm, verts=list(bm.verts), vec=shift)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            _apply_angle_smooth(bm, angle_deg=35.0)
            # Tag as 'asset' so sharp font glyph bevels do not trip strict watertight gate.
            return create_mesh_object(ctx, ctx.next_name("text"), bm, btype="asset")
        finally:
            bm.free()
    finally:
        bpy.data.objects.remove(cobj, do_unlink=True)
        bpy.data.curves.remove(cdata)


def _parse_vec3(raw: Any, name: str) -> Vector:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{name} must be a 3-tuple (x, y, z), got {raw!r}")
    vals = [float(c) for c in raw]
    if not all(math.isfinite(c) for c in vals):
        raise ValueError(f"{name} contains non-finite values: {raw!r}")
    return Vector(vals)


def _brush_weight(dist: float, radius: float, falloff: str) -> float:
    if dist >= radius:
        return 0.0
    t = max(0.0, min(1.0, dist / radius))
    mode = str(falloff or "smooth").strip().lower()
    if mode == "smooth":
        u = 1.0 - t * t
        return u * u
    if mode == "sharp":
        u = 1.0 - t
        return u * u
    if mode == "linear":
        return 1.0 - t
    if mode == "constant":
        return 1.0
    raise ValueError(f"falloff must be smooth, sharp, linear, or constant; got {falloff!r}")


def op_sculpt_push(
    ctx: BatchContext,
    shape: Shape,
    pos: Any,
    radius: float,
    delta: Any,
    falloff: str = "smooth",
    mirror_x: bool = False,
) -> Shape:
    """Locally push/pull vertices within world-space `radius` of `pos` by `delta` with soft falloff."""
    require_flag(ctx.config, "module_mesh_uv", "sculpt_push")
    shp, obj = _resolve_mesh_obj(ctx, shape, "sculpt_push")
    center = _parse_vec3(pos, "pos")
    dvec = _parse_vec3(delta, "delta")
    rad = float(radius)
    if not math.isfinite(rad) or rad <= 0.0:
        raise ValueError(f"sculpt_push radius must be > 0, got {radius}")

    do_mirror = bool(mirror_x) and abs(center.x) > 1e-6
    m_center = Vector((-center.x, center.y, center.z))
    m_dvec = Vector((-dvec.x, dvec.y, dvec.z))

    mw = obj.matrix_world.copy()
    mw_inv = mw.inverted_safe()
    bm = bmesh.new()
    moved = 0
    try:
        bm.from_mesh(obj.data)
        for v in bm.verts:
            wp = mw @ v.co
            w1 = _brush_weight((wp - center).length, rad, falloff)
            w2 = _brush_weight((wp - m_center).length, rad, falloff) if do_mirror else 0.0
            if w1 > 0.0 or w2 > 0.0:
                wp_new = wp + dvec * w1 + m_dvec * w2
                v.co = mw_inv @ wp_new
                moved += 1
        if moved > 0:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            replace_mesh_from_bmesh(ctx, shp, bm)
        ctx.record_note(f"sculpt_push '{obj.name}': moved {moved} verts (r={rad:.3g})")
        return shp
    finally:
        bm.free()


def op_sculpt_inflate(
    ctx: BatchContext,
    shape: Shape,
    pos: Any,
    radius: float,
    amount: float,
    falloff: str = "smooth",
    mirror_x: bool = False,
) -> Shape:
    """Locally inflate (>0) or indent/carve (<0) vertices along normals within `radius` of `pos`."""
    require_flag(ctx.config, "module_mesh_uv", "sculpt_inflate")
    shp, obj = _resolve_mesh_obj(ctx, shape, "sculpt_inflate")
    center = _parse_vec3(pos, "pos")
    rad = float(radius)
    amt = float(amount)
    if not math.isfinite(rad) or rad <= 0.0:
        raise ValueError(f"sculpt_inflate radius must be > 0, got {radius}")
    if not math.isfinite(amt):
        raise ValueError(f"sculpt_inflate amount must be finite, got {amount}")

    do_mirror = bool(mirror_x) and abs(center.x) > 1e-6
    m_center = Vector((-center.x, center.y, center.z))

    mw = obj.matrix_world.copy()
    mw_inv = mw.inverted_safe()
    n_mat = mw.to_3x3().inverted_safe().transposed()
    bm = bmesh.new()
    moved = 0
    try:
        bm.from_mesh(obj.data)
        bm.normal_update()
        updates: list[tuple[bmesh.types.BMVert, Vector]] = []
        for v in bm.verts:
            wp = mw @ v.co
            w = _brush_weight((wp - center).length, rad, falloff)
            if do_mirror:
                w = max(w, _brush_weight((wp - m_center).length, rad, falloff))
            if w > 0.0:
                wn = n_mat @ v.normal
                if wn.length > 1e-8:
                    wn.normalize()
                    updates.append((v, mw_inv @ (wp + wn * (amt * w))))
        for v, new_co in updates:
            v.co = new_co
            moved += 1
        if moved > 0:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            replace_mesh_from_bmesh(ctx, shp, bm)
        ctx.record_note(f"sculpt_inflate '{obj.name}': moved {moved} verts (amt={amt:.3g})")
        return shp
    finally:
        bm.free()


def op_sculpt_smooth(
    ctx: BatchContext,
    shape: Shape,
    pos: Any,
    radius: float,
    iters: int = 3,
    factor: float = 0.5,
    falloff: str = "smooth",
    mirror_x: bool = False,
) -> Shape:
    """Locally smooth vertices within world-space `radius` of `pos` to soften creases/joints."""
    require_flag(ctx.config, "module_mesh_uv", "sculpt_smooth")
    shp, obj = _resolve_mesh_obj(ctx, shape, "sculpt_smooth")
    center = _parse_vec3(pos, "pos")
    rad = float(radius)
    n_iters = int(iters)
    fac = float(factor)
    if not math.isfinite(rad) or rad <= 0.0:
        raise ValueError(f"sculpt_smooth radius must be > 0, got {radius}")
    if isinstance(iters, bool) or n_iters < 1 or n_iters > 50:
        raise ValueError(f"sculpt_smooth iters must be 1..50, got {iters}")
    if not math.isfinite(fac) or not 0.0 < fac <= 1.0:
        raise ValueError(f"sculpt_smooth factor must be in (0, 1], got {factor}")

    do_mirror = bool(mirror_x) and abs(center.x) > 1e-6
    m_center = Vector((-center.x, center.y, center.z))

    mw = obj.matrix_world.copy()
    mw_inv = mw.inverted_safe()
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        # Precompute per-vertex brush weights from initial world positions.
        weights: dict[int, float] = {}
        world_pts: list[Vector] = [mw @ v.co for v in bm.verts]
        for v in bm.verts:
            wp = world_pts[v.index]
            w = _brush_weight((wp - center).length, rad, falloff)
            if do_mirror:
                w = max(w, _brush_weight((wp - m_center).length, rad, falloff))
            if w > 0.0:
                weights[v.index] = w

        if weights:
            for _ in range(n_iters):
                next_pts = list(world_pts)
                for vi, w in weights.items():
                    v = bm.verts[vi]
                    nbrs = [e.other_vert(v).index for e in v.link_edges]
                    if not nbrs:
                        continue
                    avg = Vector((0.0, 0.0, 0.0))
                    for ni in nbrs:
                        avg += world_pts[ni]
                    avg /= float(len(nbrs))
                    next_pts[vi] = world_pts[vi].lerp(avg, fac * w)
                world_pts = next_pts
            for vi in weights:
                bm.verts[vi].co = mw_inv @ world_pts[vi]
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            replace_mesh_from_bmesh(ctx, shp, bm)

        ctx.record_note(f"sculpt_smooth '{obj.name}': smoothed {len(weights)} verts (iters={n_iters})")
        return shp
    finally:
        bm.free()


def op_conform(
    ctx: BatchContext,
    shape: Shape,
    target: Any,
    offset: float = 0.004,
    method: str = "NEAREST_SURFACEPOINT",
) -> Shape:
    """Shrinkwrap-conform a mesh (belt, strap, hatband, collar) flush onto `target`'s surface."""
    require_flag(ctx.config, "module_mesh_uv", "conform")
    shp, obj = _resolve_mesh_obj(ctx, shape, "conform")
    _, tgt_obj = _resolve_mesh_obj(ctx, target, "conform target")
    if obj.as_pointer() == tgt_obj.as_pointer():
        raise ValueError("conform target must be a different object from shape")
    off = float(offset)
    if not math.isfinite(off):
        raise ValueError(f"conform offset must be finite, got {offset}")
    m_key = str(method or "NEAREST_SURFACEPOINT").strip().upper()
    valid_methods = ("NEAREST_SURFACEPOINT", "PROJECT", "NEAREST_VERTEX", "TARGET_PROJECT")
    if m_key not in valid_methods:
        raise ValueError(f"conform method must be one of {valid_methods}, got {method!r}")

    mod = obj.modifiers.new(name="_ChiselConform", type="SHRINKWRAP")
    mod.wrap_method = m_key
    if hasattr(mod, "wrap_mode"):
        try:
            mod.wrap_mode = "OUTSIDE_SURFACE" if off >= 0 else "ON_SURFACE"
        except Exception:
            pass
    mod.target = tgt_obj
    mod.offset = abs(off) if off >= 0 else off
    evaluate_modifier_to_mesh(ctx, obj, mod)

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        _apply_angle_smooth(bm, angle_deg=45.0)
        replace_mesh_from_bmesh(ctx, shp, bm)
    finally:
        bm.free()

    ctx.record_note(f"conform '{obj.name}' -> '{tgt_obj.name}' (offset={off:.4g})")
    return shp
