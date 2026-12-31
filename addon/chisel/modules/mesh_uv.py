"""Mesh inspection, repair, remeshing, and UV pipeline operations for Chisel v2."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy

from ..compat import preserve_user_state, view3d_override
from ..lang.runtime import (
    BatchContext,
    GeometryError,
    Shape,
    bake_world_transform,
    evaluate_modifier_to_mesh,
    replace_mesh_from_bmesh,
)
from . import require_flag


def _require_mesh_obj(shape: Shape, op_name: str) -> bpy.types.Object:
    if not isinstance(shape, Shape):
        raise TypeError(f"{op_name} requires a Shape operand")
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"{op_name} requires a MESH object, got '{obj.name}'")
    return obj


def _filter_op_kwargs(op: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    get_rna = getattr(op, "get_rna_type", None)
    if callable(get_rna):
        rna = get_rna()
        props = getattr(rna, "properties", None)
        if props is not None:
            valid = {prop.identifier for prop in props}
            return {k: v for k, v in kwargs.items() if k in valid}
    return dict(kwargs)


def _select_only_active(obj: bpy.types.Object) -> None:
    for scene_obj in list(bpy.context.scene.objects):
        try:
            scene_obj.select_set(scene_obj is obj)
        except RuntimeError:
            pass
    bpy.context.view_layer.objects.active = obj


def _poly_uv_area(face: bmesh.types.BMFace, uv_layer: bmesh.types.BMLayerItem) -> float:
    loops = face.loops
    n = len(loops)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        u0 = loops[i][uv_layer].uv
        u1 = loops[(i + 1) % n][uv_layer].uv
        area2 += u0.x * u1.y - u1.x * u0.y
    return abs(area2) * 0.5


def op_mesh_check(ctx: BatchContext, shape: Shape | str | None = None) -> dict[str, Any]:
    """Inspect a Shape mesh (or all visible scene meshes if shape is None)."""
    require_flag(ctx.config, "module_mesh_uv", "mesh_check")
    if shape is None:
        scene = bpy.context.scene
        mesh_objs = sorted(
            (o for o in scene.objects if o.type == "MESH" and o.visible_get() and o.data is not None),
            key=lambda o: o.name,
        )
        manifold_count = 0
        non_manifold_names: list[str] = []
        total_tris = 0
        total_quads = 0
        total_ngons = 0
        for obj in mesh_objs:
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                bm.normal_update()
                b_edges = sum(1 for e in bm.edges if e.is_boundary)
                nm_edges = sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
                nm_verts = sum(1 for v in bm.verts if not v.is_manifold)
                total_tris += sum(1 for f in bm.faces if len(f.verts) == 3)
                total_quads += sum(1 for f in bm.faces if len(f.verts) == 4)
                total_ngons += sum(1 for f in bm.faces if len(f.verts) > 4)
                if len(bm.faces) > 0 and b_edges == 0 and nm_edges == 0 and nm_verts == 0:
                    manifold_count += 1
                else:
                    non_manifold_names.append(obj.name)
            finally:
                bm.free()
        bad_txt = f" bad={','.join(non_manifold_names[:8])}" if non_manifold_names else ""
        ctx.record_note(
            f"mesh_check scene: {manifold_count}/{len(mesh_objs)} manifold "
            f"faces(t={total_tris},q={total_quads},n={total_ngons}){bad_txt}"
        )
        return {
            "total_meshes": len(mesh_objs),
            "manifold": manifold_count,
            "non_manifold": non_manifold_names,
            "tris": total_tris,
            "quads": total_quads,
            "ngons": total_ngons,
        }

    if isinstance(shape, str):
        obj = bpy.context.scene.objects.get(shape.strip())
        if obj is None or obj.type != "MESH" or obj.data is None:
            raise GeometryError(f"mesh_check requires a MESH object, got '{shape}'")
    else:
        obj = _require_mesh_obj(shape, "mesh_check")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.normal_update()

        boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
        non_manifold_edges = sum(
            1 for e in bm.edges if not e.is_manifold and not e.is_boundary
        )
        non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)
        loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
        zero_area_faces = sum(1 for f in bm.faces if f.calc_area() <= 1e-10)
        is_closed = boundary_edges == 0 and len(bm.faces) > 0
        flipped_normals = bool(is_closed and bm.calc_volume(signed=True) < -1e-12)
        has_uv = len(obj.data.uv_layers) > 0

        tris = sum(1 for f in bm.faces if len(f.verts) == 3)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)

        report: dict[str, Any] = {
            "non_manifold_edges": non_manifold_edges,
            "non_manifold_verts": non_manifold_verts,
            "boundary_edges": boundary_edges,
            "loose_verts": loose_verts,
            "zero_area_faces": zero_area_faces,
            "flipped_normals": flipped_normals,
            "has_uv": has_uv,
            "tris": tris,
            "quads": quads,
            "ngons": ngons,
        }
        ctx.record_note(
            f"mesh_check '{obj.name}': faces(t={tris},q={quads},n={ngons}) "
            f"nm=({non_manifold_edges},{non_manifold_verts}) boundary={boundary_edges} "
            f"loose={loose_verts} zero_f={zero_area_faces} flipped={flipped_normals} uv={has_uv}"
        )
        return report
    finally:
        bm.free()


def op_mesh_repair(
    ctx: BatchContext,
    shape: Shape,
    merge_dist: float = 1e-5,
    fill_holes: bool = True,
    fix_normals: bool = True,
) -> Shape:
    """Merge close vertices, remove degenerate/loose elements, optionally fill holes and fix normals."""
    require_flag(ctx.config, "module_mesh_uv", "mesh_repair")
    obj = _require_mesh_obj(shape, "mesh_repair")

    dist = float(merge_dist)
    if not math.isfinite(dist) or dist < 0.0:
        raise ValueError(f"merge_dist must be >= 0, got {merge_dist}")

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)

        merged_verts = 0
        if dist > 0.0 and len(bm.verts) > 0:
            verts_before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=dist)
            merged_verts = max(0, verts_before - len(bm.verts))

        zero_faces = [f for f in bm.faces if f.calc_area() <= 1e-10]
        if zero_faces:
            bmesh.ops.delete(bm, geom=zero_faces, context="FACES")

        loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
        if loose_edges:
            bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")

        loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

        filled_faces = 0
        if fill_holes:
            boundary_edges = [e for e in bm.edges if e.is_boundary]
            if boundary_edges:
                faces_before = len(bm.faces)
                bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=0)
                filled_faces = max(0, len(bm.faces) - faces_before)

        if fix_normals and len(bm.faces) > 0:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            if all(not e.is_boundary for e in bm.edges) and bm.calc_volume(signed=True) < -1e-12:
                bmesh.ops.reverse_faces(bm, faces=list(bm.faces))

        replace_mesh_from_bmesh(ctx, shape, bm)
        ctx.record_note(
            f"mesh_repair '{obj.name}': merged={merged_verts} zero_f={len(zero_faces)} "
            f"loose_e={len(loose_edges)} loose_v={len(loose_verts)} filled_f={filled_faces}"
        )
        return shape
    finally:
        bm.free()


def op_remesh_voxel(
    ctx: BatchContext,
    shape: Shape,
    voxel_size: float = 0.02,
    adaptivity: float = 0.0,
) -> Shape:
    """Apply a voxel REMESH modifier to produce a watertight uniform mesh."""
    require_flag(ctx.config, "module_mesh_uv", "remesh_voxel")
    obj = _require_mesh_obj(shape, "remesh_voxel")

    vsize = float(voxel_size)
    adapt = float(adaptivity)
    if not math.isfinite(vsize) or vsize <= 0.0:
        raise ValueError(f"voxel_size must be > 0, got {voxel_size}")
    if not math.isfinite(adapt) or adapt < 0.0:
        raise ValueError(f"adaptivity must be >= 0, got {adaptivity}")

    mod = obj.modifiers.new(name="_ChiselRemeshVoxel", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = vsize
    if hasattr(mod, "adaptivity"):
        mod.adaptivity = adapt
    evaluate_modifier_to_mesh(ctx, obj, mod)

    ctx.record_note(f"remesh_voxel '{obj.name}': voxel={vsize} faces={len(obj.data.polygons)}")
    return shape


def op_retopo_quad(
    ctx: BatchContext,
    shape: Shape,
    faces: int = 2000,
    symmetry: bool = False,
) -> Shape:
    """Quad-remesh a Shape via quadriflow_remesh with headless modifier fallback."""
    require_flag(ctx.config, "module_mesh_uv", "retopo_quad")
    obj = _require_mesh_obj(shape, "retopo_quad")

    if isinstance(faces, bool) or not isinstance(faces, int) or faces < 4:
        raise ValueError(f"faces must be an integer >= 4, got {faces}")

    used_fallback = False
    fallback_reason = ""
    with preserve_user_state(force_object_mode=True):
        _select_only_active(obj)
        ov = {
            "active_object": obj,
            "object": obj,
            "selected_objects": [obj],
            "selected_editable_objects": [obj],
        }
        try:
            with view3d_override(**ov):
                op = bpy.ops.object.quadriflow_remesh
                kwargs = _filter_op_kwargs(
                    op,
                    {"target_faces": int(faces), "use_mesh_symmetry": bool(symmetry)},
                )
                op(**kwargs)
        except RuntimeError as exc:
            used_fallback = True
            fallback_reason = str(exc)

    if used_fallback:
        cur_faces = len(obj.data.polygons)
        if cur_faces > faces and cur_faces > 0:
            mod = obj.modifiers.new(name="_ChiselRetopoFallback", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = max(0.01, min(1.0, float(faces) / float(cur_faces)))
            evaluate_modifier_to_mesh(ctx, obj, mod)
        else:
            sx, sy, sz = shape.dims
            area_est = 2.0 * (sx * sy + sy * sz + sx * sz)
            voxel_est = max(1e-4, math.sqrt(area_est / float(faces))) if area_est > 0.0 else 0.05
            mod = obj.modifiers.new(name="_ChiselRetopoFallback", type="REMESH")
            mod.mode = "VOXEL"
            mod.voxel_size = voxel_est
            evaluate_modifier_to_mesh(ctx, obj, mod)
        ctx.warnings.append(
            f"retopo_quad on '{obj.name}' fell back from quadriflow_remesh ({fallback_reason})"
        )

    bake_world_transform(obj)
    ctx.record_note(f"retopo_quad '{obj.name}': faces={len(obj.data.polygons)}")
    return shape


def op_uv_seams(
    ctx: BatchContext,
    shape: Shape,
    angle: float = 60.0,
) -> Shape:
    """Mark UV seams on boundary edges and sharp edges at or above angle degrees."""
    require_flag(ctx.config, "module_mesh_uv", "uv_seams")
    obj = _require_mesh_obj(shape, "uv_seams")

    deg = float(angle)
    if not math.isfinite(deg) or deg < 0.0 or deg > 180.0:
        raise ValueError(f"angle must be between 0 and 180 degrees, got {angle}")
    threshold = math.radians(deg)

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.normal_update()
        seam_count = 0
        for e in bm.edges:
            mark = False
            if e.is_boundary:
                mark = True
            elif len(e.link_faces) == 2:
                n0 = e.link_faces[0].normal
                n1 = e.link_faces[1].normal
                if n0.length > 1e-8 and n1.length > 1e-8 and n0.angle(n1, 0.0) >= threshold:
                    mark = True
            e.seam = mark
            if mark:
                seam_count += 1

        replace_mesh_from_bmesh(ctx, shape, bm)
        ctx.record_note(f"uv_seams '{obj.name}': seams={seam_count}")
        return shape
    finally:
        bm.free()


def unwrap(obj: Any, method_l: str = "smart", angle: float = 66.0, margin: float = 0.02) -> None:
    """Give an object a fresh UV map without touching its shape or place."""
    if len(obj.data.uv_layers) == 0:
        obj.data.uv_layers.new(name="UVMap")

    if len(obj.data.polygons) > 0:
        with preserve_user_state(force_object_mode=True):
            _select_only_active(obj)
            ov = {
                "active_object": obj,
                "object": obj,
                "selected_objects": [obj],
                "selected_editable_objects": [obj],
            }
            with view3d_override(**ov):
                bpy.ops.object.mode_set(mode="EDIT")
                try:
                    bpy.ops.mesh.select_mode(type="FACE")
                    bpy.ops.mesh.select_all(action="SELECT")
                    if method_l == "smart":
                        op = bpy.ops.uv.smart_project
                        kwargs = _filter_op_kwargs(
                            op,
                            {
                                "angle_limit": math.radians(float(angle)),
                                "island_margin": float(margin),
                            },
                        )
                        op(**kwargs)
                    else:
                        op = bpy.ops.uv.unwrap
                        kwargs = _filter_op_kwargs(op, {"margin": float(margin)})
                        op(**kwargs)
                finally:
                    bpy.ops.object.mode_set(mode="OBJECT")
        obj.data.update()


def op_uv_unwrap(
    ctx: BatchContext,
    shape: Shape,
    angle: float = 66.0,
    margin: float = 0.02,
    method: str = "smart",
) -> Shape:
    """Ensure a UV layer exists and unwrap all faces using smart projection or seam unwrap."""
    require_flag(ctx.config, "module_mesh_uv", "uv_unwrap")
    obj = _require_mesh_obj(shape, "uv_unwrap")

    method_l = str(method).lower().strip()
    if method_l not in ("smart", "unwrap"):
        raise ValueError(f"method must be 'smart' or 'unwrap', got {method!r}")

    unwrap(obj, method_l, float(angle), float(margin))
    ctx.record_note(
        f"uv_unwrap '{obj.name}': method={method_l} layers={len(obj.data.uv_layers)}"
    )
    return shape


def op_uv_pack(
    ctx: BatchContext,
    shape: Shape,
    margin: float = 0.01,
    rotate: bool = True,
) -> Shape:
    """Ensure a UV layer exists and pack UV islands into [0, 1] space."""
    require_flag(ctx.config, "module_mesh_uv", "uv_pack")
    obj = _require_mesh_obj(shape, "uv_pack")

    if len(obj.data.uv_layers) == 0:
        obj.data.uv_layers.new(name="UVMap")

    if len(obj.data.polygons) > 0:
        with preserve_user_state(force_object_mode=True):
            _select_only_active(obj)
            ov = {
                "active_object": obj,
                "object": obj,
                "selected_objects": [obj],
                "selected_editable_objects": [obj],
            }
            with view3d_override(**ov):
                bpy.ops.object.mode_set(mode="EDIT")
                try:
                    bpy.ops.mesh.select_mode(type="FACE")
                    bpy.ops.mesh.select_all(action="SELECT")
                    if hasattr(bpy.ops.uv, "select_all"):
                        try:
                            bpy.ops.uv.select_all(action="SELECT")
                        except RuntimeError:
                            pass
                    op = bpy.ops.uv.pack_islands
                    kwargs = _filter_op_kwargs(
                        op, {"margin": float(margin), "rotate": bool(rotate)}
                    )
                    op(**kwargs)
                finally:
                    bpy.ops.object.mode_set(mode="OBJECT")
        obj.data.update()

    ctx.record_note(f"uv_pack '{obj.name}': margin={float(margin)} rotate={bool(rotate)}")
    return shape


def op_uv_texel_density(
    ctx: BatchContext,
    shape: Shape,
    px_per_m: float = 512.0,
    tex_size: int = 1024,
) -> Shape:
    """Scale UV coordinates around (0.5, 0.5) to match target texel density in px/m."""
    require_flag(ctx.config, "module_mesh_uv", "uv_texel_density")
    obj = _require_mesh_obj(shape, "uv_texel_density")

    target_ppm = float(px_per_m)
    tsize = int(tex_size)
    if not math.isfinite(target_ppm) or target_ppm <= 0.0:
        raise ValueError(f"px_per_m must be > 0, got {px_per_m}")
    if isinstance(tex_size, bool) or tsize <= 0:
        raise ValueError(f"tex_size must be a positive integer, got {tex_size}")

    if len(obj.data.uv_layers) == 0:
        op_uv_unwrap(ctx, shape)

    def _measure() -> tuple[float, float]:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                return 0.0, 0.0
            area_3d = sum(f.calc_area() for f in bm.faces)
            uv_area = sum(_poly_uv_area(f, uv_layer) for f in bm.faces)
            return area_3d, uv_area
        finally:
            bm.free()

    area_3d, uv_area = _measure()
    if area_3d <= 1e-12:
        raise GeometryError(f"uv_texel_density: '{obj.name}' has zero 3D surface area")
    if uv_area <= 1e-12:
        op_uv_unwrap(ctx, shape)
        area_3d, uv_area = _measure()
        if uv_area <= 1e-12:
            raise GeometryError(f"uv_texel_density: '{obj.name}' has zero UV area")

    current_ppm = math.sqrt(uv_area / area_3d) * float(tsize)
    scale = target_ppm / current_ppm

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            uv_layer = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for loop in f.loops:
                uv = loop[uv_layer].uv
                uv.x = 0.5 + (uv.x - 0.5) * scale
                uv.y = 0.5 + (uv.y - 0.5) * scale
        replace_mesh_from_bmesh(ctx, shape, bm)
    finally:
        bm.free()

    achieved_ppm = current_ppm * scale
    ctx.record_note(
        f"uv_texel_density '{obj.name}': {achieved_ppm:.1f} px/m (scale={scale:.3f})"
    )
    return shape
