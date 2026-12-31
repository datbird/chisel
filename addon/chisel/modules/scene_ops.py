"""Chisel v2 scene organization, non-destructive modifiers, grounding, and measurement ops."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..compat import view3d_override
from ..lang.runtime import (
    BatchContext,
    GeometryError,
    Shape,
    evaluate_modifier_to_mesh,
    replace_mesh_from_bmesh,
)

_ALLOWED_MOD_TYPES = frozenset(
    {
        "MIRROR",
        "SUBSURF",
        "BEVEL",
        "BOOLEAN",
        "SOLIDIFY",
        "ARRAY",
        "SHRINKWRAP",
        "DECIMATE",
        "REMESH",
    }
)

_MOD_OBJECT_PROPS = frozenset(
    {
        "object",
        "target",
        "mirror_object",
        "offset_object",
        "start_cap",
        "end_cap",
    }
)

_SNAP_AXES: dict[str, tuple[tuple[float, float, float], int, bool]] = {
    "-z": ((0.0, 0.0, -1.0), 2, True),
    "+z": ((0.0, 0.0, 1.0), 2, False),
    "-x": ((-1.0, 0.0, 0.0), 0, True),
    "+x": ((1.0, 0.0, 0.0), 0, False),
    "-y": ((0.0, -1.0, 0.0), 1, True),
    "+y": ((0.0, 1.0, 0.0), 1, False),
}


def _resolve_shape(ctx: BatchContext, shape_or_name: Any) -> Shape:
    if isinstance(shape_or_name, Shape):
        return shape_or_name
    if isinstance(shape_or_name, str):
        key = shape_or_name.strip()
        if not key:
            raise ValueError("object name must be a non-empty string")
        env_val = ctx.env.get(key)
        if isinstance(env_val, Shape):
            return env_val
        obj = bpy.context.scene.objects.get(key) or bpy.data.objects.get(key)
        if obj is None:
            raise ValueError(f"object '{key}' not found")
        default_btype = "solid" if obj.type == "MESH" else "object"
        btype = ctx.known_btypes.get(obj.name, default_btype)
        return Shape(obj, btype=btype, ctx=ctx)
    raise TypeError(f"expected Shape or object name, got {type(shape_or_name).__name__}")


def _ensure_mesh_shape(
    ctx: BatchContext,
    shape_or_name: Any,
    op_name: str,
) -> tuple[Shape, bpy.types.Object]:
    shape = _resolve_shape(ctx, shape_or_name)
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"{op_name} requires a MESH object, got '{obj.name}' ({obj.type})")
    if len(obj.data.vertices) == 0:
        raise GeometryError(f"{op_name} requires a non-empty mesh on '{obj.name}'")
    return shape, obj


def _to_vec3(val: Any, label: str = "point") -> Vector:
    if isinstance(val, Shape):
        val.ensure_linked()
        return Vector(val.center)
    if isinstance(val, Vector):
        if len(val) != 3:
            raise ValueError(f"{label} Vector must have 3 components")
        return val.copy()
    if isinstance(val, (tuple, list)) and len(val) == 3:
        return Vector((float(val[0]), float(val[1]), float(val[2])))
    if hasattr(val, "center") and isinstance(val.center, (tuple, list)) and len(val.center) == 3:
        c = val.center
        return Vector((float(c[0]), float(c[1]), float(c[2])))
    raise TypeError(f"{label} must be a Shape, Vec3, Vector, or 3-tuple, got {type(val).__name__}")


def _point_and_label(ctx: BatchContext, val: Any) -> tuple[Vector, str]:
    if isinstance(val, (Shape, str)):
        shape = _resolve_shape(ctx, val)
        shape.ensure_linked()
        return Vector(shape.center), shape.name
    vec = _to_vec3(val, "point")
    return vec, f"({vec.x:.3g},{vec.y:.3g},{vec.z:.3g})"


def _get_or_create_collection(name: str) -> bpy.types.Collection:
    scene = bpy.context.scene
    if name == scene.collection.name:
        return scene.collection
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def op_col(ctx: BatchContext, shape_or_name: Any, name: str | None = None) -> Shape | str:
    """Move an object into collection `name`, or ensure collection `shape_or_name` exists."""
    if name is None:
        if isinstance(shape_or_name, str) and shape_or_name.strip():
            target_col = _get_or_create_collection(shape_or_name.strip())
            ctx.record_note(f"collection ready: {target_col.name}")
            return target_col.name
        raise ValueError(
            "col() requires (shape, collection_name) or standalone col('CollectionName')"
        )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("collection name must be a non-empty string")
    shape = _resolve_shape(ctx, shape_or_name)
    obj = shape.ensure_linked()
    target_col = _get_or_create_collection(name.strip())

    if obj.name not in target_col.objects:
        target_col.objects.link(obj)
    for old_col in list(obj.users_collection):
        if old_col is not target_col:
            old_col.objects.unlink(obj)

    ctx.record_changed(obj.name)
    return shape


def op_instance(ctx: BatchContext, shape: Any, name: str | None = None) -> Shape:
    """Copy an object. The copy shares the source's mesh until one of the two is edited or moved."""
    src_shape = _resolve_shape(ctx, shape)
    src_obj = src_shape.ensure_linked()
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("instance name must be a non-empty string")
        target_name = name.strip()
    else:
        target_name = ctx.next_name("inst")

    new_obj = bpy.data.objects.new(target_name, src_obj.data)
    new_obj.matrix_world = src_obj.matrix_world.copy()
    ctx.target_collection().objects.link(new_obj)
    ctx.record_changed(new_obj.name)
    return Shape(new_obj, btype=src_shape.btype, ctx=ctx)


def op_rename_batch(
    ctx: BatchContext,
    prefix: str,
    names: list[str] | None = None,
) -> int:
    """Rename matching scene objects to `{prefix}_{i:02d}` (1-based) and return count."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("rename_batch prefix must be a non-empty string")
    clean_prefix = prefix.strip()
    scene = bpy.context.scene

    objs: list[bpy.types.Object] = []
    if names is None:
        objs = sorted(list(scene.objects), key=lambda o: o.name)
    else:
        seen_ptrs: set[int] = set()
        for item in names:
            obj: bpy.types.Object | None = None
            if isinstance(item, Shape):
                obj = item._obj if item.is_linked else scene.objects.get(item.name)
            elif isinstance(item, str):
                obj = scene.objects.get(item)
            if obj is not None:
                ptr = int(obj.as_pointer())
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    objs.append(obj)

    if not objs:
        ctx.record_note("renamed 0 object(s)")
        return 0

    # Two-pass rename prevents Blender from adding .001 when target names overlap existing ones.
    for idx, obj in enumerate(objs, start=1):
        obj.name = f"__chisel_tmp_rn_{idx}_{obj.as_pointer()}"

    renamed: list[str] = []
    for idx, obj in enumerate(objs, start=1):
        obj.name = f"{clean_prefix}_{idx:02d}"
        renamed.append(obj.name)
        ctx.record_changed(obj.name)

    obj_by_ptr = {int(obj.as_pointer()): obj for obj in objs}
    for shape in ctx.shapes:
        if shape._obj is not None:
            try:
                if int(shape._obj.as_pointer()) in obj_by_ptr:
                    shape._cached_name = shape._obj.name
            except ReferenceError:
                pass
    for val in ctx.env.values():
        if isinstance(val, Shape) and val._obj is not None:
            try:
                if int(val._obj.as_pointer()) in obj_by_ptr:
                    val._cached_name = val._obj.name
            except ReferenceError:
                pass

    ctx.record_note(f"renamed {len(renamed)} object(s): {', '.join(renamed)}")
    return len(renamed)


def op_purge_orphans(ctx: BatchContext) -> int:
    """Remove 0-user datablocks across collections, meshes, materials, lights, cameras, images."""
    ctx.request_approval("purge_orphans", "purge unused datablocks", destructive=True)

    stores = (
        bpy.data.collections,
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.images,
    )
    removed = 0
    while True:
        pass_removed = 0
        for store in stores:
            for item in list(store):
                try:
                    if item.users == 0:
                        store.remove(item)
                        pass_removed += 1
                except ReferenceError:
                    pass
        removed += pass_removed
        if pass_removed == 0:
            break

    ctx.record_note(f"purged {removed} orphan datablock(s)")
    return removed


def op_snap_ground(ctx: BatchContext, shape: Any, z: float = 0.0) -> Shape:
    """Shift a mesh along Z so its world bounding-box bottom equals `z`."""
    target_shape, obj = _ensure_mesh_shape(ctx, shape, "snap_ground")
    bmin, _ = target_shape.bbox
    dz = float(z) - bmin[2]
    if abs(dz) > 1e-12:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((0.0, 0.0, dz)))
            replace_mesh_from_bmesh(ctx, target_shape, bm)
        finally:
            bm.free()
    ctx.record_changed(obj.name)
    return target_shape


def _snap_ray_origins(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    center: tuple[float, float, float],
    axis_idx: int,
    leading_is_min: bool,
    dir_vec: Vector,
) -> list[Vector]:
    # Cast from the trailing face first so slightly intersecting objects snap back out cleanly.
    trailing = bmax[axis_idx] if leading_is_min else bmin[axis_idx]
    leading = bmin[axis_idx] if leading_is_min else bmax[axis_idx]

    c = list(center)
    c_trail = list(center)
    c_trail[axis_idx] = trailing

    origins = [Vector(c_trail)]
    if abs(trailing - leading) < 1e-6:
        origins.append(Vector(c_trail) - dir_vec * 1e-4)
    origins.append(Vector(c))

    other_axes = [i for i in (0, 1, 2) if i != axis_idx]
    a0, a1 = other_axes[0], other_axes[1]
    for v0 in (bmin[a0], bmax[a0]):
        for v1 in (bmin[a1], bmax[a1]):
            pt = [0.0, 0.0, 0.0]
            pt[axis_idx] = trailing
            pt[a0] = v0
            pt[a1] = v1
            origins.append(Vector(pt))
    return origins


def op_snap_surface(
    ctx: BatchContext,
    shape: Any,
    target: Any,
    axis: str = "-z",
) -> Shape:
    """Cast rays along `axis` onto `target` and translate `shape` so its leading face touches."""
    ax = axis.strip().lower() if isinstance(axis, str) else ""
    if ax not in _SNAP_AXES:
        raise ValueError(f"snap_surface axis must be one of {tuple(_SNAP_AXES.keys())}, got {axis!r}")

    src_shape, src_obj = _ensure_mesh_shape(ctx, shape, "snap_surface")
    _, tgt_obj = _ensure_mesh_shape(ctx, target, "snap_surface")
    if src_obj is tgt_obj:
        raise ValueError("snap_surface cannot snap an object onto itself")

    dir_tuple, axis_idx, leading_is_min = _SNAP_AXES[ax]
    dir_world = Vector(dir_tuple)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(tgt_obj, depsgraph)

    tgt_inv = tgt_obj.matrix_world.inverted()
    local_dir = (tgt_inv.to_3x3() @ dir_world).normalized()

    bmin, bmax = src_shape.bbox
    origins = _snap_ray_origins(bmin, bmax, src_shape.center, axis_idx, leading_is_min, dir_world)

    hit_world: Vector | None = None
    for origin_world in origins:
        local_origin = tgt_inv @ origin_world
        loc, _, _, _ = bvh.ray_cast(local_origin, local_dir)
        if loc is not None:
            hit_world = tgt_obj.matrix_world @ loc
            break

    if hit_world is None:
        raise GeometryError(
            f"snap_surface found no hit from '{src_obj.name}' onto '{tgt_obj.name}' along '{ax}'"
        )

    leading_coord = bmin[axis_idx] if leading_is_min else bmax[axis_idx]
    delta = Vector((0.0, 0.0, 0.0))
    delta[axis_idx] = hit_world[axis_idx] - leading_coord

    if abs(delta[axis_idx]) > 1e-12:
        bm = bmesh.new()
        try:
            bm.from_mesh(src_obj.data)
            bmesh.ops.translate(bm, verts=bm.verts, vec=delta)
            replace_mesh_from_bmesh(ctx, src_shape, bm)
        finally:
            bm.free()

    ctx.record_changed(src_obj.name)
    return src_shape


def op_pin(
    ctx: BatchContext,
    pos: Any,
    note: str,
    name: str | None = None,
) -> str:
    """Create an EMPTY marker at `pos` storing `chisel_pin_note` in `_Chisel_Pins`."""
    vec = _to_vec3(pos, "pos")
    note_text = str(note)
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("pin name must be a non-empty string")
        pin_name = name.strip()
    else:
        pin_name = ctx.next_name("pin")

    pin_obj = bpy.data.objects.new(pin_name, None)
    pin_obj.empty_display_type = "PLAIN_AXES"
    pin_obj.empty_display_size = 0.15
    pin_obj.location = vec
    pin_obj["chisel_pin_note"] = note_text

    pins_col = _get_or_create_collection("_Chisel_Pins")
    pins_col.objects.link(pin_obj)
    ctx.record_changed(pin_obj.name)
    ctx.record_note(f"pin {pin_obj.name}: {note_text}")
    return pin_obj.name


def _resolve_mod_prop_value(ctx: BatchContext, key: str, val: Any) -> Any:
    if isinstance(val, Shape):
        return val.ensure_linked()
    if isinstance(val, str) and key in _MOD_OBJECT_PROPS:
        obj = bpy.context.scene.objects.get(val) or bpy.data.objects.get(val)
        if obj is None:
            raise ValueError(f"object '{val}' not found for modifier property '{key}'")
        return obj
    return val


def op_mod(
    ctx: BatchContext,
    shape: Any,
    mod_type: str,
    name: str | None = None,
    apply: bool = False,
    **kwargs: Any,
) -> Shape:
    """Add or update a Blender modifier on `shape`, optionally reordering or applying it."""
    if not isinstance(mod_type, str) or not mod_type.strip():
        raise ValueError("mod_type must be a non-empty string")
    mtype = mod_type.strip().upper()
    if mtype not in _ALLOWED_MOD_TYPES:
        allowed = ", ".join(sorted(_ALLOWED_MOD_TYPES))
        raise ValueError(f"unsupported modifier type '{mod_type}'; expected one of: {allowed}")

    target_shape = _resolve_shape(ctx, shape)
    obj = target_shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"modifiers require a MESH object, got '{obj.name}'")

    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("modifier name must be a non-empty string")
        mod_name = name.strip()
        mod = obj.modifiers.get(mod_name)
        if mod is not None:
            if mod.type != mtype:
                raise ValueError(
                    f"modifier '{mod_name}' on '{obj.name}' has type {mod.type}, expected {mtype}"
                )
        else:
            mod = obj.modifiers.new(name=mod_name, type=mtype)
    else:
        mod = obj.modifiers.new(name=mtype.title(), type=mtype)

    move = kwargs.pop("move", None)
    for key, raw_val in kwargs.items():
        if not hasattr(mod, key):
            raise ValueError(f"modifier {mtype} has no property '{key}'")
        setattr(mod, key, _resolve_mod_prop_value(ctx, key, raw_val))

    if move is not None:
        mv = str(move).strip().lower()
        if mv not in ("up", "down"):
            raise ValueError(f"move must be 'up' or 'down', got {move!r}")
        with view3d_override(object=obj, active_object=obj):
            if mv == "up":
                bpy.ops.object.modifier_move_up(modifier=mod.name)
            else:
                bpy.ops.object.modifier_move_down(modifier=mod.name)

    if apply:
        ctx.request_approval("apply_mod", f"{obj.name}.{mod.name}", destructive=True)
        _apply_single_modifier_isolated(ctx, obj, mod)

    ctx.record_changed(obj.name)
    return target_shape


def _apply_single_modifier_isolated(
    ctx: BatchContext,
    obj: bpy.types.Object,
    mod: bpy.types.Modifier,
) -> None:
    """Evaluate one modifier without baking unrelated modifiers in the stack."""
    saved_vp: list[tuple[bpy.types.Modifier, bool]] = []
    for other in obj.modifiers:
        if other is not mod and other.show_viewport:
            saved_vp.append((other, other.show_viewport))
            other.show_viewport = False
    try:
        if not mod.show_viewport:
            mod.show_viewport = True
        evaluate_modifier_to_mesh(ctx, obj, mod)
    finally:
        for other, prev in saved_vp:
            try:
                other.show_viewport = prev
            except ReferenceError:
                pass


def op_apply_mod(ctx: BatchContext, shape: Any, name: str | None = None) -> Shape:
    """Apply the named modifier (or all modifiers if `name` is None) after approval."""
    target_shape, obj = _ensure_mesh_shape(ctx, shape, "apply_mod")

    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("modifier name must be a non-empty string")
        mod = obj.modifiers.get(name.strip())
        if mod is None:
            raise ValueError(f"modifier '{name}' not found on '{obj.name}'")
        ctx.request_approval("apply_mod", f"{obj.name}.{mod.name}", destructive=True)
        _apply_single_modifier_isolated(ctx, obj, mod)
    else:
        if len(obj.modifiers) == 0:
            ctx.record_note(f"no modifiers on '{obj.name}'")
            return target_shape
        ctx.request_approval(
            "apply_mod",
            f"{obj.name}.* ({len(obj.modifiers)} modifiers)",
            destructive=True,
        )
        evaluate_modifier_to_mesh(ctx, obj, obj.modifiers[0])
        for remaining in list(obj.modifiers):
            obj.modifiers.remove(remaining)

    ctx.record_changed(obj.name)
    return target_shape


def op_list_mods(ctx: BatchContext, shape: Any) -> list[str]:
    """Record and return a compact `name:type(vp/ren)` summary of `shape`'s modifiers."""
    target_shape = _resolve_shape(ctx, shape)
    obj = target_shape.ensure_linked()
    entries = [
        f"{m.name}:{m.type}({'vp' if m.show_viewport else '-'}/{'ren' if m.show_render else '-'})"
        for m in obj.modifiers
    ]
    if entries:
        ctx.record_note(f"mods({obj.name}): {', '.join(entries)}")
    else:
        ctx.record_note(f"mods({obj.name}): (none)")
    return entries


def op_measure(ctx: BatchContext, a: Any, b: Any) -> float:
    """Return Euclidean distance between two centers or 3D points and record a note."""
    pa, la = _point_and_label(ctx, a)
    pb, lb = _point_and_label(ctx, b)
    dist = float((pa - pb).length)
    ctx.record_note(f"measure({la},{lb})={dist:.4f}m")
    return dist


def _build_world_bmesh(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
) -> tuple[bmesh.types.BMesh, BVHTree]:
    bm = bmesh.new()
    try:
        bm.from_object(obj, depsgraph)
        if not obj.matrix_world.is_identity:
            bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bvh = BVHTree.FromBMesh(bm)
        return bm, bvh
    except Exception:
        bm.free()
        raise


def _point_inside_bvh(pt: Vector, bvh: BVHTree) -> bool:
    direction = Vector((0.0, 0.0, 1.0))
    origin = pt.copy()
    hits = 0
    for _ in range(64):
        loc, _, _, _ = bvh.ray_cast(origin, direction)
        if loc is None:
            break
        hits += 1
        origin = loc + direction * 1e-5
    return (hits % 2) == 1


def _min_bmesh_to_bvh_distance(bm: bmesh.types.BMesh, bvh: BVHTree) -> float:
    best = math.inf
    for v in bm.verts:
        loc, _, _, dist = bvh.find_nearest(v.co)
        if loc is not None and dist < best:
            best = float(dist)
    return best


def op_clearance(ctx: BatchContext, a: Any, b: Any) -> float:
    """Compute minimum surface-to-surface gap between two Shapes (0.0 if intersecting)."""
    _, obj_a = _ensure_mesh_shape(ctx, a, "clearance")
    _, obj_b = _ensure_mesh_shape(ctx, b, "clearance")

    if obj_a is obj_b:
        ctx.record_note(f"clearance({obj_a.name},{obj_b.name})=0.0000m")
        return 0.0

    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm_a, bvh_a = _build_world_bmesh(obj_a, depsgraph)
    bm_b: bmesh.types.BMesh | None = None
    try:
        bm_b, bvh_b = _build_world_bmesh(obj_b, depsgraph)
        if bvh_a.overlap(bvh_b):
            min_dist = 0.0
        elif (len(bm_a.verts) > 0 and _point_inside_bvh(bm_a.verts[0].co, bvh_b)) or (
            len(bm_b.verts) > 0 and _point_inside_bvh(bm_b.verts[0].co, bvh_a)
        ):
            min_dist = 0.0
        else:
            d_ab = _min_bmesh_to_bvh_distance(bm_a, bvh_b)
            d_ba = _min_bmesh_to_bvh_distance(bm_b, bvh_a)
            min_dist = min(d_ab, d_ba)
            if not math.isfinite(min_dist):
                raise GeometryError(
                    f"clearance could not compute distance between '{obj_a.name}' and '{obj_b.name}'"
                )
    finally:
        bm_a.free()
        if bm_b is not None:
            bm_b.free()

    ctx.record_note(f"clearance({obj_a.name},{obj_b.name})={min_dist:.4f}m")
    return float(min_dist)


def op_raycast(
    ctx: BatchContext,
    origin: Any,
    direction: Any,
    max_dist: float = 100.0,
) -> dict[str, Any] | None:
    """Cast a ray against visible scene MESH objects and return hit details or None."""
    origin_vec = _to_vec3(origin, "origin")
    dir_raw = _to_vec3(direction, "direction")
    if dir_raw.length <= 1e-12:
        raise ValueError("raycast direction must be non-zero")
    dir_vec = dir_raw.normalized()

    dist_limit = float(max_dist)
    if not math.isfinite(dist_limit) or dist_limit <= 0.0:
        raise ValueError(f"raycast max_dist must be > 0, got {max_dist}")

    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    cur_origin = origin_vec.copy()
    remaining = dist_limit
    for _ in range(32):
        hit, location, normal, index, obj, _ = scene.ray_cast(
            depsgraph, cur_origin, dir_vec, distance=remaining
        )
        if not hit or obj is None:
            break
        if obj.type == "MESH":
            dist = float((location - origin_vec).length)
            pt = (float(location.x), float(location.y), float(location.z))
            nrm = (float(normal.x), float(normal.y), float(normal.z))
            ctx.record_note(
                f"raycast hit {obj.name} at ({pt[0]:.4f},{pt[1]:.4f},{pt[2]:.4f}) dist={dist:.4f}m"
            )
            return {
                "object": obj.name,
                "location": pt,
                "normal": nrm,
                "face_index": int(index),
                "distance": dist,
            }
        step = float((location - cur_origin).length) + 1e-4
        remaining -= step
        if remaining <= 0.0:
            break
        cur_origin = location + dir_vec * 1e-4

    ctx.record_note("raycast miss")
    return None


def op_checkpoint(ctx: BatchContext, name: str) -> str:
    """Save a named scene checkpoint via `ctx.checkpoints`."""
    if ctx.checkpoints is None:
        raise RuntimeError("checkpoints store is not configured")
    saved = ctx.checkpoints.save(name, bpy.context.scene)
    ctx.record_note(f"checkpoint saved: {saved}")
    return saved


def op_revert(ctx: BatchContext, name: str) -> str:
    """Revert the scene to a named checkpoint after destructive-action approval."""
    if ctx.checkpoints is None:
        raise RuntimeError("checkpoints store is not configured")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("checkpoint name must be a non-empty string")
    key = name.strip()
    ctx.request_approval("revert", f"revert to {key}", destructive=True)
    reverted = ctx.checkpoints.revert(key, bpy.context.scene)
    ctx.record_note(f"checkpoint reverted: {reverted}")
    return reverted


def op_ack(ctx: BatchContext, *targets: Any) -> None:
    """Acknowledge user edits so this and later batches may change those objects."""
    if ctx.edits is None:
        ctx.record_note("ack: user-edit detection is off")
        return
    names: list[str] = []
    for t in targets:
        if isinstance(t, str):
            names.append(t)
        elif hasattr(t, "name"):
            names.append(t.name)
        else:
            raise TypeError("ack takes object names, or nothing for all edits")
    done = ctx.edits.check_ack(names or None)
    ctx.acked.update(done)
    ctx.record_note(f"acknowledged: {', '.join(done) or 'no user edits'}")
