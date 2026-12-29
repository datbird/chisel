"""Phase 6 rigging, skinning, shape key, animation, and camera rig operations."""

from __future__ import annotations

import math
from typing import Any, Iterator

import bpy
from mathutils import Matrix, Quaternion, Vector

from ..compat import preserve_user_state, view3d_override
from ..lang.runtime import BatchContext, GeometryError, Shape, evaluate_modifier_to_mesh
from . import require_flag

_VALID_POSES = ("a", "t")
_VALID_INTERPS = ("BEZIER", "LINEAR", "CONSTANT")


def _resolve_object(target: Any, expected_type: str | None = None) -> tuple[Shape | None, bpy.types.Object]:
    """Resolve a Shape, object name, or bpy.types.Object into a linked Blender object."""
    shape: Shape | None = None
    if isinstance(target, Shape):
        shape = target
        obj = target.ensure_linked()
    elif isinstance(target, str):
        obj = bpy.data.objects.get(target)
        if obj is None:
            raise GeometryError(f"object '{target}' not found")
    elif isinstance(target, bpy.types.Object):
        obj = target
    else:
        raise TypeError(f"expected Shape or object name, got {type(target).__name__}")

    if expected_type is not None and obj.type != expected_type:
        raise GeometryError(f"object '{obj.name}' must be {expected_type}, got {obj.type}")
    return shape, obj


def _resolve_shape(ctx: BatchContext, target: Any, expected_type: str | None = "MESH") -> tuple[Shape, bpy.types.Object]:
    """Resolve target to both a Shape wrapper and its linked Blender object."""
    shape, obj = _resolve_object(target, expected_type=expected_type)
    if shape is None:
        btype = ctx.known_btypes.get(obj.name, "solid" if obj.type == "MESH" else "object")
        shape = Shape(obj, btype=btype, ctx=ctx)
    return shape, obj


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{label} must be > 0, got {value}")
    return val


def _vec3_tuple(value: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-element tuple/list")
    coords: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label} entries must be numbers")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError(f"{label} entries must be finite")
        coords.append(f)
    return (coords[0], coords[1], coords[2])


def _iter_action_fcurves(action: Any) -> Iterator[Any]:
    """Yield FCurves across Blender 4.2 (action.fcurves) and 5.x layered action APIs."""
    fcurves = getattr(action, "fcurves", None)
    if fcurves is not None:
        for fc in fcurves:
            yield fc
    layers = getattr(action, "layers", None)
    if layers is not None:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for bag in getattr(strip, "channelbags", ()):
                    for fc in getattr(bag, "fcurves", ()):
                        yield fc


def _move_to_collection(obj: bpy.types.Object, target_col: bpy.types.Collection) -> None:
    """Ensure obj is linked only to target_col when moving newly spawned operator objects."""
    if obj.name not in target_col.objects:
        target_col.objects.link(obj)
    for col in list(obj.users_collection):
        if col is not target_col:
            col.objects.unlink(obj)


def _build_basic_bones(arm_obj: bpy.types.Object, height: float) -> None:
    """Populate a clean T-pose humanoid skeleton scaled to height."""
    s = height / 1.7
    arm_data = arm_obj.data

    def _add_bone(
        bname: str,
        head: tuple[float, float, float],
        tail: tuple[float, float, float],
        parent: Any = None,
        connect: bool = False,
    ) -> Any:
        eb = arm_data.edit_bones.new(bname)
        eb.head = Vector(head) * s
        eb.tail = Vector(tail) * s
        if parent is not None:
            eb.parent = parent
            eb.use_connect = connect
        return eb

    with preserve_user_state(force_object_mode=True):
        bpy.context.view_layer.objects.active = arm_obj
        arm_obj.select_set(True)
        with view3d_override(active_object=arm_obj):
            bpy.ops.object.mode_set(mode="EDIT")
            try:
                root = _add_bone("root", (0.0, 0.0, 0.0), (0.0, 0.20, 0.0))
                spine = _add_bone("spine", (0.0, 0.0, 0.90), (0.0, 0.0, 1.15), root, False)
                chest = _add_bone("chest", (0.0, 0.0, 1.15), (0.0, 0.0, 1.40), spine, True)
                neck = _add_bone("neck", (0.0, 0.0, 1.40), (0.0, 0.0, 1.50), chest, True)
                _add_bone("head", (0.0, 0.0, 1.50), (0.0, 0.0, 1.70), neck, True)

                for side, sign in (("L", 1.0), ("R", -1.0)):
                    upper_arm = _add_bone(
                        f"upper_arm.{side}",
                        (0.18 * sign, 0.0, 1.36),
                        (0.46 * sign, 0.0, 1.36),
                        chest,
                        False,
                    )
                    forearm = _add_bone(
                        f"forearm.{side}",
                        (0.46 * sign, 0.0, 1.36),
                        (0.72 * sign, 0.0, 1.36),
                        upper_arm,
                        True,
                    )
                    _add_bone(
                        f"hand.{side}",
                        (0.72 * sign, 0.0, 1.36),
                        (0.84 * sign, 0.0, 1.36),
                        forearm,
                        True,
                    )

                    thigh = _add_bone(
                        f"thigh.{side}",
                        (0.10 * sign, 0.0, 0.90),
                        (0.10 * sign, 0.0, 0.48),
                        spine,
                        False,
                    )
                    shin = _add_bone(
                        f"shin.{side}",
                        (0.10 * sign, 0.0, 0.48),
                        (0.10 * sign, 0.0, 0.08),
                        thigh,
                        True,
                    )
                    _add_bone(
                        f"foot.{side}",
                        (0.10 * sign, 0.0, 0.08),
                        (0.10 * sign, -0.18, 0.0),
                        shin,
                        True,
                    )
            finally:
                with view3d_override(active_object=arm_obj):
                    bpy.ops.object.mode_set(mode="OBJECT")


def op_rig_add(
    ctx: BatchContext,
    preset: str = "basic",
    height: float = 1.7,
    name: str = "ChiselRig",
) -> str:
    """Create a humanoid armature ('basic' or 'rigify_human' with clean fallback)."""
    require_flag(ctx.config, "module_rig_anim", "rig_add")
    preset_key = str(preset).strip().lower()
    if preset_key not in ("basic", "rigify_human"):
        raise ValueError(f"unknown rig preset '{preset}'; expected 'basic' or 'rigify_human'")
    h = _positive_float(height, "height")
    rig_name = str(name).strip() or "ChiselRig"

    if preset_key == "rigify_human":
        addons = getattr(getattr(bpy.context, "preferences", None), "addons", None)
        rigify_enabled = addons is not None and "rigify" in addons
        has_op = hasattr(bpy.ops.object, "armature_human_metarig_add")
        if rigify_enabled and has_op:
            try:
                before = {o.as_pointer() for o in bpy.data.objects}
                with preserve_user_state(force_object_mode=True):
                    with view3d_override():
                        bpy.ops.object.armature_human_metarig_add()
                created = [o for o in bpy.data.objects if o.as_pointer() not in before]
                arm_obj = next((o for o in created if o.type == "ARMATURE"), bpy.context.active_object)
                if arm_obj is None or arm_obj.type != "ARMATURE":
                    raise RuntimeError("Rigify metarig operator produced no armature")
                arm_obj.name = rig_name
                if arm_obj.data is not None:
                    arm_obj.data.name = rig_name
                _move_to_collection(arm_obj, ctx.target_collection())
                zs = [
                    b.head_local.z for b in arm_obj.data.bones
                ] + [
                    b.tail_local.z for b in arm_obj.data.bones
                ]
                cur_h = (max(zs) - min(zs)) if zs else 0.0
                if cur_h > 1e-4 and abs(cur_h - h) > 1e-4:
                    scale_f = h / cur_h
                    with preserve_user_state(force_object_mode=True):
                        bpy.context.view_layer.objects.active = arm_obj
                        arm_obj.select_set(True)
                        with view3d_override(active_object=arm_obj):
                            bpy.ops.object.mode_set(mode="EDIT")
                            try:
                                for eb in arm_obj.data.edit_bones:
                                    eb.head *= scale_f
                                    eb.tail *= scale_f
                            finally:
                                with view3d_override(active_object=arm_obj):
                                    bpy.ops.object.mode_set(mode="OBJECT")
                ctx.record_changed(arm_obj.name)
                ctx.record_note(f"rig_add '{arm_obj.name}' preset=rigify_human h={h:.2f}m")
                return arm_obj.name
            except Exception as exc:
                ctx.warnings.append(
                    f"rigify_human failed ({exc}); fell back to 'basic' rig"
                )
        else:
            ctx.warnings.append(
                "rigify_human unavailable (Rigify addon not enabled); fell back to 'basic' rig"
            )

    arm_data = bpy.data.armatures.new(rig_name)
    arm_obj = bpy.data.objects.new(rig_name, arm_data)
    arm_obj.matrix_world = Matrix.Identity(4)
    ctx.target_collection().objects.link(arm_obj)
    _build_basic_bones(arm_obj, h)
    ctx.record_changed(arm_obj.name)
    ctx.record_note(f"rig_add '{arm_obj.name}' preset=basic bones={len(arm_data.bones)} h={h:.2f}m")
    return arm_obj.name


def op_pose_normalize(ctx: BatchContext, armature_or_name: Any, pose: str = "a") -> str:
    """Reset pose bone transforms to identity, optionally applying a 35-deg A-pose."""
    require_flag(ctx.config, "module_rig_anim", "pose_normalize")
    _, arm_obj = _resolve_object(armature_or_name, expected_type="ARMATURE")
    pose_key = str(pose).strip().lower()
    if pose_key not in _VALID_POSES:
        raise ValueError(f"invalid pose '{pose}'; expected 'a' or 't'")
    if arm_obj.pose is None:
        raise GeometryError(f"armature '{arm_obj.name}' has no pose data")

    for pbone in arm_obj.pose.bones:
        pbone.location = (0.0, 0.0, 0.0)
        pbone.scale = (1.0, 1.0, 1.0)
        pbone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pbone.rotation_euler = (0.0, 0.0, 0.0)
        pbone.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)

    angled = 0
    if pose_key == "a":
        down = Vector((0.0, 0.0, -1.0))
        angle_rad = math.radians(35.0)
        for pbone in arm_obj.pose.bones:
            bname_low = pbone.name.lower()
            if not (
                bname_low.startswith("upper_arm.")
                or bname_low.startswith("upper_arm_")
                or bname_low.startswith("upperarm.")
                or bname_low.startswith("upperarm_")
            ):
                continue
            rest_vec = pbone.bone.tail_local - pbone.bone.head_local
            if rest_vec.length < 1e-6:
                continue
            rest_dir = rest_vec.normalized()
            axis_arm = rest_dir.cross(down)
            if axis_arm.length < 1e-6:
                continue
            q_arm = Quaternion(axis_arm.normalized(), angle_rad)
            rest_rot = pbone.bone.matrix_local.to_3x3()
            local_mat = rest_rot.inverted() @ q_arm.to_matrix() @ rest_rot
            if pbone.rotation_mode == "QUATERNION":
                pbone.rotation_quaternion = local_mat.to_quaternion()
            elif pbone.rotation_mode == "AXIS_ANGLE":
                q_loc = local_mat.to_quaternion()
                ax, ang = q_loc.to_axis_angle()
                pbone.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
            else:
                pbone.rotation_euler = local_mat.to_euler(pbone.rotation_mode)
            angled += 1

    bpy.context.view_layer.update()
    ctx.record_changed(arm_obj.name)
    ctx.record_note(f"pose_normalize '{arm_obj.name}' pose={pose_key} arms_angled={angled}")
    return arm_obj.name


def op_weights_check(ctx: BatchContext, shape: Any) -> dict[str, Any]:
    """Inspect vertex group weights on a mesh and report skinning diagnostics."""
    require_flag(ctx.config, "module_rig_anim", "weights_check")
    _, obj = _resolve_object(shape, expected_type="MESH")
    if obj.data is None:
        raise GeometryError(f"object '{obj.name}' has no mesh data")

    unweighted = 0
    over_4 = 0
    non_normalized = 0
    for vert in obj.data.vertices:
        weights = [float(g.weight) for g in vert.groups if g.weight > 1e-6]
        if not weights:
            unweighted += 1
            continue
        if len(weights) > 4:
            over_4 += 1
        if abs(sum(weights) - 1.0) > 1e-3:
            non_normalized += 1

    report = {
        "object": obj.name,
        "group_count": len(obj.vertex_groups),
        "vertex_count": len(obj.data.vertices),
        "unweighted_vertices": unweighted,
        "over_4_influences": over_4,
        "non_normalized_vertices": non_normalized,
    }
    ctx.record_note(
        f"weights_check '{obj.name}': groups={report['group_count']} "
        f"unweighted={unweighted} >4={over_4} unnorm={non_normalized}"
    )
    return report


def op_weights_normalize(ctx: BatchContext, shape: Any) -> Shape:
    """Normalize vertex group weights per vertex in Python so positive weights sum to 1.0."""
    require_flag(ctx.config, "module_rig_anim", "weights_normalize")
    shape_ref, obj = _resolve_shape(ctx, shape, expected_type="MESH")
    if obj.data is None:
        raise GeometryError(f"object '{obj.name}' has no mesh data")

    normalized_count = 0
    for vert in obj.data.vertices:
        entries = [(g.group, float(g.weight)) for g in vert.groups if g.weight > 0.0]
        total = sum(w for _, w in entries)
        if total <= 0.0:
            continue
        if abs(total - 1.0) > 1e-7:
            for g_idx, w in entries:
                obj.vertex_groups[g_idx].add([vert.index], w / total, "REPLACE")
            normalized_count += 1

    obj.data.update()
    ctx.record_changed(obj.name)
    ctx.record_note(f"weights_normalize '{obj.name}': normalized {normalized_count} verts")
    return shape_ref


def op_weights_transfer(ctx: BatchContext, shape: Any, source: Any) -> Shape:
    """Transfer vertex group weights from source mesh onto shape via DATA_TRANSFER."""
    require_flag(ctx.config, "module_rig_anim", "weights_transfer")
    dst_shape, dst_obj = _resolve_shape(ctx, shape, expected_type="MESH")
    _, src_obj = _resolve_object(source, expected_type="MESH")
    if dst_obj is src_obj:
        raise ValueError("weights_transfer source and target must be different objects")

    existing = {vg.name for vg in dst_obj.vertex_groups}
    for vg in src_obj.vertex_groups:
        if vg.name not in existing:
            dst_obj.vertex_groups.new(name=vg.name)

    mod = dst_obj.modifiers.new(name="_ChiselWeightTransfer", type="DATA_TRANSFER")
    mod_name = mod.name
    mod.object = src_obj
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"

    # Isolate DATA_TRANSFER from other live modifiers (e.g. SUBSURF) so weights copy
    # cleanly onto base mesh vertices without baking or wiping vertex_groups.
    saved_vp = [(m.name, bool(m.show_viewport)) for m in dst_obj.modifiers if m.name != mod_name]
    for other_name, _ in saved_vp:
        dst_obj.modifiers[other_name].show_viewport = False

    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = dst_obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        if eval_mesh is None:
            raise GeometryError(f"DATA_TRANSFER evaluation produced no mesh on '{dst_obj.name}'")
        try:
            per_vert_weights = [
                [(g.group, float(g.weight)) for g in v.groups if g.weight > 0.0]
                for v in eval_mesh.vertices
            ]
        finally:
            eval_obj.to_mesh_clear()

        if mod_name in dst_obj.modifiers:
            dst_obj.modifiers.remove(dst_obj.modifiers[mod_name])

        if len(per_vert_weights) == len(dst_obj.data.vertices):
            all_indices = [v.index for v in dst_obj.data.vertices]
            for vg in dst_obj.vertex_groups:
                if all_indices:
                    vg.remove(all_indices)
            for v_idx, entries in enumerate(per_vert_weights):
                for g_idx, weight in entries:
                    if g_idx < len(dst_obj.vertex_groups):
                        dst_obj.vertex_groups[g_idx].add([v_idx], weight, "REPLACE")
            dst_obj.data.update()
    finally:
        if mod_name in dst_obj.modifiers:
            dst_obj.modifiers.remove(dst_obj.modifiers[mod_name])
        for other_name, prev in saved_vp:
            if other_name in dst_obj.modifiers:
                dst_obj.modifiers[other_name].show_viewport = prev

    ctx.record_changed(dst_obj.name)
    ctx.record_note(f"weights_transfer '{src_obj.name}' -> '{dst_obj.name}'")
    return dst_shape


def op_shapekey(
    ctx: BatchContext,
    shape: Any,
    name: str,
    value: float = 0.0,
    delta: tuple[float, float, float] | None = None,
) -> Shape:
    """Create or update a shape key on a mesh, optionally offsetting its vertices by delta."""
    require_flag(ctx.config, "module_rig_anim", "shapekey")
    shape_ref, obj = _resolve_shape(ctx, shape, expected_type="MESH")
    if obj.data is None:
        raise GeometryError(f"object '{obj.name}' has no mesh data")
    key_name = str(name).strip()
    if not key_name:
        raise ValueError("shape key name must be non-empty")

    if obj.data.shape_keys is None or len(obj.data.shape_keys.key_blocks) == 0:
        obj.shape_key_add(name="Basis", from_mix=False)
    elif "Basis" not in obj.data.shape_keys.key_blocks:
        obj.shape_key_add(name="Basis", from_mix=False)

    kb = obj.data.shape_keys.key_blocks.get(key_name)
    if kb is None:
        kb = obj.shape_key_add(name=key_name, from_mix=False)

    if delta is not None:
        dvec = Vector(_vec3_tuple(delta, "delta"))
        for pt in kb.data:
            pt.co += dvec

    kb.value = float(value)
    obj.data.update()
    ctx.record_changed(obj.name)
    ctx.record_note(f"shapekey '{obj.name}.{key_name}' val={kb.value:.3f}")
    return shape_ref


def op_keyframe(
    ctx: BatchContext,
    target: Any,
    prop: str = "location",
    frame: int = 1,
    value: Any = None,
    interp: str = "BEZIER",
) -> str:
    """Set a property or shape key value, insert a keyframe, and set point interpolation."""
    require_flag(ctx.config, "module_rig_anim", "keyframe")
    _, obj = _resolve_object(target)
    interp_key = str(interp).strip().upper()
    if interp_key not in _VALID_INTERPS:
        raise ValueError(f"invalid interpolation '{interp}'; expected {_VALID_INTERPS}")
    frame_int = int(frame)
    prop_str = str(prop).strip()
    if not prop_str:
        raise ValueError("keyframe prop must be non-empty")

    anim_holder: Any = obj
    match_paths: set[str] = {prop_str}

    shape_key_name: str | None = None
    if obj.type == "MESH" and obj.data is not None and obj.data.shape_keys is not None:
        key_blocks = obj.data.shape_keys.key_blocks
        if prop_str.startswith("shapekey:"):
            shape_key_name = prop_str.split(":", 1)[1]
        elif prop_str in key_blocks:
            shape_key_name = prop_str

    if shape_key_name is not None:
        key_blocks = obj.data.shape_keys.key_blocks
        if shape_key_name not in key_blocks:
            raise ValueError(f"shape key '{shape_key_name}' not found on '{obj.name}'")
        kb = key_blocks[shape_key_name]
        if value is not None:
            kb.value = float(value)
        kb.keyframe_insert(data_path="value", frame=frame_int)
        anim_holder = obj.data.shape_keys
        match_paths = {
            f'key_blocks["{shape_key_name}"].value',
            f"key_blocks['{shape_key_name}'].value",
        }
    elif (
        prop_str.startswith("key_blocks[")
        and obj.type == "MESH"
        and obj.data is not None
        and obj.data.shape_keys is not None
    ):
        skeys = obj.data.shape_keys
        if value is not None:
            skeys.path_resolve(prop_str, False)
            # Assign via key block lookup when ending in .value
            if prop_str.endswith(".value"):
                inner = prop_str[len("key_blocks[") : prop_str.rfind("]")]
                kb_name = inner.strip("\"'")
                if kb_name in skeys.key_blocks:
                    skeys.key_blocks[kb_name].value = float(value)
        skeys.keyframe_insert(data_path=prop_str, frame=frame_int)
        anim_holder = skeys
    else:
        if value is not None:
            if isinstance(value, (list, tuple)):
                setattr(obj, prop_str, tuple(float(v) for v in value))
            else:
                setattr(obj, prop_str, value)
        obj.keyframe_insert(data_path=prop_str, frame=frame_int)

    anim_data = getattr(anim_holder, "animation_data", None)
    action = getattr(anim_data, "action", None) if anim_data is not None else None
    updated_points = 0
    if action is not None:
        for fc in _iter_action_fcurves(action):
            if fc.data_path in match_paths:
                for kp in getattr(fc, "keyframe_points", ()):
                    if abs(float(kp.co.x) - float(frame_int)) < 1e-4:
                        kp.interpolation = interp_key
                        updated_points += 1

    ctx.record_changed(obj.name)
    ctx.record_note(
        f"keyframe '{obj.name}.{prop_str}' f={frame_int} interp={interp_key} pts={updated_points}"
    )
    return obj.name


def op_nla_push(
    ctx: BatchContext,
    target: Any,
    name: str = "ActionStrip",
    start: int = 1,
) -> str:
    """Push the target object's active Action onto a new NLA track strip."""
    require_flag(ctx.config, "module_rig_anim", "nla_push")
    _, obj = _resolve_object(target)
    anim = getattr(obj, "animation_data", None)
    if anim is None or anim.action is None:
        raise GeometryError(f"object '{obj.name}' has no active action to push to NLA")

    action = anim.action
    strip_name = str(name).strip() or "ActionStrip"
    track = anim.nla_tracks.new()
    track.name = strip_name
    strip = track.strips.new(strip_name, int(start), action)
    if hasattr(anim, "action_slot") and hasattr(strip, "action_slot") and anim.action_slot is not None:
        try:
            strip.action_slot = anim.action_slot
        except Exception:
            pass
    anim.action = None

    ctx.record_changed(obj.name)
    ctx.record_note(f"nla_push '{obj.name}' strip='{strip.name}' start={int(start)}")
    return strip.name


def op_cam_rig(
    ctx: BatchContext,
    pos: tuple[float, float, float] = (3.0, -3.0, 2.0),
    target: Any = (0.0, 0.0, 0.5),
    lens: float = 50.0,
    dof: float = 0.0,
    fstop: float = 2.8,
    name: str = "ChiselCam",
) -> str:
    """Create a tracked camera rig, optional DOF, and set it as scene.camera."""
    require_flag(ctx.config, "module_rig_anim", "cam_rig")
    pos_v = _vec3_tuple(pos, "pos")
    lens_f = _positive_float(lens, "lens")
    fstop_f = _positive_float(fstop, "fstop")
    dof_f = float(dof)
    if not math.isfinite(dof_f) or dof_f < 0.0:
        raise ValueError(f"dof must be >= 0, got {dof}")
    cam_name = str(name).strip() or "ChiselCam"

    col = ctx.target_collection()
    cam_data = bpy.data.cameras.new(cam_name)
    cam_data.lens = lens_f
    cam_obj = bpy.data.objects.new(cam_name, cam_data)
    cam_obj.location = pos_v
    col.objects.link(cam_obj)

    if isinstance(target, (Shape, str, bpy.types.Object)):
        _, target_obj = _resolve_object(target)
    else:
        tgt_pos = _vec3_tuple(target, "target")
        target_obj = bpy.data.objects.new(f"{cam_obj.name}_Target", None)
        target_obj.empty_display_type = "PLAIN_AXES"
        target_obj.empty_display_size = 0.25
        target_obj.location = tgt_pos
        col.objects.link(target_obj)

    con = cam_obj.constraints.new(type="TRACK_TO")
    con.target = target_obj
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"

    if dof_f > 0.0:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = dof_f
        cam_data.dof.aperture_fstop = fstop_f

    bpy.context.scene.camera = cam_obj
    ctx.record_changed(cam_obj.name)
    ctx.record_note(f"cam_rig '{cam_obj.name}' lens={lens_f}mm target='{target_obj.name}'")
    return cam_obj.name
