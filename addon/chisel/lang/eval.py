"""AST evaluator for the Chisel modeling language and v2 capability modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import bpy

from ..prefs import ChiselConfig
from ..safety import ApprovalRequiredError
from . import ops, place, select
from .parse import (
    Assign,
    Attr,
    BinOp,
    Call,
    ExprStmt,
    Index,
    ListLit,
    Literal,
    Name,
    ParseError,
    Pipe,
    Stmt,
    TupleLit,
    UnaryOp,
    parse_program,
)
from .runtime import (
    BatchContext,
    EvalError,
    FaceRef,
    GeometryError,
    SelectorError,
    Shape,
    Vec3,
    boolean_op,
)

_SHAPE_ATTRS = frozenset(
    {
        "center",
        "bbox",
        "dims",
        "top",
        "bottom",
        "corners",
        "x0",
        "x1",
        "y0",
        "y1",
        "z0",
        "z1",
        "btype",
        "name",
    }
)
_FACEREF_ATTRS = frozenset({"corners", "center", "z"})
_VEC3_ATTRS = frozenset({"x", "y", "z"})


@dataclass
class _BuiltinFunc:
    name: str
    fn: Callable[..., Any]
    needs_ctx: bool = True

    def __call__(self, ctx: BatchContext, *args: Any, **kwargs: Any) -> Any:
        if self.needs_ctx:
            return self.fn(ctx, *args, **kwargs)
        return self.fn(*args, **kwargs)


@dataclass
class _LazyModuleFunc:
    name: str
    module_name: str
    attr_name: str

    def __call__(self, ctx: BatchContext, *args: Any, **kwargs: Any) -> Any:
        import importlib

        mod = importlib.import_module(f"..modules.{self.module_name}", package=__package__)
        fn = getattr(mod, self.attr_name)
        return fn(ctx, *args, **kwargs)


_BUILTINS: dict[str, Any] = {
    # Axis vectors
    "x": select.AXIS_X,
    "y": select.AXIS_Y,
    "z": select.AXIS_Z,
    # Selectors
    "vertical": select.SEL_VERTICAL,
    "horizontal": select.SEL_HORIZONTAL,
    "top": select.SEL_TOP,
    "bottom": select.SEL_BOTTOM,
    "sides": select.SEL_SIDES,
    "top_rim": select.SEL_TOP_RIM,
    "bottom_rim": select.SEL_BOTTOM_RIM,
    "outer_rim": select.SEL_OUTER_RIM,
    "corners": select.SEL_CORNERS,
    "all": select.SEL_ALL,
    "faces": _BuiltinFunc("faces", select.faces, needs_ctx=False),
    "edges": _BuiltinFunc("edges", select.edges, needs_ctx=False),
    # Primitives
    "box": _BuiltinFunc("box", ops.prim_box),
    "cyl": _BuiltinFunc("cyl", ops.prim_cyl),
    "cone": _BuiltinFunc("cone", ops.prim_cone),
    "sphere": _BuiltinFunc("sphere", ops.prim_sphere),
    "torus": _BuiltinFunc("torus", ops.prim_torus),
    "plane": _BuiltinFunc("plane", ops.prim_plane),
    "profile": _BuiltinFunc("profile", ops.prim_profile),
    "revolve": _BuiltinFunc("revolve", ops.prim_revolve),
    "tube": _BuiltinFunc("tube", ops.prim_tube),
    # Mesh ops
    "bevel": _BuiltinFunc("bevel", ops.op_bevel),
    "shell": _BuiltinFunc("shell", ops.op_shell),
    "extrude": _BuiltinFunc("extrude", ops.op_extrude),
    "inset": _BuiltinFunc("inset", ops.op_inset),
    "subdivide": _BuiltinFunc("subdivide", ops.op_subdivide),
    "smooth": _BuiltinFunc("smooth", ops.op_smooth),
    "shade_smooth": _BuiltinFunc("shade_smooth", ops.op_shade_smooth),
    "mirror": _BuiltinFunc("mirror", ops.op_mirror),
    "array": _BuiltinFunc("array", ops.op_array),
    "decimate": _BuiltinFunc("decimate", ops.op_decimate),
    "mat": _BuiltinFunc("mat", ops.op_mat),
    "parent": _BuiltinFunc("parent", ops.op_parent),
    "hide": _BuiltinFunc("hide", ops.op_hide),
    "delete": _BuiltinFunc("delete", ops.op_delete),
    "python": _BuiltinFunc("python", ops.op_python),
    # Placement & transforms
    "at": _BuiltinFunc("at", place.op_at),
    "on": _BuiltinFunc("on", place.op_on),
    "align": _BuiltinFunc("align", place.op_align),
    "gap": _BuiltinFunc("gap", place.op_gap),
    "place": _BuiltinFunc("place", place.op_place),
    "rot": _BuiltinFunc("rot", place.op_rot),
    "scale": _BuiltinFunc("scale", place.op_scale),
    # Phase 1-3: Scene, modifiers, spatial grounding, inline measurement, checkpoints
    "col": _LazyModuleFunc("col", "scene_ops", "op_col"),
    "instance": _LazyModuleFunc("instance", "scene_ops", "op_instance"),
    "rename_batch": _LazyModuleFunc("rename_batch", "scene_ops", "op_rename_batch"),
    "purge_orphans": _LazyModuleFunc("purge_orphans", "scene_ops", "op_purge_orphans"),
    "snap_ground": _LazyModuleFunc("snap_ground", "scene_ops", "op_snap_ground"),
    "snap_surface": _LazyModuleFunc("snap_surface", "scene_ops", "op_snap_surface"),
    "pin": _LazyModuleFunc("pin", "scene_ops", "op_pin"),
    "mod": _LazyModuleFunc("mod", "scene_ops", "op_mod"),
    "apply_mod": _LazyModuleFunc("apply_mod", "scene_ops", "op_apply_mod"),
    "list_mods": _LazyModuleFunc("list_mods", "scene_ops", "op_list_mods"),
    "measure": _LazyModuleFunc("measure", "scene_ops", "op_measure"),
    "clearance": _LazyModuleFunc("clearance", "scene_ops", "op_clearance"),
    "raycast": _LazyModuleFunc("raycast", "scene_ops", "op_raycast"),
    "checkpoint": _LazyModuleFunc("checkpoint", "scene_ops", "op_checkpoint"),
    "revert": _LazyModuleFunc("revert", "scene_ops", "op_revert"),
    "ack": _LazyModuleFunc("ack", "scene_ops", "op_ack"),
    "evidence": _LazyModuleFunc("evidence", "evidence", "op_evidence"),
    "place_solve": _LazyModuleFunc("place_solve", "realplace", "op_place_solve"),
    "place_status": _LazyModuleFunc("place_status", "realplace", "op_place_status"),
    "place_import": _LazyModuleFunc("place_import", "realplace", "op_place_import"),
    "scan_point": _LazyModuleFunc("scan_point", "scan", "op_scan_point"),
    "scan_box": _LazyModuleFunc("scan_box", "scan", "op_scan_box"),
    "scan_find": _LazyModuleFunc("scan_find", "scan", "op_scan_find"),
    "scan_paint": _LazyModuleFunc("scan_paint", "scan", "op_scan_paint"),
    "scan_mat": _LazyModuleFunc("scan_mat", "scan", "op_scan_mat"),
    "scan_cutout": _LazyModuleFunc("scan_cutout", "scan", "op_scan_cutout"),
    "scan_item": _LazyModuleFunc("scan_item", "scan", "op_scan_item"),
    "scan_check": _LazyModuleFunc("scan_check", "scan", "op_scan_check"),
    # Phase 4: Mesh repair, retopo & UVs
    "mesh_check": _LazyModuleFunc("mesh_check", "mesh_uv", "op_mesh_check"),
    "mesh_repair": _LazyModuleFunc("mesh_repair", "mesh_uv", "op_mesh_repair"),
    "remesh_voxel": _LazyModuleFunc("remesh_voxel", "mesh_uv", "op_remesh_voxel"),
    "retopo_quad": _LazyModuleFunc("retopo_quad", "mesh_uv", "op_retopo_quad"),
    "uv_seams": _LazyModuleFunc("uv_seams", "mesh_uv", "op_uv_seams"),
    "uv_unwrap": _LazyModuleFunc("uv_unwrap", "mesh_uv", "op_uv_unwrap"),
    "uv_pack": _LazyModuleFunc("uv_pack", "mesh_uv", "op_uv_pack"),
    "uv_texel_density": _LazyModuleFunc("uv_texel_density", "mesh_uv", "op_uv_texel_density"),
    # Sculpting, deformers & 3D text
    "loft": _LazyModuleFunc("loft", "sculpt", "op_loft"),
    "metaball": _LazyModuleFunc("metaball", "sculpt", "op_metaball"),
    "organic_join": _LazyModuleFunc("organic_join", "sculpt", "op_organic_join"),
    "sculpt_push": _LazyModuleFunc("sculpt_push", "sculpt", "op_sculpt_push"),
    "sculpt_inflate": _LazyModuleFunc("sculpt_inflate", "sculpt", "op_sculpt_inflate"),
    "sculpt_smooth": _LazyModuleFunc("sculpt_smooth", "sculpt", "op_sculpt_smooth"),
    "conform": _LazyModuleFunc("conform", "sculpt", "op_conform"),
    "join": _LazyModuleFunc("join", "parts", "op_join"),
    "scatter": _LazyModuleFunc("scatter", "parts", "op_scatter"),
    "plant": _LazyModuleFunc("plant", "parts", "op_plant"),
    "eyelids": _LazyModuleFunc("eyelids", "details", "op_eyelids"),
    "necktie": _LazyModuleFunc("necktie", "details", "op_necktie"),
    "bend": _LazyModuleFunc("bend", "sculpt", "op_bend"),
    "taper": _LazyModuleFunc("taper", "sculpt", "op_taper"),
    "twist": _LazyModuleFunc("twist", "sculpt", "op_twist"),
    "displace": _LazyModuleFunc("displace", "sculpt", "op_displace"),
    "text": _LazyModuleFunc("text", "sculpt", "op_text"),
    # Phase 5: Nodes, PBR & Lighting/Render
    "nodes_dump": _LazyModuleFunc("nodes_dump", "nodes", "op_nodes_dump"),
    "node_patch": _LazyModuleFunc("node_patch", "nodes", "op_node_patch"),
    "mat_proc": _LazyModuleFunc("mat_proc", "nodes", "op_mat_proc"),
    "pbr_folder": _LazyModuleFunc("pbr_folder", "nodes", "op_pbr_folder"),
    "compositor_dump": _LazyModuleFunc("compositor_dump", "nodes", "op_compositor_dump"),
    "compositor_patch": _LazyModuleFunc("compositor_patch", "nodes", "op_compositor_patch"),
    "light_rig": _LazyModuleFunc("light_rig", "render", "op_light_rig"),
    "light_add": _LazyModuleFunc("light_add", "render", "op_light_add"),
    "world_hdri": _LazyModuleFunc("world_hdri", "render", "op_world_hdri"),
    "world_sky": _LazyModuleFunc("world_sky", "render", "op_world_sky"),
    "render_setup": _LazyModuleFunc("render_setup", "render", "op_render_setup"),
    "look_dev": _LazyModuleFunc("look_dev", "render", "op_look_dev"),
    # Phase 6: Rigging, skinning, shape keys, animation & cameras
    "rig_add": _LazyModuleFunc("rig_add", "rig_anim", "op_rig_add"),
    "pose_normalize": _LazyModuleFunc("pose_normalize", "rig_anim", "op_pose_normalize"),
    "weights_check": _LazyModuleFunc("weights_check", "rig_anim", "op_weights_check"),
    "weights_normalize": _LazyModuleFunc("weights_normalize", "rig_anim", "op_weights_normalize"),
    "weights_transfer": _LazyModuleFunc("weights_transfer", "rig_anim", "op_weights_transfer"),
    "shapekey": _LazyModuleFunc("shapekey", "rig_anim", "op_shapekey"),
    "keyframe": _LazyModuleFunc("keyframe", "rig_anim", "op_keyframe"),
    "nla_push": _LazyModuleFunc("nla_push", "rig_anim", "op_nla_push"),
    "cam_rig": _LazyModuleFunc("cam_rig", "rig_anim", "op_cam_rig"),
    # Phase 7: Asset libraries, generative 3D & macro memory
    "asset_search": _LazyModuleFunc("asset_search", "assets", "op_asset_search"),
    "asset_import": _LazyModuleFunc("asset_import", "assets", "op_asset_import"),
    "gen3d_submit": _LazyModuleFunc("gen3d_submit", "gen3d", "op_gen3d_submit"),
    "gen3d_status": _LazyModuleFunc("gen3d_status", "gen3d", "op_gen3d_status"),
    "gen3d_import": _LazyModuleFunc("gen3d_import", "gen3d", "op_gen3d_import"),
    "memo_save": _LazyModuleFunc("memo_save", "memory", "op_memo_save"),
    "memo_get": _LazyModuleFunc("memo_get", "memory", "op_memo_get"),
    "memo_list": _LazyModuleFunc("memo_list", "memory", "op_memo_list"),
    "memo_delete": _LazyModuleFunc("memo_delete", "memory", "op_memo_delete"),
    # Quality Factory workflow
    "workflow_mode": _LazyModuleFunc("workflow_mode", "workflow", "op_workflow_mode"),
    "workflow_start": _LazyModuleFunc("workflow_start", "workflow", "op_workflow_start"),
    "workflow_item": _LazyModuleFunc("workflow_item", "workflow", "op_workflow_item"),
    "workflow_review": _LazyModuleFunc("workflow_review", "workflow", "op_workflow_review"),
    "workflow_critic": _LazyModuleFunc("workflow_critic", "workflow", "op_workflow_critic"),
    "workflow_status": _LazyModuleFunc("workflow_status", "workflow", "op_workflow_status"),
    "workflow_ref": _LazyModuleFunc("workflow_ref", "workflow", "op_workflow_ref"),
}


def _is_callable_builtin(obj: Any) -> bool:
    return isinstance(obj, (_BuiltinFunc, _LazyModuleFunc))


@dataclass(frozen=True)
class EvalResult:
    lines: int
    changed: list[str]
    warnings: list[str]
    notes: list[str] = field(default_factory=list)
    btypes: dict[str, str] = field(default_factory=dict)
    workflow_mode: str | None = None
    workflow_style: str | None = None
    acked: list[str] = field(default_factory=list)


def _lookup_name(name: str, ctx: BatchContext) -> Any:
    if name in ctx.env:
        return ctx.env[name]
    if name in _BUILTINS:
        return _BUILTINS[name]
    scene_obj = bpy.context.scene.objects.get(name)
    if scene_obj is not None:
        default_btype = "solid" if scene_obj.type == "MESH" else "object"
        btype = ctx.known_btypes.get(name, default_btype)
        wrapped = Shape(scene_obj, btype=btype, ctx=ctx)
        ctx.env[name] = wrapped
        return wrapped
    raise NameError(f"undefined name '{name}'")


def _eval_expr(node: Any, ctx: BatchContext) -> Any:
    if isinstance(node, Literal):
        return node.value

    if isinstance(node, Name):
        return _lookup_name(node.id, ctx)

    if isinstance(node, ListLit):
        return [_eval_expr(item, ctx) for item in node.items]

    if isinstance(node, TupleLit):
        return tuple(_eval_expr(item, ctx) for item in node.items)

    if isinstance(node, UnaryOp):
        val = _eval_expr(node.operand, ctx)
        if node.op == "+":
            if isinstance(val, (int, float, Vec3)) and not isinstance(val, bool):
                return +val
            raise TypeError(f"unary '+' not supported on {type(val).__name__}")
        if node.op == "-":
            if isinstance(val, (int, float, Vec3)) and not isinstance(val, bool):
                return -val
            raise TypeError(f"unary '-' not supported on {type(val).__name__}")
        raise ValueError(f"unsupported unary operator '{node.op}'")

    if isinstance(node, BinOp):
        left = _eval_expr(node.left, ctx)
        right = _eval_expr(node.right, ctx)
        op = node.op
        if op == "+":
            if isinstance(left, Shape) and isinstance(right, Shape):
                return boolean_op(ctx, "UNION", left, right)
            if isinstance(left, select.Selector) and isinstance(right, select.Selector):
                return left + right
            if isinstance(left, (int, float, Vec3)) and isinstance(right, (int, float, Vec3)):
                if not isinstance(left, bool) and not isinstance(right, bool):
                    return left + right
            raise TypeError(f"unsupported '+' between {type(left).__name__} and {type(right).__name__}")
        if op == "-":
            if isinstance(left, Shape) and isinstance(right, Shape):
                return boolean_op(ctx, "DIFFERENCE", left, right)
            if isinstance(left, (int, float, Vec3)) and isinstance(right, (int, float, Vec3)):
                if not isinstance(left, bool) and not isinstance(right, bool):
                    return left - right
            raise TypeError(f"unsupported '-' between {type(left).__name__} and {type(right).__name__}")
        if op == "&":
            if isinstance(left, Shape) and isinstance(right, Shape):
                return boolean_op(ctx, "INTERSECT", left, right)
            raise TypeError(f"unsupported '&' between {type(left).__name__} and {type(right).__name__}")
        if op == "*":
            if isinstance(left, (int, float, Vec3)) and isinstance(right, (int, float, Vec3)):
                if not isinstance(left, bool) and not isinstance(right, bool):
                    return left * right
            raise TypeError(f"unsupported '*' between {type(left).__name__} and {type(right).__name__}")
        if op == "/":
            if isinstance(left, (int, float, Vec3)) and isinstance(right, (int, float)):
                if not isinstance(left, bool) and not isinstance(right, bool):
                    if right == 0:
                        raise ZeroDivisionError("division by zero")
                    return left / right
            raise TypeError(f"unsupported '/' between {type(left).__name__} and {type(right).__name__}")
        raise ValueError(f"unsupported operator '{op}'")

    if isinstance(node, Pipe):
        left_val = _eval_expr(node.left, ctx)
        rhs = node.right
        if isinstance(rhs, Call):
            fn = _eval_expr(rhs.func, ctx)
            if not _is_callable_builtin(fn):
                raise TypeError(f"pipe target must be a Chisel function, got {type(fn).__name__}")
            args = [_eval_expr(a, ctx) for a in rhs.args]
            kwargs = {k: _eval_expr(v, ctx) for k, v in rhs.kwargs}
            return fn(ctx, left_val, *args, **kwargs)
        fn = _eval_expr(rhs, ctx)
        if not _is_callable_builtin(fn):
            raise TypeError(f"pipe target must be a Chisel function, got {type(fn).__name__}")
        return fn(ctx, left_val)

    if isinstance(node, Call):
        fn = _eval_expr(node.func, ctx)
        if not _is_callable_builtin(fn):
            raise TypeError(f"'{type(fn).__name__}' is not callable in Chisel")
        args = [_eval_expr(a, ctx) for a in node.args]
        kwargs = {k: _eval_expr(v, ctx) for k, v in node.kwargs}
        return fn(ctx, *args, **kwargs)

    if isinstance(node, Attr):
        obj = _eval_expr(node.obj, ctx)
        attr = node.name
        if isinstance(obj, Shape) and attr in _SHAPE_ATTRS:
            return getattr(obj, attr)
        if isinstance(obj, FaceRef) and attr in _FACEREF_ATTRS:
            return getattr(obj, attr)
        if isinstance(obj, Vec3) and attr in _VEC3_ATTRS:
            return getattr(obj, attr)
        raise AttributeError(f"object of type '{type(obj).__name__}' has no attribute '{attr}'")

    if isinstance(node, Index):
        obj = _eval_expr(node.obj, ctx)
        idx = _eval_expr(node.idx, ctx)
        if not isinstance(obj, (list, tuple, Vec3)):
            raise TypeError(f"'{type(obj).__name__}' is not subscriptable")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"index must be an integer, got {type(idx).__name__}")
        return obj[idx]

    raise TypeError(f"unsupported AST node '{type(node).__name__}'")


def eval_program(
    code: str,
    *,
    allow_python: bool = False,
    known_btypes: dict[str, str] | None = None,
    config: ChiselConfig | None = None,
    checkpoints: Any = None,
    approval: Any = None,
    output_dir: Path | None = None,
    dry_run: bool = False,
    workflow: Any = None,
    edits: Any = None,
) -> EvalResult:
    """Parse and execute a Chisel program inside the active Blender scene."""
    if not isinstance(code, str):
        raise ValueError("code must be a string")
    try:
        stmts: list[Stmt] = parse_program(code)
    except ParseError as exc:
        raise EvalError(exc.line, exc.message) from exc

    ctx = BatchContext(
        allow_python=allow_python,
        known_btypes=known_btypes,
        config=config,
        checkpoints=checkpoints,
        approval=approval,
        output_dir=output_dir,
        dry_run=dry_run,
        workflow=workflow,
        edits=edits,
    )
    try:
        for stmt in stmts:
            try:
                if isinstance(stmt, Assign):
                    val = _eval_expr(stmt.expr, ctx)
                    is_scratch = stmt.name.startswith("_")
                    if isinstance(val, Shape):
                        val.rename(stmt.name)
                        if is_scratch:
                            ctx.scratch_names.add(stmt.name)
                        else:
                            ctx.record_changed(val.name)
                    elif is_scratch:
                        ctx.scratch_names.add(stmt.name)
                    ctx.env[stmt.name] = val
                elif isinstance(stmt, ExprStmt):
                    val = _eval_expr(stmt.expr, ctx)
                    if isinstance(val, Shape):
                        ctx.record_changed(val.name)
                else:
                    raise TypeError(f"unknown statement '{type(stmt).__name__}'")
            except ApprovalRequiredError:
                raise
            except PermissionError as exc:
                raise PermissionError(f"fail line {stmt.line}: {exc}") from exc
            except SelectorError as exc:
                raise SelectorError(f"fail line {stmt.line}: {exc}") from exc
            except GeometryError as exc:
                raise GeometryError(f"fail line {stmt.line}: {exc}") from exc
            except EvalError:
                raise
            except Exception as exc:
                raise EvalError(stmt.line, str(exc)) from exc

        ctx.cleanup_scratch()
        scene_names = set(bpy.context.scene.objects.keys())
        surviving_changed = [name for name in ctx.changed if name in scene_names]
        btypes: dict[str, str] = {
            k: v for k, v in ctx.known_btypes.items() if k in scene_names
        }
        for shape in ctx.shapes:
            if shape.is_linked:
                btypes[shape.name] = shape.btype
        for name, val in ctx.env.items():
            if isinstance(val, Shape) and val.name in scene_names:
                btypes[val.name] = val.btype
        return EvalResult(
            lines=len(stmts),
            changed=surviving_changed,
            warnings=list(ctx.warnings),
            notes=list(ctx.notes),
            btypes=btypes,
            workflow_mode=ctx.config.workflow_mode,
            workflow_style=ctx.config.workflow_style,
            acked=sorted(ctx.acked),
        )
    finally:
        ctx.cleanup()
