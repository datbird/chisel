"""Chisel v2 Blender engine. All methods run strictly on Blender's main thread."""

from __future__ import annotations

import copy
import math
import re
import sys
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector

from .check import ObjectCheck, check_object, find_overlaps
from .compat import eevee_engine_id, preserve_user_state
from .edits import EditTracker
from .lang import GeometryError, eval_program
from .modules import subspec_text
from .modules.evidence import evidence_row, seal as seal_evidence
from .modules.workflow import QualityFactory
from .prefs import ChiselConfig
from .records import record_scene
from .merge import install_handlers
from .rollback import SceneSnapshot
from .safety import (
    ApprovalQueue,
    CheckpointStore,
    PresenceState,
)
from .summary import format_fail_summary, format_ok_summary, structured_error_hint
from .vision import (
    apply_diagnostic_overlay,
    ascii_projection,
    load_image_fit,
    load_image_rgba_bytes,
    revert_diagnostic_overlay,
    rna_introspect,
    stitch_contact_sheet,
)

VERSION = "0.3.2"
_VALID_VIEWS = ("iso", "front", "top", "right", "back", "left", "camera")
_VALID_CAPTURE_MODES = ("single", "sheet4", "sheet6", "frames", "compare")


def _output_png_path(root: Path, filename: str) -> Path:
    if not isinstance(filename, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", filename
    ):
        raise ValueError("Output must be a simple filename, not a path")
    if not filename.lower().endswith(".png"):
        raise ValueError("Output filename must end in .png")
    resolved_root = root.resolve()
    path = resolved_root / filename
    if path.exists() or path.is_symlink():
        raise ValueError("Refusing to overwrite an existing output")
    resolved_root.mkdir(parents=True, exist_ok=True)
    return path


def _available_engines() -> set[str]:
    prop = bpy.types.RenderSettings.bl_rna.properties.get("engine")
    engines = {item.identifier for item in prop.enum_items} if prop is not None else set()
    for sub in bpy.types.RenderEngine.__subclasses__():
        bl_id = getattr(sub, "bl_idname", None)
        if bl_id:
            engines.add(bl_id)
    return engines


def _ensure_cycles_available() -> None:
    if "CYCLES" not in _available_engines():
        try:
            import addon_utils

            addon_utils.enable("cycles", default_set=False, persistent=False)
        except Exception:
            pass
    if "CYCLES" not in _available_engines():
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
        except Exception:
            pass
    if "CYCLES" not in _available_engines():
        raise RuntimeError("CYCLES render engine is unavailable")


def _world_bbox_for_objects(objs: list[bpy.types.Object]) -> tuple[list[float], list[float]]:
    mins = [math.inf, math.inf, math.inf]
    maxs = [-math.inf, -math.inf, -math.inf]
    found = False
    for obj in objs:
        for corner in obj.bound_box:
            pt = obj.matrix_world @ Vector(corner)
            found = True
            for i in range(3):
                if pt[i] < mins[i]:
                    mins[i] = pt[i]
                if pt[i] > maxs[i]:
                    maxs[i] = pt[i]
    if not found:
        return ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    return (mins, maxs)


def _object_metrics(
    obj: bpy.types.Object,
    depsgraph: Any,
    wanted: set[str] | None = None,
) -> dict[str, Any]:
    """Compute object metrics filtered by requested fields (or full metrics if wanted is None)."""
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    if corners:
        bmin = [round(min(c[i] for c in corners), 4) for i in range(3)]
        bmax = [round(max(c[i] for c in corners), 4) for i in range(3)]
    else:
        loc = [round(v, 4) for v in obj.location]
        bmin = list(loc)
        bmax = list(loc)
    center = [round((bmin[i] + bmax[i]) * 0.5, 4) for i in range(3)]
    dims = [round(v, 4) for v in obj.dimensions]

    full_legacy = wanted is None
    want_bbox = full_legacy or "bbox" in wanted or "topology" in wanted
    want_topo = full_legacy or "topology" in wanted

    row: dict[str, Any] = {
        "name": obj.name,
        "type": obj.type,
        "dims": dims,
        "center": center,
    }
    if want_bbox:
        row["bbox"] = [bmin, bmax]

    if obj.type == "MESH" and (want_topo or want_bbox):
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        tris = 0
        manifold = False
        volume = 0.0
        if eval_mesh is not None:
            try:
                bm = bmesh.new()
                try:
                    bm.from_mesh(eval_mesh)
                    bmesh.ops.transform(bm, matrix=eval_obj.matrix_world, verts=bm.verts)
                    if eval_obj.matrix_world.determinant() < 0:
                        bmesh.ops.reverse_faces(bm, faces=bm.faces)
                    if bm.verts:
                        xs = [v.co.x for v in bm.verts]
                        ys = [v.co.y for v in bm.verts]
                        zs = [v.co.z for v in bm.verts]
                        bmin = [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)]
                        bmax = [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)]
                        if want_bbox:
                            row["bbox"] = [bmin, bmax]
                        row["center"] = [round((bmin[i] + bmax[i]) * 0.5, 4) for i in range(3)]
                        row["dims"] = [round(bmax[i] - bmin[i], 4) for i in range(3)]
                    if want_topo:
                        tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)
                        nan_verts = any(not all(math.isfinite(c) for c in v.co) for v in bm.verts)
                        manifold = (
                            len(bm.faces) > 0
                            and not nan_verts
                            and all(e.is_manifold for e in bm.edges)
                            and all(v.is_manifold for v in bm.verts)
                        )
                        if len(bm.faces) > 0 and not nan_verts:
                            volume = round(abs(bm.calc_volume(signed=True)), 6)
                finally:
                    bm.free()
            finally:
                eval_obj.to_mesh_clear()

        if want_topo:
            row["tris"] = tris
            row["manifold"] = manifold
            row["volume"] = volume

    if wanted is not None:
        if "materials" in wanted and obj.data is not None and hasattr(obj.data, "materials"):
            row["materials"] = [m.name for m in obj.data.materials if m is not None]
        if "modifiers" in wanted:
            row["modifiers"] = [
                {"name": m.name, "type": m.type, "vp": bool(m.show_viewport), "ren": bool(m.show_render)}
                for m in obj.modifiers
            ]
        if "uv" in wanted and obj.type == "MESH" and obj.data is not None:
            row["uv_layers"] = [u.name for u in obj.data.uv_layers]
        if "rig" in wanted:
            row["vertex_groups"] = [g.name for g in obj.vertex_groups]
            if obj.type == "ARMATURE" and obj.data is not None:
                row["bones"] = [b.name for b in obj.data.bones]
        if "collections" in wanted:
            row["collections"] = [c.name for c in obj.users_collection]
        if "evidence" in wanted:
            row["evidence"] = evidence_row(obj)
        if "parent" in wanted:
            row["parent"] = obj.parent.name if obj.parent is not None else None

    return row


class Engine:
    """Chisel scene and language execution engine."""

    def __init__(
        self,
        output_dir: str | Path,
        allow_python: bool = False,
        config: ChiselConfig | None = None,
    ):
        self.output_dir = Path(output_dir)
        if config is not None:
            self.config = config.copy()
            if allow_python:
                self.config.allow_python = True
        else:
            gate = "off" if bpy.app.background else "destructive"
            self.config = ChiselConfig(allow_python=allow_python, approval_gate=gate)
        self._btypes: dict[str, str] = {}
        self.checkpoints = CheckpointStore(max_items=8)
        self.approval = ApprovalQueue()
        self.presence = PresenceState()
        self.workflow = QualityFactory()
        self.edits = EditTracker()
        install_handlers()
        self._inspect_handles: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    @property
    def allow_python(self) -> bool:
        return bool(self.config.allow_python)

    def update_config(self, cfg: ChiselConfig) -> None:
        self.config = cfg.copy()

    def dispatch(self, method: str | None, params: dict[str, Any]) -> Any:
        self.presence.begin(str(method or ""))
        try:
            if method == "ping":
                res = self.ping()
            elif method == "spec":
                res = self.spec(**params)
            elif method == "config":
                res = self.set_config(**params)
            elif method == "approve":
                res = self.approve(**params)
            elif method == "eval":
                res = self.eval(**params)
            elif method == "inspect":
                res = self.inspect(**params)
            elif method == "capture":
                res = self.capture(**params)
            elif method == "export":
                res = self.export(**params)
            else:
                raise ValueError(f"Unknown method: {method}")
            summary = res.get("summary", "") if isinstance(res, dict) else ""
            self.presence.end(str(summary))
            return res
        except Exception as exc:
            self.presence.end(f"err: {exc}")
            raise

    def ping(self) -> dict[str, Any]:
        return {
            "ok": True,
            "version": VERSION,
            "blender": ".".join(str(x) for x in bpy.app.version),
            "profile": self.config.profile,
            "allow_python": self.allow_python,
            "enabled_modules": self.config.enabled_modules(),
            "toggles": self.config.to_dict(),
            "pending_approvals": self.approval.list_pending(),
        }

    def spec(self, topic: str = "modules") -> dict[str, Any]:
        return {"topic": topic, "text": subspec_text(topic, self.config)}

    def set_config(self, **updates: Any) -> dict[str, Any]:
        if "profile" in updates:
            profile = str(updates.pop("profile"))
            self.config = ChiselConfig.for_profile(profile, **updates)
        else:
            data = self.config.to_dict()
            data.update(updates)
            self.config = ChiselConfig.from_dict(data)
        return {"ok": True, "profile": self.config.profile, "toggles": self.config.to_dict()}

    def approve(self, approval_id: str | None = None, reject: bool = False) -> dict[str, Any]:
        ids = self.approval.reject(approval_id) if reject else self.approval.approve(approval_id)
        return {"ok": True, "ids": ids, "pending": self.approval.list_pending()}

    def eval(self, code: str, dry_run: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        scene = bpy.context.scene
        pre_warnings: list[str] = []

        if self.config.approval_gate == "all" and not dry_run:
            try:
                self.approval.check(
                    self.config,
                    "eval",
                    code.strip().splitlines()[0][:60] if isinstance(code, str) and code.strip() else "eval",
                    destructive=False,
                )
            except Exception as exc:
                err_msg = str(exc)
                hint = structured_error_hint(exc)
                return {
                    "ok": False,
                    "rolled_back": False,
                    "error": err_msg,
                    "hint": hint,
                    "summary": format_fail_summary(err_msg, 1, hint=hint),
                }

        with preserve_user_state(force_object_mode=True):
            tracking = bool(self.config.interrupt_on_user_edit)
            before: dict[str, Any] = {}
            if tracking:
                before = self.edits.begin(scene)
                news = self.edits.news()
                pre_warnings += [f"user edit  {line}" for line in news]
                if news and self.config.lock_user_edits:
                    pre_warnings.append("user edits are locked; call ack('name') before changing one")

            snapshot = SceneSnapshot.capture(scene)
            wf_backup = copy.deepcopy(self.workflow)
            wf_run = copy.deepcopy(self.workflow) if dry_run else self.workflow

            try:
                result = eval_program(
                    code,
                    allow_python=self.allow_python,
                    known_btypes=self._btypes,
                    config=self.config,
                    checkpoints=self.checkpoints,
                    approval=self.approval,
                    output_dir=self.output_dir,
                    dry_run=dry_run,
                    workflow=wf_run,
                    edits=self.edits if tracking else None,
                )
                acked = set(result.acked)
                after = record_scene(scene)
                seal_evidence(scene, after)
                if tracking:
                    if self.config.lock_user_edits:
                        self.edits.guard(before, after, acked)
                depsgraph = bpy.context.evaluated_depsgraph_get()

                changed_checks: list[ObjectCheck] = []
                changed_by_name: dict[str, ObjectCheck] = {}
                for name in result.changed:
                    obj = scene.objects.get(name)
                    if obj is None or obj.type != "MESH":
                        continue
                    btype = result.btypes.get(name, self._btypes.get(name, "solid"))
                    chk = check_object(obj, depsgraph, btype=btype)
                    if self.config.strict_manifold_gate and chk.btype == "solid" and not chk.manifold:
                        raise GeometryError(
                            f"object '{chk.name}' is non-manifold ({chk.manifold_reason})"
                        )
                    changed_checks.append(chk)
                    changed_by_name[name] = chk

                overlaps: list[tuple[str, str]] = []
                if self.config.auto_overlap_warnings:
                    visible_checks: list[ObjectCheck] = []
                    visible_objs: dict[str, bpy.types.Object] = {}
                    for obj in scene.objects:
                        if obj.type != "MESH" or not obj.visible_get():
                            continue
                        visible_objs[obj.name] = obj
                        if obj.name in changed_by_name:
                            visible_checks.append(changed_by_name[obj.name])
                        else:
                            visible_checks.append(
                                check_object(
                                    obj,
                                    depsgraph,
                                    btype=self._btypes.get(obj.name, "solid"),
                                )
                            )
                    overlaps = find_overlaps(
                        visible_checks,
                        objs_by_name=visible_objs,
                        depsgraph=depsgraph,
                    )
                    # what already overlapped before this batch was reported then
                    overlaps = [p for p in overlaps if p[0] in changed_by_name or p[1] in changed_by_name]

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                all_warnings = (
                    pre_warnings
                    + [f"{a} overlaps {b}" for a, b in overlaps]
                    + list(result.warnings)
                )
                summary_text = format_ok_summary(
                    result.lines,
                    elapsed_ms,
                    changed_checks,
                    pre_warnings + list(result.warnings),
                    overlaps,
                    notes=result.notes,
                    dry_run=dry_run,
                )

                if tracking:
                    self.edits.mark_reported()
                if dry_run:
                    snapshot.restore(scene)
                    if tracking:
                        self.edits.resync(scene)
                    return {
                        "ok": True,
                        "dry_run": True,
                        "summary": summary_text,
                        "lines": result.lines,
                        "changed": result.changed,
                        "notes": result.notes,
                        "warnings": all_warnings,
                    }

                self._btypes.update(result.btypes)
                if result.workflow_mode is not None:
                    self.config.workflow_mode = result.workflow_mode
                if result.workflow_style is not None:
                    self.config.workflow_style = result.workflow_style
                self.workflow.mark_build_changed(result.changed)
                snapshot.discard()
                if tracking:
                    if not self.config.lock_user_edits:
                        acked = set(self.edits.locks)
                    self.edits.commit(scene, after, acked)
                if self.config.single_turn_undo and not bpy.app.background:
                    try:
                        bpy.ops.ed.undo_push(message="Chisel eval")
                    except Exception:
                        pass

                return {
                    "ok": True,
                    "summary": summary_text,
                    "lines": result.lines,
                    "changed": result.changed,
                    "notes": result.notes,
                    "warnings": all_warnings,
                }
            except Exception as exc:
                snapshot.restore(scene)
                self.workflow = wf_backup
                if tracking:
                    self.edits.mark_reported()
                    self.edits.resync(scene)
                line_count = (
                    max(
                        1,
                        sum(
                            1
                            for ln in code.splitlines()
                            if ln.strip() and not ln.strip().startswith("#")
                        ),
                    )
                    if isinstance(code, str)
                    else 1
                )
                err_msg = str(exc)
                hint = structured_error_hint(exc)
                return {
                    "ok": False,
                    "rolled_back": True,
                    "error": err_msg,
                    "hint": hint,
                    "warnings": pre_warnings,
                    "summary": "\n".join(
                        [format_fail_summary(err_msg, line_count, hint=hint)]
                        + [f"warn  {w}" for w in pre_warnings]
                    ),
                }

    def inspect(
        self,
        names: list[str] | None = None,
        limit: int = 20,
        fields: str | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer from 1 to 500")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be an integer >= 0")
        if names is not None:
            if not isinstance(names, list) or len(names) > 500:
                raise ValueError("names must be a list of at most 500 names")
            if not all(isinstance(n, str) and n for n in names):
                raise ValueError("names must contain nonempty strings")
            name_set = set(names)
        else:
            name_set = None

        scene = bpy.context.scene

        # Special fields shortcuts: "rna:<TypeOrOp>", "handle:<id>", "ascii" / "ascii:front"
        if fields:
            f_str = fields.strip()
            if f_str.startswith("rna:"):
                return rna_introspect(f_str[4:].strip(), limit=limit)
            if f_str.startswith("handle:"):
                hid = f_str[7:].strip()
                cached = self._inspect_handles.get(hid)
                if cached is None:
                    raise ValueError(f"inspect handle '{hid}' expired or unknown")
                page = cached[offset : offset + limit]
                return {
                    "handle": hid,
                    "total": len(cached),
                    "offset": offset,
                    "count": len(page),
                    "objects": page,
                }
            tokens = [t.strip().lower() for t in f_str.split(",") if t.strip()]
            if len(tokens) == 1 and (tokens[0] == "ascii" or tokens[0].startswith("ascii:")):
                plane = tokens[0].split(":", 1)[1] if ":" in tokens[0] else "top"
                return {"ascii": ascii_projection(scene, plane=plane, names=name_set)}
            wanted: set[str] | None = set(tokens)
            want_ascii = "ascii" in wanted
            wanted.discard("ascii")
        else:
            wanted = None
            want_ascii = False

        matching = sorted(
            (o for o in scene.objects if name_set is None or o.name in name_set),
            key=lambda o: o.name,
        )
        depsgraph = bpy.context.evaluated_depsgraph_get()

        # Compact basic mode only when fields="basic" explicitly requested; default preserves full v1 keys
        # unless fields is given (keeps Phase 4/5 inspect tests 100% compatible!).
        page_objs = matching[offset : offset + limit]
        rows = [_object_metrics(obj, depsgraph, wanted=wanted) for obj in page_objs]

        out: dict[str, Any] = {
            "total": len(matching),
            "count": len(rows),
            "objects": rows,
        }
        if offset:
            out["offset"] = offset
        if len(matching) > offset + limit:
            all_rows = [_object_metrics(obj, depsgraph, wanted=wanted) for obj in matching]
            hid = uuid.uuid4().hex[:8]
            self._inspect_handles[hid] = all_rows
            if len(self._inspect_handles) > 16:
                self._inspect_handles.popitem(last=False)
            out["handle"] = hid
        if want_ascii:
            out["ascii"] = ascii_projection(scene, plane="top", names=name_set)
        return out

    def _enable_cycles_gpu_if_available(self, scene: Any) -> None:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for dev_type in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = dev_type
                    prefs.get_devices()
                    devs = [d for d in prefs.devices if d.type == dev_type]
                    if devs:
                        for d in devs:
                            d.use = True
                        scene.cycles.device = "GPU"
                        return
                except Exception:
                    continue
        except Exception:
            pass
        scene.cycles.device = "CPU"

    def _render_single_frame(
        self,
        scene: Any,
        out_path: Path,
        width: int,
        height: int,
        engine_override: str = "auto",
    ) -> None:
        render = scene.render
        render.filepath = str(out_path)
        render.resolution_x = width
        render.resolution_y = height
        render.resolution_percentage = 100
        render.image_settings.file_format = "PNG"
        render.use_file_extension = True

        eng = str(engine_override or "auto").strip().lower()
        if eng == "cycles":
            _ensure_cycles_available()
            render.engine = "CYCLES"
            self._enable_cycles_gpu_if_available(scene)
            cycles = scene.cycles
            cycles.samples = 24
            if hasattr(cycles, "use_adaptive_sampling"):
                cycles.use_adaptive_sampling = True
            if hasattr(cycles, "use_denoising"):
                cycles.use_denoising = True
            if hasattr(cycles, "time_limit"):
                cycles.time_limit = 12.0
            bpy.ops.render.render(write_still=True)
            return

        if not self.config.capture_fast_preview and eng == "auto":
            bpy.ops.render.render(write_still=True)
            return

        use_cycles_directly = eng == "auto" and bpy.app.background and sys.platform.startswith("linux")
        if not use_cycles_directly:
            engines = _available_engines()
            eevee_id = eevee_engine_id(engines)
            try:
                render.engine = eevee_id
                bpy.ops.render.render(write_still=True)
            except RuntimeError:
                use_cycles_directly = True

        if use_cycles_directly:
            _ensure_cycles_available()
            render.engine = "CYCLES"
            cycles = scene.cycles
            cycles.device = "CPU"
            cycles.samples = 8
            if hasattr(cycles, "use_adaptive_sampling"):
                cycles.use_adaptive_sampling = True
            if hasattr(cycles, "time_limit"):
                cycles.time_limit = 6.0
            if hasattr(cycles, "use_denoising"):
                cycles.use_denoising = False
            if hasattr(cycles, "max_bounces"):
                cycles.max_bounces = 2
            bpy.ops.render.render(write_still=True)

    def _position_camera(
        self,
        cam_obj: Any,
        cam_data: Any,
        view: str,
        center: Vector,
        radius: float,
    ) -> None:
        dir_map = {
            "iso": Vector((1.0, -1.0, 0.8)).normalized(),
            "front": Vector((0.0, -1.0, 0.0)),
            "back": Vector((0.0, 1.0, 0.0)),
            "top": Vector((0.0, 0.0, 1.0)),
            "right": Vector((1.0, 0.0, 0.0)),
            "left": Vector((-1.0, 0.0, 0.0)),
        }
        view_dir = dir_map[view]
        fov = cam_data.angle
        dist = (radius / math.sin(max(fov * 0.5, 0.1))) * 1.25
        cam_obj.location = center + view_dir * dist
        cam_data.clip_start = min(0.1, dist * 0.01)
        cam_data.clip_end = max(1000.0, dist * 10.0)
        look_dir = (center - cam_obj.location).normalized()
        cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()

    def capture(
        self,
        filename: str = "preview.png",
        view: str = "iso",
        size: int = 512,
        mode: str = "single",
        overlay: str = "none",
        engine: str = "auto",
        target: str | None = None,
    ) -> dict[str, Any]:
        from .modules import scan

        if scan.is_view(view):
            with preserve_user_state(force_object_mode=True):
                return scan.capture(
                    self.config, view, size, target, overlay, _output_png_path(self.output_dir, filename)
                )
        at_frame: int | None = None
        at_view: str | None = None
        if view.startswith("camera@") and view[7:].isdigit():
            view, at_frame = "camera", int(view[7:])
        elif re.fullmatch(r"camera@v\d+", view):
            view, at_view, at_frame = "camera", view[7:], scan.view_frame(view[7:])
        if view not in _VALID_VIEWS:
            raise ValueError(f"view must be one of {_VALID_VIEWS}")
        mode_lower = mode.lower().strip()
        if mode_lower not in _VALID_CAPTURE_MODES:
            raise ValueError(f"mode must be one of {_VALID_CAPTURE_MODES}")
        eng_lower = str(engine or "auto").strip().lower()
        if eng_lower not in ("auto", "cycles", "eevee"):
            raise ValueError("engine must be 'auto', 'cycles', or 'eevee'")
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            raise ValueError("size must be a number")
        clamped_size = max(64, min(1024, int(size)))
        # in a compare, target is a part of the video frame
        crop = target if mode_lower == "compare" and at_frame is not None else None
        ref = self.workflow.refs.get(view) if mode_lower == "compare" else None
        if mode_lower == "compare" and ref is None and (
            view != "camera" or bpy.context.scene.camera is None
        ):
            raise ValueError(
                f"compare needs workflow_ref('{view}', image), or view='camera' in a solved place"
            )
        path = _output_png_path(self.output_dir, filename)

        scene = bpy.context.scene
        render = scene.render
        saved_attrs = {
            "filepath": render.filepath,
            "resolution_x": render.resolution_x,
            "resolution_y": render.resolution_y,
            "resolution_percentage": render.resolution_percentage,
            "engine": render.engine,
            "use_file_extension": render.use_file_extension,
        }
        saved_format = render.image_settings.file_format
        saved_camera = scene.camera
        saved_frame = scene.frame_current

        saved_cycles: dict[str, Any] = {}
        if hasattr(scene, "cycles"):
            for attr in ("device", "samples", "use_denoising", "max_bounces", "use_adaptive_sampling", "time_limit"):
                if hasattr(scene.cycles, attr):
                    saved_cycles[attr] = getattr(scene.cycles, attr)

        temp_cam_obj = None
        temp_cam_data = None
        temp_light_obj = None
        temp_light_data = None
        overlay_cleanups: list[tuple[Any, Any]] = []
        temp_tile_paths: list[Path] = []

        try:
            if at_frame is not None:
                scene.frame_set(at_frame)
            if crop is not None and scan.folder(scene) is not None:
                target = None
            mesh_objs = [o for o in scene.objects if o.type == "MESH" and o.visible_get()]
            isolate_names: set[str] | None = None
            if target:
                import fnmatch

                pats = [p.strip() for p in str(target).split(",") if p.strip()]
                matched = [
                    o
                    for o in mesh_objs
                    if any(fnmatch.fnmatch(o.name, p) or o.name == p for p in pats)
                ]
                if matched:
                    mesh_objs = matched
                    isolate_names = {o.name for o in matched}

            overlay_cleanups = apply_diagnostic_overlay(
                scene, overlay, isolate_names=isolate_names
            )

            ov_norm = str(overlay or "none").strip().lower()
            if (
                ov_norm not in ("clay", "silhouette", "sil")
                and self.config.capture_temp_light
                and not any(o.type == "LIGHT" and o.visible_get() for o in scene.objects)
            ):
                temp_light_data = bpy.data.lights.new("_chisel_tmp_sun", type="SUN")
                temp_light_data.energy = 3.0
                temp_light_obj = bpy.data.objects.new("_chisel_tmp_sun", temp_light_data)
                temp_light_obj.rotation_euler = (math.radians(45), 0.0, math.radians(35))
                scene.collection.objects.link(temp_light_obj)

            bmin, bmax = _world_bbox_for_objects(mesh_objs)
            center = Vector(((bmin[i] + bmax[i]) * 0.5 for i in range(3)))
            half_extents = Vector(((bmax[i] - bmin[i]) * 0.5 for i in range(3)))
            radius = max(half_extents.length, 0.002)

            if ref is not None:
                photo = load_image_fit(Path(ref), clamped_size)
                w, h = photo[0], photo[1]
                if view != "camera" or scene.camera is None:
                    temp_cam_data = bpy.data.cameras.new("_chisel_tmp_cam")
                    temp_cam_data.lens = 50.0
                    temp_cam_obj = bpy.data.objects.new("_chisel_tmp_cam", temp_cam_data)
                    scene.collection.objects.link(temp_cam_obj)
                    self._position_camera(
                        temp_cam_obj, temp_cam_data, "iso" if view == "camera" else view, center, radius
                    )
                    scene.camera = temp_cam_obj
                tile_path = path.with_name(f".tile_{uuid.uuid4().hex[:8]}.png")
                temp_tile_paths.append(tile_path)
                self._render_single_frame(scene, tile_path, w, h, engine_override=eng_lower)
                tiles = [photo, load_image_rgba_bytes(tile_path)]
                total_w, total_h = stitch_contact_sheet(tiles, cols=2 if h >= w else 1, out_path=path)
                self.workflow.record_capture(
                    str(path), view=view, mode=mode_lower, overlay=overlay, engine=eng_lower, target=target
                )
                return {"file": path.name, "width": total_w, "height": total_h, "mode": mode_lower}

            if mode_lower == "compare":
                from .modules.realplace import compare_photo

                photo_path = path.with_name(f".photo_{uuid.uuid4().hex[:8]}.png")
                temp_tile_paths.append(photo_path)
                exact = scan.compare_camera(
                    self.config, scene, at_view or scene.frame_current, clamped_size, crop, photo_path
                ) if at_frame is not None else None
                if exact is not None:
                    temp_cam_obj, temp_cam_data, info = exact
                    scene.camera = temp_cam_obj
                    photo_frame = info["frame"]
                    w, h = info["width"], info["height"]
                    pw, ph, photo = load_image_rgba_bytes(photo_path)
                    bpy.context.view_layer.update()
                else:
                    scale = clamped_size / max(render.resolution_x, render.resolution_y)
                    w = max(16, round(render.resolution_x * scale))
                    h = max(16, round(render.resolution_y * scale))
                    pw, ph, photo, photo_frame = compare_photo(scene, w, h)
                    scene.frame_set(photo_frame)
                if temp_light_obj is not None:
                    # a sun cannot reach into a closed room, so light it from the camera
                    bpy.data.objects.remove(temp_light_obj, do_unlink=True)
                    bpy.data.lights.remove(temp_light_data)
                    temp_light_data = bpy.data.lights.new("_chisel_tmp_lamp", type="POINT")
                    temp_light_data.energy = 12.0 * max(1.0, radius) ** 2
                    temp_light_data.shadow_soft_size = 0.3
                    temp_light_obj = bpy.data.objects.new("_chisel_tmp_lamp", temp_light_data)
                    scene.collection.objects.link(temp_light_obj)
                    temp_light_obj.location = scene.camera.matrix_world.translation
                tile_path = path.with_name(f".tile_{uuid.uuid4().hex[:8]}.png")
                temp_tile_paths.append(tile_path)
                self._render_single_frame(scene, tile_path, w, h, engine_override=eng_lower)
                tiles = [(pw, ph, photo), load_image_rgba_bytes(tile_path)]
                total_w, total_h = stitch_contact_sheet(tiles, cols=2 if h >= w else 1, out_path=path)
                return {
                    "file": path.name, "width": total_w, "height": total_h,
                    "mode": mode_lower, "frame": photo_frame,
                }

            if mode_lower == "single":
                active_view = "iso" if (view == "camera" and scene.camera is None) else view
                if active_view == "camera":
                    scale = clamped_size / max(render.resolution_x, render.resolution_y)
                    width = max(16, round(render.resolution_x * scale))
                    height = max(16, round(render.resolution_y * scale))
                else:
                    width = clamped_size
                    height = clamped_size
                    temp_cam_data = bpy.data.cameras.new("_chisel_tmp_cam")
                    temp_cam_data.lens = 35.0
                    temp_cam_obj = bpy.data.objects.new("_chisel_tmp_cam", temp_cam_data)
                    scene.collection.objects.link(temp_cam_obj)
                    self._position_camera(temp_cam_obj, temp_cam_data, active_view, center, radius)
                    scene.camera = temp_cam_obj

                self._render_single_frame(scene, path, width, height, engine_override=eng_lower)
                if not path.is_file():
                    raise RuntimeError("Render did not produce a PNG")
                self.workflow.record_capture(
                    str(path),
                    view=active_view,
                    mode=mode_lower,
                    overlay=overlay,
                    engine=eng_lower,
                    target=target,
                )
                return {"file": path.name, "width": width, "height": height, "mode": mode_lower}

            # Multi-view or animation frame-strip contact sheet
            temp_cam_data = bpy.data.cameras.new("_chisel_tmp_cam")
            temp_cam_data.lens = 35.0
            temp_cam_obj = bpy.data.objects.new("_chisel_tmp_cam", temp_cam_data)
            scene.collection.objects.link(temp_cam_obj)

            if mode_lower == "sheet4":
                views = ["iso", "front", "right", "top"]
                cols = 2
                tile_size = max(128, clamped_size // 2)
                tiles: list[tuple[int, int, bytes]] = []
                scene.camera = temp_cam_obj
                for idx, vname in enumerate(views):
                    self._position_camera(temp_cam_obj, temp_cam_data, vname, center, radius)
                    tile_path = path.with_name(f".tile_{uuid.uuid4().hex[:8]}_{idx}.png")
                    temp_tile_paths.append(tile_path)
                    self._render_single_frame(scene, tile_path, tile_size, tile_size, engine_override=eng_lower)
                    tiles.append(load_image_rgba_bytes(tile_path))
            elif mode_lower == "sheet6":
                views = ["iso", "front", "back", "right", "left", "top"]
                cols = 3
                tile_size = max(128, clamped_size // 2)
                tiles = []
                scene.camera = temp_cam_obj
                for idx, vname in enumerate(views):
                    self._position_camera(temp_cam_obj, temp_cam_data, vname, center, radius)
                    tile_path = path.with_name(f".tile_{uuid.uuid4().hex[:8]}_{idx}.png")
                    temp_tile_paths.append(tile_path)
                    self._render_single_frame(scene, tile_path, tile_size, tile_size, engine_override=eng_lower)
                    tiles.append(load_image_rgba_bytes(tile_path))
            else:
                # mode == "frames": sample 4 evenly spaced timeline frames
                f_start = int(scene.frame_start)
                f_end = max(f_start, int(scene.frame_end))
                if f_end == f_start:
                    frames = [f_start]
                else:
                    frames = [
                        round(f_start + (f_end - f_start) * (i / 3.0)) for i in range(4)
                    ]
                cols = 2
                tile_size = max(128, clamped_size // 2)
                tiles = []
                if view != "camera" or saved_camera is None:
                    self._position_camera(
                        temp_cam_obj,
                        temp_cam_data,
                        "iso" if view == "camera" else view,
                        center,
                        radius,
                    )
                    scene.camera = temp_cam_obj
                for idx, fr in enumerate(frames):
                    scene.frame_set(fr)
                    tile_path = path.with_name(f".tile_{uuid.uuid4().hex[:8]}_{idx}.png")
                    temp_tile_paths.append(tile_path)
                    self._render_single_frame(scene, tile_path, tile_size, tile_size, engine_override=eng_lower)
                    tiles.append(load_image_rgba_bytes(tile_path))

            total_w, total_h = stitch_contact_sheet(tiles, cols=cols, out_path=path)
            self.workflow.record_capture(
                str(path),
                view=view,
                mode=mode_lower,
                overlay=overlay,
                engine=eng_lower,
                target=target,
            )
            return {
                "file": path.name,
                "width": total_w,
                "height": total_h,
                "mode": mode_lower,
                "tiles": len(tiles),
            }
        finally:
            revert_diagnostic_overlay(overlay_cleanups)
            for tp in temp_tile_paths:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass
            scene.frame_set(saved_frame)
            scene.camera = saved_camera
            if hasattr(scene, "cycles"):
                for attr, val in saved_cycles.items():
                    try:
                        setattr(scene.cycles, attr, val)
                    except Exception:
                        pass
            for attr, val in saved_attrs.items():
                setattr(render, attr, val)
            render.image_settings.file_format = saved_format
            if temp_cam_obj is not None:
                bpy.data.objects.remove(temp_cam_obj, do_unlink=True)
            if temp_cam_data is not None:
                bpy.data.cameras.remove(temp_cam_data)
            if temp_light_obj is not None:
                bpy.data.objects.remove(temp_light_obj, do_unlink=True)
            if temp_light_data is not None:
                bpy.data.lights.remove(temp_light_data)

    def export(self, path: str, fmt: str = "glb", preset: str = "raw") -> dict[str, Any]:
        from .modules.export_presets import run_export

        if self.config.workflow_mode == "factory":
            ok, reason = self.workflow.check_export_ready()
            if not ok:
                raise PermissionError(
                    f"Quality Factory export gate blocked: {reason}. "
                    "Call workflow_status() to see remaining gates or workflow_mode('off') to bypass."
                )

        with preserve_user_state(force_object_mode=True):
            return run_export(
                bpy.context.scene,
                path=path,
                fmt=fmt,
                preset=preset,
                cfg=self.config,
                edits=self.edits,
            )
