"""Target-aware export presets and scene preflight checks for Chisel v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bmesh
import bpy

from ..prefs import ChiselConfig

VALID_EXPORT_PRESETS = ("raw", "unity", "unreal", "godot", "print_mm")
VALID_EXPORT_FMTS = ("glb", "fbx", "obj", "stl", "blend", "3mf")

_GAME_PRESETS = ("unity", "unreal", "godot")


def _filter_op_kwargs(op: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter operator kwargs against op.get_rna_type().properties for Blender 4.2/5.x safety."""
    get_rna = getattr(op, "get_rna_type", None)
    if callable(get_rna):
        rna = get_rna()
        props = getattr(rna, "properties", None)
        if props is not None:
            valid = {prop.identifier for prop in props}
            return {k: v for k, v in kwargs.items() if k in valid}
    return dict(kwargs)


def _call_op(op: Any, **kwargs: Any) -> Any:
    return op(**_filter_op_kwargs(op, kwargs))


def _is_visible_mesh(obj: bpy.types.Object, scene: bpy.types.Scene) -> bool:
    if obj.type != "MESH" or obj.data is None:
        return False
    if obj.hide_viewport:
        return False
    try:
        if obj.hide_get():
            return False
    except Exception:
        pass
    try:
        if bpy.context.scene == scene and not obj.visible_get():
            return False
    except Exception:
        pass
    return True


def preflight_scene(scene: bpy.types.Scene, preset: str) -> list[str]:
    """Inspect visible MESH objects and images for export readiness issues."""
    if not isinstance(preset, str):
        raise ValueError("preset must be a string")
    preset_lower = preset.lower().strip()
    if preset_lower not in VALID_EXPORT_PRESETS:
        raise ValueError(
            f"Unsupported export preset '{preset}'; use {VALID_EXPORT_PRESETS}"
        )

    issues: list[str] = []

    for obj in scene.objects:
        if not _is_visible_mesh(obj, scene):
            continue

        sx, sy, sz = obj.scale
        if any(abs(s - 1.0) > 1e-4 for s in (sx, sy, sz)):
            issues.append(
                f"unapplied non-identity scale on '{obj.name}': ({sx:.4g}, {sy:.4g}, {sz:.4g})"
            )

        if preset_lower in _GAME_PRESETS and len(obj.data.uv_layers) == 0:
            issues.append(
                f"missing UVs on '{obj.name}' (recommended for '{preset_lower}' preset)"
            )

        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            if len(bm.faces) == 0:
                issues.append(f"non-manifold empty mesh on '{obj.name}' (0 faces)")
            else:
                boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
                non_manifold_edges = sum(
                    1 for e in bm.edges if not e.is_manifold and not e.is_boundary
                )
                non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)
                if non_manifold_edges or boundary_edges or non_manifold_verts:
                    parts: list[str] = []
                    if non_manifold_edges:
                        parts.append(f"{non_manifold_edges} non-manifold edge(s)")
                    if boundary_edges:
                        parts.append(f"{boundary_edges} open boundary edge(s)")
                    if non_manifold_verts:
                        parts.append(f"{non_manifold_verts} non-manifold vert(s)")
                    issues.append(
                        f"non-manifold geometry on '{obj.name}': {', '.join(parts)}"
                    )
        finally:
            bm.free()

    for img in sorted(bpy.data.images, key=lambda im: im.name):
        if (
            getattr(img, "source", "") == "FILE"
            and getattr(img, "packed_file", None) is None
            and bool(getattr(img, "filepath", "").strip())
        ):
            issues.append(f"unpacked external image '{img.name}' ({img.filepath})")

    return issues


def _export_glb(resolved: Path, preset: str, bake_size: int = 0) -> tuple[dict[str, Any] | None, list[str]]:
    """Write the GLB. With bake_size, procedural materials become textures up to that size."""
    op = bpy.ops.export_scene.gltf
    kwargs: dict[str, Any] = {"filepath": str(resolved), "export_format": "GLB"}
    if preset in ("unity", "unreal", "godot"):
        kwargs.update({"export_yup": True, "export_apply": True})
    elif preset == "print_mm":
        kwargs.update({"export_apply": True})
    notes: list[str] = []
    if bake_size and preset in _GAME_PRESETS:
        from .. import bake

        names, shaders = bake.scene_needs_bake(bpy.context.scene)
        if names:
            try:
                info = bake.bake_export(resolved, _filter_op_kwargs(op, kwargs), bake_size)
            except (RuntimeError, OSError) as exc:
                notes.append(
                    f"materials NOT baked, {len(names)} procedural ones will look plain in the engine: {exc}"
                )
            else:
                if info["coarse"]:
                    notes.append("coarse textures, split these large surfaces or tile an image: "
                                 + ", ".join(info["coarse"][:6]))
                if shaders:
                    notes.append(_shader_note(shaders))
                keep = ("materials", "textures", "largest", "seconds")
                return {k: info[k] for k in keep}, notes
        if shaders:
            notes.append(_shader_note(shaders))
    _call_op(op, **kwargs)
    return None, notes


def _shader_note(names: list[str]) -> str:
    return ("not baked, only a single Principled BSDF can be: " + ", ".join(names[:6])
            + (f" and {len(names) - 6} more" if len(names) > 6 else ""))


def _export_fbx(resolved: Path, preset: str) -> None:
    op = bpy.ops.export_scene.fbx
    kwargs: dict[str, Any] = {"filepath": str(resolved)}
    if preset == "unity":
        kwargs.update(
            {
                "global_scale": 1.0,
                "apply_scale_options": "FBX_SCALE_ALL",
                "axis_forward": "-Z",
                "axis_up": "Y",
                "path_mode": "COPY",
                "embed_textures": True,
            }
        )
    elif preset == "unreal":
        kwargs.update(
            {
                "global_scale": 1.0,
                "axis_forward": "-Z",
                "axis_up": "Z",
                "mesh_smooth_type": "FACE",
            }
        )
    elif preset == "godot":
        kwargs.update(
            {
                "global_scale": 1.0,
                "apply_scale_options": "FBX_SCALE_ALL",
                "axis_forward": "-Z",
                "axis_up": "Y",
            }
        )
    elif preset == "print_mm":
        kwargs.update({"global_scale": 1000.0})
    _call_op(op, **kwargs)


def _export_obj(resolved: Path, preset: str) -> None:
    if hasattr(bpy.ops.wm, "obj_export"):
        op = bpy.ops.wm.obj_export
        kwargs: dict[str, Any] = {"filepath": str(resolved)}
        if preset in ("unity", "godot"):
            kwargs.update({"forward_axis": "NEGATIVE_Z", "up_axis": "Y"})
        elif preset == "unreal":
            kwargs.update({"forward_axis": "NEGATIVE_Z", "up_axis": "Z"})
        elif preset == "print_mm":
            kwargs.update({"global_scale": 1000.0})
    else:
        op = bpy.ops.export_scene.obj
        kwargs = {"filepath": str(resolved)}
        if preset in ("unity", "godot"):
            kwargs.update({"axis_forward": "-Z", "axis_up": "Y"})
        elif preset == "unreal":
            kwargs.update({"axis_forward": "-Z", "axis_up": "Z"})
        elif preset == "print_mm":
            kwargs.update({"global_scale": 1000.0})
    _call_op(op, **kwargs)


def _export_stl(resolved: Path, preset: str) -> None:
    if hasattr(bpy.ops.wm, "stl_export"):
        op = bpy.ops.wm.stl_export
    else:
        op = bpy.ops.export_mesh.stl

    kwargs: dict[str, Any] = {"filepath": str(resolved)}
    if preset == "print_mm":
        kwargs.update(
            {
                "global_scale": 1000.0,
                "ascii_format": False,
                "ascii": False,
                "use_scene_unit": False,
            }
        )
    _call_op(op, **kwargs)


def _export_3mf(resolved: Path, preset: str) -> None:
    op = getattr(bpy.ops.export_mesh, "threemf", None) or getattr(
        bpy.ops.wm, "threemf_export", None
    )
    if op is None:
        raise RuntimeError("3MF export requires a 3MF exporter add-on in Blender")
    kwargs: dict[str, Any] = {"filepath": str(resolved)}
    if preset == "print_mm":
        kwargs.update({"global_scale": 1000.0})
    _call_op(op, **kwargs)


def run_export(
    scene: bpy.types.Scene,
    path: str,
    fmt: str = "glb",
    preset: str = "raw",
    cfg: ChiselConfig | None = None,
    edits: Any = None,
) -> dict[str, Any]:
    """Validate format/preset, run preflight checks, and export scene without mutating state."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a nonempty string")
    if not isinstance(fmt, str):
        raise ValueError("fmt must be a string")
    if not isinstance(preset, str):
        raise ValueError("preset must be a string")

    fmt_lower = fmt.lower().strip()
    preset_lower = preset.lower().strip()
    if fmt_lower not in VALID_EXPORT_FMTS:
        raise ValueError(f"Unsupported export format '{fmt}'; use {VALID_EXPORT_FMTS}")
    if preset_lower not in VALID_EXPORT_PRESETS:
        raise ValueError(
            f"Unsupported export preset '{preset}'; use {VALID_EXPORT_PRESETS}"
        )

    effective_cfg = cfg if cfg is not None else ChiselConfig()
    warnings: list[str] = []
    if getattr(effective_cfg, "export_preflight_checks", True) and preset_lower != "raw":
        issues = preflight_scene(scene, preset_lower)
        if preset_lower == "print_mm":
            nm_errors = [msg for msg in issues if "non-manifold" in msg.lower()]
            if nm_errors:
                raise ValueError(
                    f"print_mm preflight failed: {'; '.join(nm_errors)}"
                )
        warnings = list(issues)

    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    merged = None
    if fmt_lower == "blend" and scene is not None:
        from ..edits import EditTracker
        from ..merge import merge_user_edits

        tracker = edits if edits is not None else EditTracker()
        # name what the user changed in the open scene before anything else moves
        tracker.begin(scene)
        merged = merge_user_edits(scene, resolved, tracker)
        tracker.store(scene)

    baked: dict[str, Any] | None = None

    def _dispatch() -> None:
        nonlocal baked
        if fmt_lower == "glb":
            size = effective_cfg.export_bake_size if effective_cfg.export_bake_materials else 0
            baked, notes = _export_glb(resolved, preset_lower, size)
            warnings.extend(notes)
        elif fmt_lower == "fbx":
            _export_fbx(resolved, preset_lower)
        elif fmt_lower == "obj":
            _export_obj(resolved, preset_lower)
        elif fmt_lower == "stl":
            _export_stl(resolved, preset_lower)
        elif fmt_lower == "blend":
            bpy.ops.wm.save_as_mainfile(filepath=str(resolved))
        elif fmt_lower == "3mf":
            _export_3mf(resolved, preset_lower)

    if scene is not None and scene != bpy.context.scene and hasattr(bpy.context, "temp_override"):
        with bpy.context.temp_override(scene=scene):
            _dispatch()
    else:
        _dispatch()

    if not resolved.is_file():
        raise RuntimeError(f"Export did not create file: {resolved}")

    if fmt_lower == "blend":
        from ..merge import note_saved

        note_saved(resolved)
    out = {
        "path": str(resolved),
        "format": fmt_lower,
        "preset": preset_lower,
        "bytes": resolved.stat().st_size,
        "warnings": [w for w in warnings if not (baked and w.startswith("missing UVs"))],
    }
    if baked:
        out["baked"] = baked
    if merged:
        out["warnings"] = warnings + merged.pop("warnings")
        out["user_edits"] = merged
    if scene is not None:
        from ..records import record_scene
        from .evidence import write_table

        table = write_table(scene, resolved, record_scene(scene))
        if table is not None:
            out["evidence"] = table
    return out
