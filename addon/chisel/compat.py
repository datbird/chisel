"""Blender 4.2 / 5.x compatibility shims, context preservation, and operator overrides."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
from urllib.parse import urlsplit

import bpy


def blender_version() -> tuple[int, int, int]:
    v = bpy.app.version
    return (int(v[0]), int(v[1]), int(v[2]))


def eevee_engine_id(available: set[str]) -> str:
    """Return the EEVEE render engine identifier for the active Blender version."""
    if "BLENDER_EEVEE_NEXT" in available:
        return "BLENDER_EEVEE_NEXT"
    return "BLENDER_EEVEE"


def bsdf_socket(bsdf: Any, *candidates: str) -> Any:
    """Resolve a Principled BSDF socket across Blender 4.x and 5.x naming changes."""
    inputs = getattr(bsdf, "inputs", None)
    if inputs is None:
        return None
    for name in candidates:
        if name in inputs:
            return inputs[name]
    return None


def set_bsdf_input(bsdf: Any, names: tuple[str, ...], value: Any) -> bool:
    sock = bsdf_socket(bsdf, *names)
    if sock is None:
        return False
    sock.default_value = value
    return True


def set_image_colorspace(image: Any, colorspace: str) -> None:
    """Set image colorspace safely (handles sRGB / Non-Color variants across OCIO configs)."""
    cs = getattr(image, "colorspace_settings", None)
    if cs is None:
        return
    try:
        cs.name = colorspace
    except TypeError:
        if colorspace.lower().startswith("non"):
            for alt in ("Non-Color", "Raw", "Linear"):
                try:
                    cs.name = alt
                    return
                except TypeError:
                    continue


def get_compositor_tree(scene: Any, *, create: bool = False) -> Any:
    """Return scene compositor node tree across Blender 4.x and 5.x APIs."""
    if hasattr(scene, "compositing_node_group"):
        tree = scene.compositing_node_group
        if tree is None and create:
            tree = bpy.data.node_groups.new("ChiselCompositor", "CompositorNodeTree")
            scene.compositing_node_group = tree
        return tree
    if create:
        scene.use_nodes = True
    return scene.node_tree if getattr(scene, "use_nodes", False) else None


def find_view3d_override() -> dict[str, Any]:
    """Build a safe temp_override dict targeting a VIEW_3D window/area/region if open."""
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return {}
    for window in wm.windows:
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                out: dict[str, Any] = {"window": window, "screen": screen, "area": area}
                if region is not None:
                    out["region"] = region
                return out
    return {}


@contextmanager
def view3d_override(**extra: Any) -> Iterator[None]:
    """Execute operators inside bpy.context.temp_override when available."""
    ov = find_view3d_override()
    ov.update({k: v for k, v in extra.items() if v is not None})
    if ov and hasattr(bpy.context, "temp_override"):
        with bpy.context.temp_override(**ov):
            yield
    else:
        yield


@dataclass
class UserStateGuard:
    """Captures and restores active object, selection, mode, and viewport shading."""

    active_obj: Any = None
    active_mode: str = "OBJECT"
    selected_objs: list[Any] | None = None
    shading_states: list[tuple[Any, str, bool]] | None = None

    @classmethod
    def capture(cls) -> "UserStateGuard":
        vl = getattr(bpy.context, "view_layer", None)
        active = vl.objects.active if vl is not None else None
        mode = getattr(active, "mode", "OBJECT") if active is not None else "OBJECT"
        selected = [o for o in getattr(bpy.context, "selected_objects", [])]
        shading: list[tuple[Any, str, bool]] = []
        wm = getattr(bpy.context, "window_manager", None)
        if wm is not None:
            for win in wm.windows:
                scr = getattr(win, "screen", None)
                if scr is None:
                    continue
                for area in scr.areas:
                    if area.type == "VIEW_3D":
                        for space in area.spaces:
                            if space.type == "VIEW_3D":
                                sh = space.shading
                                shading.append((sh, str(sh.type), bool(getattr(sh, "show_xray", False))))
        return cls(
            active_obj=active,
            active_mode=mode,
            selected_objs=selected,
            shading_states=shading,
        )

    def ensure_object_mode(self) -> None:
        if self.active_obj is not None and self.active_mode != "OBJECT":
            try:
                if self.active_obj.name in bpy.data.objects:
                    with view3d_override(active_object=self.active_obj):
                        bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass

    def restore(self) -> None:
        vl = getattr(bpy.context, "view_layer", None)
        if vl is not None:
            try:
                for obj in list(bpy.context.scene.objects):
                    obj.select_set(False)
            except Exception:
                pass
            if self.selected_objs:
                for obj in self.selected_objs:
                    try:
                        if obj is not None and obj.name in bpy.data.objects:
                            obj.select_set(True)
                    except (ReferenceError, RuntimeError):
                        pass
            if self.active_obj is not None:
                try:
                    if self.active_obj.name in bpy.data.objects:
                        vl.objects.active = self.active_obj
                        if self.active_mode != "OBJECT":
                            with view3d_override(active_object=self.active_obj):
                                bpy.ops.object.mode_set(mode=self.active_mode)
                except (ReferenceError, RuntimeError):
                    pass
        if self.shading_states:
            for sh, stype, xray in self.shading_states:
                try:
                    sh.type = stype
                    if hasattr(sh, "show_xray"):
                        sh.show_xray = xray
                except Exception:
                    pass


@contextmanager
def preserve_user_state(*, force_object_mode: bool = False) -> Iterator[UserStateGuard]:
    guard = UserStateGuard.capture()
    if force_object_mode:
        guard.ensure_object_mode()
    try:
        yield guard
    finally:
        guard.restore()


def require_online(url: str) -> None:
    """Respect Blender's "Allow Online Access" preference. A worker on this computer is not the internet."""
    host = (urlsplit(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1") or bpy.app.online_access:
        return
    raise PermissionError(
        f"online access is off in Blender, so '{host}' was not contacted; the user can turn on "
        "Preferences > System > Allow Online Access"
    )


def set_materials(mesh: Any, mats: list[Any]) -> None:
    """Replace a mesh's materials. clear() also forgets which face uses which slot, so put that back."""
    index = [0] * len(mesh.polygons)
    mesh.polygons.foreach_get("material_index", index)
    mesh.materials.clear()
    for mat in mats:
        mesh.materials.append(mat)
    if any(index):
        mesh.polygons.foreach_set("material_index", index)
        mesh.update()
