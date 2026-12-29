"""Visual perception, multi-view contact sheets, ASCII projections, and RNA introspection."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

try:
    import numpy as np
except ImportError:  # pragma: no cover - Blender always ships numpy
    np = None


# ---------------------------------------------------------------------------
# Pure-Python / numpy PNG I/O (zero external dependencies)
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def write_rgba_png(path: Path, width: int, height: int, rgba: bytes) -> None:
    """Write an 8-bit RGBA PNG without PIL."""
    stride = width * 4
    raw = bytearray()
    for row in range(height):
        raw.append(0)
        start = row * stride
        raw.extend(rgba[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.write_bytes(data)


def load_image_fit(path: Path, size: int) -> tuple[int, int, bytes]:
    """Load an image scaled so its long side is `size`, as top-down 8-bit RGBA bytes."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if not w or not h:
            raise ValueError(f"cannot read image: {path}")
        scale = size / max(w, h)
        w, h = max(16, round(w * scale)), max(16, round(h * scale))
        img.scale(w, h)
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = (np.clip(buf, 0, 1) * 255 + 0.5).astype(np.uint8).reshape((h, w, 4))[::-1]
        return w, h, arr.tobytes()
    finally:
        bpy.data.images.remove(img)


def load_image_rgba_bytes(path: Path) -> tuple[int, int, bytes]:
    """Load an image file via Blender bpy.data.images into top-down 8-bit RGBA bytes."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if np is not None:
            buf = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            arr = np.clip(buf * 255.0 + 0.5, 0, 255).astype(np.uint8).reshape((h, w, 4))
            arr = arr[::-1, :, :]  # Blender pixels are bottom-up
            return w, h, arr.tobytes()
        pixels = list(img.pixels)
        out = bytearray(w * h * 4)
        for y in range(h):
            src_row = (h - 1 - y) * w * 4
            dst_row = y * w * 4
            for i in range(w * 4):
                out[dst_row + i] = max(0, min(255, int(pixels[src_row + i] * 255.0 + 0.5)))
        return w, h, bytes(out)
    finally:
        bpy.data.images.remove(img)


def stitch_contact_sheet(
    tiles: list[tuple[int, int, bytes]],
    cols: int,
    out_path: Path,
    border: int = 2,
) -> tuple[int, int]:
    """Tile equal-sized RGBA buffers into a single grid PNG."""
    if not tiles:
        raise ValueError("no tiles to stitch")
    tw, th, _ = tiles[0]
    rows = math.ceil(len(tiles) / cols)
    total_w = cols * tw + (cols - 1) * border
    total_h = rows * th + (rows - 1) * border

    if np is not None:
        canvas = np.full((total_h, total_w, 4), (24, 24, 28, 255), dtype=np.uint8)
        for idx, (w, h, raw) in enumerate(tiles):
            r = idx // cols
            c = idx % cols
            y0 = r * (th + border)
            x0 = c * (tw + border)
            tile_arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
            canvas[y0 : y0 + min(h, th), x0 : x0 + min(w, tw), :] = tile_arr[:th, :tw, :]
        write_rgba_png(out_path, total_w, total_h, canvas.tobytes())
        return total_w, total_h

    canvas_b = bytearray([24, 24, 28, 255] * (total_w * total_h))
    for idx, (w, h, raw) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        y0 = r * (th + border)
        x0 = c * (tw + border)
        copy_w = min(w, tw) * 4
        for py in range(min(h, th)):
            src_off = py * w * 4
            dst_off = ((y0 + py) * total_w + x0) * 4
            canvas_b[dst_off : dst_off + copy_w] = raw[src_off : src_off + copy_w]
    write_rgba_png(out_path, total_w, total_h, bytes(canvas_b))
    return total_w, total_h


# ---------------------------------------------------------------------------
# Zero-vision ASCII projections
# ---------------------------------------------------------------------------


def ascii_projection(
    scene: Any,
    plane: str = "top",
    width: int = 32,
    height: int = 16,
    names: set[str] | None = None,
) -> str:
    """Render a compact ASCII spatial map ('top'=XY, 'front'=XZ, 'right'=YZ) with legend."""
    w = max(12, min(120, int(width)))
    h = max(8, min(60, int(height)))
    objs = sorted(
        (
            o
            for o in scene.objects
            if o.type == "MESH"
            and o.visible_get()
            and (names is None or o.name in names)
        ),
        key=lambda o: o.name,
    )
    if not objs:
        return f"ascii({plane}): empty scene"

    axis_map = {"top": (0, 1), "front": (0, 2), "right": (1, 2)}
    ax_u, ax_v = axis_map.get(plane.lower(), (0, 1))

    boxes: list[tuple[str, str, float, float, float, float]] = []
    symbols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    u_min, v_min = math.inf, math.inf
    u_max, v_max = -math.inf, -math.inf

    for idx, obj in enumerate(objs):
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        if not corners:
            continue
        us = [c[ax_u] for c in corners]
        vs = [c[ax_v] for c in corners]
        lo_u, hi_u = min(us), max(us)
        lo_v, hi_v = min(vs), max(vs)
        u_min, u_max = min(u_min, lo_u), max(u_max, hi_u)
        v_min, v_max = min(v_min, lo_v), max(v_max, hi_v)
        boxes.append((symbols[idx % len(symbols)], obj.name, lo_u, hi_u, lo_v, hi_v))

    if not boxes:
        return f"ascii({plane}): no bounds"

    span_u = max(u_max - u_min, 1e-4)
    span_v = max(v_max - v_min, 1e-4)
    grid = [["." for _ in range(w)] for _ in range(h)]

    for sym, _name, lo_u, hi_u, lo_v, hi_v in boxes:
        c0 = max(0, min(w - 1, int(((lo_u - u_min) / span_u) * (w - 1))))
        c1 = max(0, min(w - 1, int(((hi_u - u_min) / span_u) * (w - 1))))
        r0 = max(0, min(h - 1, int(((lo_v - v_min) / span_v) * (h - 1))))
        r1 = max(0, min(h - 1, int(((hi_v - v_min) / span_v) * (h - 1))))
        for r in range(r0, r1 + 1):
            row_idx = (h - 1) - r
            for c in range(c0, c1 + 1):
                grid[row_idx][c] = sym if grid[row_idx][c] in (".", sym) else "#"

    axis_labels = {"top": "X/Y", "front": "X/Z", "right": "Y/Z"}.get(plane.lower(), "X/Y")
    header = (
        f"ascii {plane} ({axis_labels} [{u_min:.2f}..{u_max:.2f}] x [{v_min:.2f}..{v_max:.2f}]):"
    )
    legend = " ".join(f"{sym}={name}" for sym, name, *_ in boxes[:16])
    return "\n".join([header] + ["".join(row) for row in grid] + [f"legend: {legend}"])


# ---------------------------------------------------------------------------
# Live Blender RNA introspection
# ---------------------------------------------------------------------------


def rna_introspect(target: str, limit: int = 30) -> dict[str, Any]:
    """Inspect a bpy.types RNA struct or operator signature live inside Blender."""
    key = target.strip()
    if not key:
        raise ValueError("rna target must be a non-empty type or operator name")

    # Operator form: "mesh.bevel" or "bpy.ops.mesh.bevel"
    op_key = key[8:] if key.startswith("bpy.ops.") else key
    if "." in op_key and not hasattr(bpy.types, key):
        mod_name, op_name = op_key.split(".", 1)
        mod = getattr(bpy.ops, mod_name, None)
        op = getattr(mod, op_name, None) if mod is not None else None
        if op is not None and hasattr(op, "get_rna_type"):
            rna = op.get_rna_type()
            props = []
            for p in list(rna.properties)[:limit]:
                if p.identifier == "rna_type":
                    continue
                entry: dict[str, Any] = {"name": p.identifier, "type": p.type}
                if p.type == "ENUM":
                    entry["items"] = [it.identifier for it in p.enum_items][:12]
                props.append(entry)
            return {"kind": "operator", "id": op_key, "description": rna.description, "params": props}

    tp = getattr(bpy.types, key, None)
    if tp is not None and hasattr(tp, "bl_rna"):
        rna = tp.bl_rna
        props = []
        for p in list(rna.properties)[:limit]:
            if p.identifier == "rna_type":
                continue
            entry = {"name": p.identifier, "type": p.type, "readonly": bool(p.is_readonly)}
            if p.type == "ENUM":
                entry["items"] = [it.identifier for it in p.enum_items][:12]
            props.append(entry)
        return {"kind": "type", "id": key, "description": rna.description, "properties": props}

    raise ValueError(f"RNA type or operator '{key}' not found in Blender {bpy.app.version_string}")


# ---------------------------------------------------------------------------
# Diagnostic overlay helpers for capture()
# ---------------------------------------------------------------------------


def apply_diagnostic_overlay(
    scene: Any,
    overlay: str,
    isolate_names: set[str] | None = None,
) -> list[tuple[Any, Any]]:
    """Temporarily apply wireframe/xray/clip/labels/clay/silhouette overlays; return cleanups."""
    mode = overlay.lower().strip()
    if mode in ("", "none"):
        return []
    if mode == "sil":
        mode = "silhouette"

    cleanups: list[tuple[Any, Any]] = []
    mesh_objs = [o for o in scene.objects if o.type == "MESH" and o.visible_get()]

    if mode == "wireframe":
        for obj in mesh_objs:
            mod = obj.modifiers.new(name="_ChiselWireDiag", type="WIREFRAME")
            mod.thickness = 0.008
            mod.use_replace = False
            cleanups.append(("remove_mod", (obj, mod.name)))
    elif mode == "xray":
        mat = bpy.data.materials.new("_ChiselXRayDiag")
        mat.use_nodes = True
        nt = mat.node_tree
        if nt is not None:
            for node in nt.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    if "Alpha" in node.inputs:
                        node.inputs["Alpha"].default_value = 0.35
                    if "Base Color" in node.inputs:
                        node.inputs["Base Color"].default_value = (0.25, 0.7, 0.95, 1.0)
                    break
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass
        cleanups.append(("remove_mat", mat))
        for obj in mesh_objs:
            saved = list(obj.data.materials)
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            cleanups.append(("restore_mats", (obj, saved)))
    elif mode == "clip":
        # Add a Y-plane boolean half-section cutter so interior cavities are visible.
        import bmesh

        bm = bmesh.new()
        try:
            bmesh.ops.create_cube(bm, size=100.0)
            for v in bm.verts:
                v.co.y -= 50.0
            c_mesh = bpy.data.meshes.new("_ChiselClipMesh")
            bm.to_mesh(c_mesh)
        finally:
            bm.free()
        c_obj = bpy.data.objects.new("_ChiselClipObj", c_mesh)
        c_obj.hide_render = True
        c_obj.hide_viewport = True
        scene.collection.objects.link(c_obj)
        cleanups.append(("remove_obj_mesh", (c_obj, c_mesh)))
        for obj in mesh_objs:
            mod = obj.modifiers.new(name="_ChiselClipDiag", type="BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = c_obj
            cleanups.append(("remove_mod", (obj, mod.name)))
    elif mode == "labels":
        for obj in mesh_objs[:16]:
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            if not corners:
                continue
            cx = sum(c.x for c in corners) / len(corners)
            cy = sum(c.y for c in corners) / len(corners)
            zmax = max(c.z for c in corners)
            curve = bpy.data.curves.new(f"_ChiselLbl_{obj.name}", type="FONT")
            curve.body = obj.name[:16]
            curve.size = 0.12
            curve.align_x = "CENTER"
            txt_obj = bpy.data.objects.new(f"_ChiselLbl_{obj.name}", curve)
            txt_obj.location = (cx, cy, zmax + 0.08)
            txt_obj.rotation_euler = (math.radians(90), 0.0, 0.0)
            scene.collection.objects.link(txt_obj)
            cleanups.append(("remove_obj_curve", (txt_obj, curve)))
    elif mode in ("clay", "silhouette"):
        # Isolate target meshes when requested so background walls never block turnarounds.
        active_meshes = mesh_objs
        if isolate_names:
            matched = [o for o in mesh_objs if o.name in isolate_names]
            if matched:
                for obj in mesh_objs:
                    if obj.name not in isolate_names:
                        cleanups.append(("restore_hide", (obj, obj.hide_render, obj.hide_viewport)))
                        obj.hide_render = True
                        obj.hide_viewport = True
                active_meshes = matched

        # Hide scene lights and disable compositor glare/fog so geometry reads starkly.
        for obj in scene.objects:
            if obj.type == "LIGHT" and not (obj.hide_render and obj.hide_viewport):
                cleanups.append(("restore_hide", (obj, obj.hide_render, obj.hide_viewport)))
                obj.hide_render = True
                obj.hide_viewport = True

        if hasattr(scene, "use_nodes"):
            try:
                cleanups.append(("restore_use_nodes", (scene, bool(scene.use_nodes))))
                scene.use_nodes = False
            except Exception:
                pass

        saved_world = scene.world
        cleanups.append(("restore_world", (scene, saved_world)))

        if mode == "clay":
            mat = bpy.data.materials.new("_ChiselClayDiag")
            mat.use_nodes = True
            nt = mat.node_tree
            if nt is not None:
                for node in nt.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        if "Base Color" in node.inputs:
                            node.inputs["Base Color"].default_value = (0.52, 0.50, 0.48, 1.0)
                        if "Roughness" in node.inputs:
                            node.inputs["Roughness"].default_value = 0.65
                        if "Metallic" in node.inputs:
                            node.inputs["Metallic"].default_value = 0.0
                        if "Specular IOR Level" in node.inputs:
                            node.inputs["Specular IOR Level"].default_value = 0.25
                        break
            cleanups.append(("remove_mat", mat))
            for obj in active_meshes:
                saved = list(obj.data.materials)
                obj.data.materials.clear()
                obj.data.materials.append(mat)
                cleanups.append(("restore_mats", (obj, saved)))

            w = bpy.data.worlds.new("_ChiselClayWorld")
            w.use_nodes = True
            if w.node_tree is not None:
                for n in w.node_tree.nodes:
                    if n.type == "BACKGROUND":
                        n.inputs["Color"].default_value = (0.30, 0.32, 0.36, 1.0)
                        n.inputs["Strength"].default_value = 0.35
                        break
            scene.world = w
            cleanups.append(("remove_world", w))

            for lname, energy, col, rot_deg in (
                ("_ChiselClayKey", 2.6, (1.0, 0.98, 0.95), (52.0, 0.0, 38.0)),
                ("_ChiselClayRim", 0.75, (0.85, 0.92, 1.0), (65.0, 0.0, -140.0)),
            ):
                ldata = bpy.data.lights.new(lname, type="SUN")
                ldata.energy = energy
                ldata.color = col
                if hasattr(ldata, "angle"):
                    ldata.angle = math.radians(3.0)
                lobj = bpy.data.objects.new(lname, ldata)
                lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
                scene.collection.objects.link(lobj)
                cleanups.append(("remove_obj_light", (lobj, ldata)))
        else:
            # Pure solid black silhouette on bright white backdrop.
            mat = bpy.data.materials.new("_ChiselSilDiag")
            mat.use_nodes = True
            nt = mat.node_tree
            if nt is not None:
                nt.nodes.clear()
                out = nt.nodes.new("ShaderNodeOutputMaterial")
                em = nt.nodes.new("ShaderNodeEmission")
                em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                em.inputs["Strength"].default_value = 0.0
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            cleanups.append(("remove_mat", mat))
            for obj in active_meshes:
                saved = list(obj.data.materials)
                obj.data.materials.clear()
                obj.data.materials.append(mat)
                cleanups.append(("restore_mats", (obj, saved)))

            w = bpy.data.worlds.new("_ChiselSilWorld")
            w.use_nodes = True
            if w.node_tree is not None:
                for n in w.node_tree.nodes:
                    if n.type == "BACKGROUND":
                        n.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                        n.inputs["Strength"].default_value = 2.5
                        break
            scene.world = w
            cleanups.append(("remove_world", w))

            vs = getattr(scene, "view_settings", None)
            if vs is not None and hasattr(vs, "view_transform"):
                try:
                    cleanups.append(("restore_view_transform", (vs, vs.view_transform)))
                    vs.view_transform = "Standard"
                except Exception:
                    pass
    else:
        raise ValueError(
            f"unsupported overlay '{overlay}'; use none, wireframe, xray, clip, labels, clay, or silhouette"
        )

    return cleanups


def revert_diagnostic_overlay(cleanups: list[tuple[Any, Any]]) -> None:
    for kind, payload in reversed(cleanups):
        try:
            if kind == "remove_mod":
                obj, mod_name = payload
                if obj.name in bpy.data.objects and mod_name in obj.modifiers:
                    obj.modifiers.remove(obj.modifiers[mod_name])
            elif kind == "restore_mats":
                obj, saved = payload
                if obj.name in bpy.data.objects and obj.data is not None:
                    obj.data.materials.clear()
                    for m in saved:
                        obj.data.materials.append(m)
            elif kind == "remove_mat":
                if payload.name in bpy.data.materials:
                    bpy.data.materials.remove(payload)
            elif kind == "remove_obj_mesh":
                obj, mesh = payload
                if obj.name in bpy.data.objects:
                    bpy.data.objects.remove(obj, do_unlink=True)
                if mesh.name in bpy.data.meshes:
                    bpy.data.meshes.remove(mesh)
            elif kind == "remove_obj_curve":
                obj, curve = payload
                if obj.name in bpy.data.objects:
                    bpy.data.objects.remove(obj, do_unlink=True)
                if curve.name in bpy.data.curves:
                    bpy.data.curves.remove(curve)
            elif kind == "remove_obj_light":
                obj, ldata = payload
                if obj.name in bpy.data.objects:
                    bpy.data.objects.remove(obj, do_unlink=True)
                if ldata.name in bpy.data.lights:
                    bpy.data.lights.remove(ldata)
            elif kind == "restore_hide":
                obj, hr, hv = payload
                if obj.name in bpy.data.objects:
                    obj.hide_render = hr
                    obj.hide_viewport = hv
            elif kind == "restore_world":
                scene, saved_world = payload
                scene.world = saved_world
            elif kind == "remove_world":
                if payload.name in bpy.data.worlds:
                    bpy.data.worlds.remove(payload)
            elif kind == "restore_use_nodes":
                scene, flag = payload
                scene.use_nodes = flag
            elif kind == "restore_view_transform":
                vs, vt = payload
                vs.view_transform = vt
        except Exception:
            pass
