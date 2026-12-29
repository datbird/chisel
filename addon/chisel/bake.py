"""Bake procedural materials to textures while exporting a GLB.

glTF files carry image textures, not shader nodes, so a noise or brick material reaches a
game engine as one flat color. The export here runs in a second, hidden Blender on a copy of
the file. The open scene is never touched.

This file is also the script that hidden Blender runs, so it imports nothing from Chisel.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np

DENSITY = 512  # texture pixels per meter
MIN_SIZE = 128
CHUNK = 16 * 1024 * 1024  # texture pixels per bake call, to limit memory
UV_NAME = "ChiselBake"
UV_OLD = "ChiselOld"
ATTRS = {"Object": "chisel_object", "Generated": "chisel_generated", "Position": "chisel_position"}

# Nodes the glTF exporter can write as they are. Anything else needs a bake.
_PLAIN_NODES = {
    "OUTPUT_MATERIAL", "BSDF_PRINCIPLED", "EMISSION", "BACKGROUND", "TEX_IMAGE", "UVMAP",
    "MAPPING", "NORMAL_MAP", "SEPARATE_COLOR", "SEPRGB", "RGB", "VALUE", "REROUTE", "FRAME",
    "VERTEX_COLOR",
}


# ---------------------------------------------------------------- which materials need it

def _output(mat: Any) -> Any:
    tree = getattr(mat, "node_tree", None)
    if tree is None or not getattr(mat, "use_nodes", True):
        return None
    return tree.get_output_node("ALL") or tree.get_output_node("CYCLES") or tree.get_output_node("EEVEE")


def _source(sock: Any) -> Any:
    """The socket that feeds `sock`, seen through reroutes, or None."""
    while sock is not None and sock.is_linked:
        out = sock.links[0].from_socket
        if out.node.type != "REROUTE":
            return out
        sock = out.node.inputs[0]
    return None


def _upstream(sock: Any, seen: set[str]) -> None:
    src = _source(sock)
    if src is None or src.node.name in seen:
        return
    seen.add(src.node.name)
    for inp in src.node.inputs:
        _upstream(inp, seen)


def _is_plain(sock: Any) -> bool:
    names: set[str] = set()
    _upstream(sock, names)
    nodes = sock.id_data.nodes
    for name in names:
        node = nodes[name]
        if node.type == "TEX_COORD":
            if any(o.is_linked and o.name != "UV" for o in node.outputs):
                return False
        elif node.type not in _PLAIN_NODES or node.mute:
            return False
    return True


def _socket(node: Any, *names: str) -> Any:
    for name in names:
        if name in node.inputs:
            return node.inputs[name]
    return None


def _channels(bsdf: Any) -> dict[str, Any]:
    return {
        "color": _socket(bsdf, "Base Color"),
        "alpha": _socket(bsdf, "Alpha"),
        "rough": _socket(bsdf, "Roughness"),
        "metal": _socket(bsdf, "Metallic"),
        "normal": _socket(bsdf, "Normal"),
        "emit": _socket(bsdf, "Emission Color", "Emission"),
        "emit_strength": _socket(bsdf, "Emission Strength"),
    }


def classify(mat: Any) -> str:
    """'plain' exports as it is, 'bake' needs textures, 'shader' is one we cannot bake."""
    out = _output(mat)
    if out is None:
        return "plain"
    src = _source(out.inputs["Surface"])
    if src is None:
        return "plain"
    if src.node.type != "BSDF_PRINCIPLED":
        return "plain" if src.node.type == "EMISSION" and _is_plain(out.inputs["Surface"]) else "shader"
    socks = [s for s in _channels(src.node).values() if s is not None]
    if all(_is_plain(s) for s in socks) and not out.inputs["Displacement"].is_linked:
        return "plain"
    return "bake"


def scene_needs_bake(scene: Any) -> tuple[list[str], list[str]]:
    """Names of materials used in the scene that need a bake, and those we cannot bake."""
    mats = {s.material for o in scene.objects for s in o.material_slots if s.material}
    kinds = {m.name: classify(m) for m in mats}
    return (sorted(n for n, k in kinds.items() if k == "bake"),
            sorted(n for n, k in kinds.items() if k == "shader"))


# ---------------------------------------------------------------- called from the open Blender

def bake_export(target: Path, export_kwargs: dict[str, Any], max_size: int = 2048,
                timeout: float = 840.0) -> dict[str, Any]:
    """Write `target` with baked materials. Raises RuntimeError with the reason if it cannot."""
    with tempfile.TemporaryDirectory(prefix="chisel_bake_") as d:
        tmp = Path(d)
        blend, job, report = tmp / "scene.blend", tmp / "job.json", tmp / "report.json"
        out = tmp / "out.glb"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True, check_existing=False)
        job.write_text(json.dumps({
            "scene": bpy.context.scene.name, "out": str(out), "report": str(report),
            "tex": str(tmp), "max_size": int(max_size), "export": export_kwargs,
        }), encoding="utf-8")
        cmd = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec",
               str(blend), "--python-exit-code", "3", "--python", str(Path(__file__).resolve()),
               "--", str(job)]
        try:
            run = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                                 stdin=subprocess.DEVNULL, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"it took more than {timeout / 60:.0f} minutes") from None
        if run.returncode or not out.is_file() or not report.is_file():
            lines = [ln for ln in (run.stdout + run.stderr).splitlines() if ln.strip()]
            why = next((ln for ln in reversed(lines) if "Error" in ln), lines[-1] if lines else "no output")
            raise RuntimeError(why.strip()[:300])
        result = json.loads(report.read_text(encoding="utf-8"))
        target.write_bytes(out.read_bytes())
        return result


# ---------------------------------------------------------------- inside the hidden Blender

def _select(objs: list[Any]) -> None:
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def _needs(obj: Any, names: set[str]) -> bool:
    return any(s.material and s.material.name in names for s in obj.material_slots)


def _prepare_objects(scene: Any, names: set[str], apply_mods: bool) -> list[Any]:
    """Plain meshes, with modifiers applied where the export would apply them anyway."""
    layer = bpy.context.view_layer
    objs = [o for o in layer.objects if _needs(o, names)]
    text = [o for o in objs if o.type in {"CURVE", "FONT", "SURFACE", "META"}]
    if text:
        for o in text:
            if o.data.users > 1:
                o.data = o.data.copy()
        _select(text)
        bpy.ops.object.convert(target="MESH")
    objs = [o for o in layer.objects if o.type == "MESH" and _needs(o, names)]

    graph = bpy.context.evaluated_depsgraph_get()
    flat = []
    for o in objs:
        rigged = o.data.shape_keys or any(m.type == "ARMATURE" for m in o.modifiers)
        if apply_mods and o.modifiers and not rigged:
            flat.append((o, bpy.data.meshes.new_from_object(
                o.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph)))
    for o, mesh in flat:
        mesh.name = o.data.name
        o.modifiers.clear()
        o.data = mesh
    for o in objs:
        if o.data.users > 1 and any(s.link == "OBJECT" for s in o.material_slots):
            o.data = o.data.copy()
    return [o for o in objs if len(o.data.polygons)]


def _alone(mat: Any) -> bool:
    """True when the shader reads something about its object that a joined mesh loses."""
    for n in mat.node_tree.nodes:
        if n.type in {"OBJECT_INFO", "GROUP"} or (n.type == "UVMAP" and n.uv_map):
            return True
        if n.type == "TEX_COORD" and (n.object or n.from_instancer):
            return True
    return False


def _uses_position(mat: Any) -> bool:
    return any(n.type == "NEW_GEOMETRY" and n.outputs["Position"].is_linked for n in mat.node_tree.nodes)


def _store_coords(objs: list[Any]) -> None:
    """Keep each object's own texture coordinates on its points, so objects can be joined."""
    for o in objs:
        mesh = o.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        size = np.maximum(np.array(mesh.texspace_size, dtype=np.float32), 1e-6)
        m = np.array(o.matrix_world, dtype=np.float32)
        values = {
            "Object": co,
            "Generated": (co - np.array(mesh.texspace_location, dtype=np.float32)) / (2 * size) + 0.5,
            "Position": co @ m[:3, :3].T + m[:3, 3],
        }
        for key, val in values.items():
            attr = mesh.attributes.new(ATTRS[key], "FLOAT_VECTOR", "POINT")
            attr.data.foreach_set("vector", val.astype(np.float32).ravel())


def _read_coords(mat: Any) -> None:
    """Point the shader at the stored coordinates."""
    nt = mat.node_tree
    made: dict[str, Any] = {}

    def attr(key: str) -> Any:
        if key not in made:
            node = nt.nodes.new("ShaderNodeAttribute")
            node.attribute_name = ATTRS[key]
            made[key] = node.outputs["Vector"]
        return made[key]

    for n in list(nt.nodes):
        if n.type in {"TEX_COORD", "NEW_GEOMETRY"}:
            for out in n.outputs:
                if out.name in ATTRS and (n.type == "NEW_GEOMETRY") == (out.name == "Position"):
                    for link in list(out.links):
                        nt.links.new(attr(out.name), link.to_socket)
        elif n.type.startswith("TEX_") and n.type not in {"TEX_IMAGE", "TEX_WHITE_NOISE"}:
            vec = n.inputs.get("Vector")
            if vec is not None and vec.enabled and not vec.is_linked:
                nt.links.new(attr("Generated"), vec)  # what an empty socket means


def _join(objs: list[Any], scene: Any) -> Any:
    """One mesh with a copy of every object side by side. Baking it once is far faster than
    baking the objects one by one."""
    copies, x = [], 0.0
    for o in objs:
        mesh = o.data.copy()
        old = next((u.name for u in mesh.uv_layers if u.active_render and u.name != UV_NAME), None)
        for n in [u.name for u in mesh.uv_layers if u.name not in (UV_NAME, old)]:
            mesh.uv_layers.remove(mesh.uv_layers[n])
        if old:
            mesh.uv_layers[old].name = UV_OLD
        if mesh.shape_keys:
            holder = bpy.data.objects.new("ChiselKeys", mesh)
            holder.shape_key_clear()
            bpy.data.objects.remove(holder)
        c = bpy.data.objects.new("ChiselJoin", mesh)
        scene.collection.objects.link(c)
        for i, slot in enumerate(o.material_slots):
            c.material_slots[i].link = slot.link
            c.material_slots[i].material = slot.material
        lo = min(v[0] for v in o.bound_box)
        hi = max(v[0] for v in o.bound_box)
        c.location.x = x - lo
        x += hi - lo + 0.1
        copies.append(c)
    bpy.context.view_layer.update()
    _select(copies)
    if len(copies) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    if UV_OLD in joined.data.uv_layers:
        joined.data.uv_layers[UV_OLD].active_render = True
    return joined


def _bake_uvs(objs: list[Any], mats: list[Any], sizes: dict[str, int]) -> None:
    """One new UV layer. Each material's faces, over all objects, fill their own 0..1 square."""
    baked = {m.name for m in mats}
    for o in objs:
        mesh = o.data
        old = next((u for u in mesh.uv_layers if u.active_render), None)
        if len(mesh.uv_layers) >= 8:
            for u in [u for u in mesh.uv_layers if u != old]:
                mesh.uv_layers.remove(u)
        new = mesh.uv_layers.new(name=UV_NAME, do_init=True)
        if new is None:
            raise RuntimeError(f"could not add a UV layer to '{o.name}'")
        mesh.uv_layers.active = mesh.uv_layers[UV_NAME]
    for mat in mats:
        users = []
        for o in objs:
            slots = {i for i, s in enumerate(o.material_slots) if s.material == mat}
            idx = np.empty(len(o.data.polygons), dtype=np.int32)
            o.data.polygons.foreach_get("material_index", idx)
            idx = np.minimum(idx, len(o.material_slots) - 1)
            pick = np.isin(idx, list(slots))
            if pick.any():
                users.append(o)
            # one face mask per mesh: select it on faces, edges and vertices alike
            o.data.polygons.foreach_set("select", pick)
            loops = np.repeat(pick, _loop_totals(o.data))
            for coll, attr in ((o.data.vertices, "vertex_index"), (o.data.edges, "edge_index")):
                ids = np.empty(len(o.data.loops), dtype=np.int32)
                o.data.loops.foreach_get(attr, ids)
                sel = np.zeros(len(coll), dtype=bool)
                sel[ids[loops]] = True
                coll.foreach_set("select", sel)
        if not users:
            continue
        _select(users)
        bpy.context.scene.tool_settings.mesh_select_mode = (False, False, True)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0,
                                     area_weight=0.0, correct_aspect=False, scale_to_bounds=False)
            bpy.ops.uv.select_all(action="SELECT")
            bpy.ops.uv.average_islands_scale()
            bpy.ops.uv.pack_islands(margin_method="FRACTION", margin=4.0 / sizes[mat.name],
                                    rotate=False, shape_method="AABB")
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")


def _loop_totals(mesh: Any) -> Any:
    n = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", n)
    return n


def _areas(objs: list[Any]) -> dict[str, float]:
    """World area per material name."""
    out: dict[str, float] = {}
    for o in objs:
        s = o.matrix_world.to_scale()
        k = abs(s.x * s.y * s.z) ** (2 / 3)
        area = np.empty(len(o.data.polygons), dtype=np.float32)
        idx = np.empty(len(o.data.polygons), dtype=np.int32)
        o.data.polygons.foreach_get("area", area)
        o.data.polygons.foreach_get("material_index", idx)
        idx = np.minimum(idx, len(o.material_slots) - 1)
        for i, slot in enumerate(o.material_slots):
            if slot.material:
                out[slot.material.name] = out.get(slot.material.name, 0.0) + float(area[idx == i].sum()) * k
    return out


def _size_for(area: float, cap: int) -> int:
    want = math.sqrt(max(area, 1e-9) / 0.6) * DENSITY
    size = MIN_SIZE
    while size < want * 0.75 and size < cap:
        size *= 2
    return min(size, cap)


def _bake_pass(objs: list[Any], images: dict[str, Any], mats: dict[str, Any], kind: str) -> None:
    """Bake every object into the image of each of its materials."""
    nodes = []
    for name, img in images.items():
        nt = mats[name].node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        for n in nt.nodes:
            n.select = False
        node.select = True
        nt.nodes.active = node
        nodes.append((nt, node))
    try:
        for o in objs:
            o.hide_render = False
            _select([o])
            bpy.ops.object.bake(type=kind, target="IMAGE_TEXTURES", use_clear=False,
                                margin=2, margin_type="EXTEND", uv_layer=UV_NAME)
            o.hide_render = True
    finally:
        for nt, node in nodes:
            nt.nodes.remove(node)


def _new_image(name: str, size: int, base: tuple[float, ...], is_float: bool = True) -> Any:
    img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=is_float, is_data=True)
    img.generated_color = base
    return img


def _pixels(img: Any) -> Any:
    buf = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(-1, 4)


def _to_srgb(x: Any) -> Any:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _save(name: str, px: Any, size: int, folder: Path, srgb: bool, alpha: bool = False) -> Any:
    """Write pixels to disk and return them as a file image: the exporter copies the file as it is."""
    img = bpy.data.images.new(name, size, size, alpha=alpha)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    px = px.copy()
    px[:, :3] = _to_srgb(px[:, :3]) if srgb else np.clip(px[:, :3], 0, 1)
    px[:, 3] = np.clip(px[:, 3], 0, 1) if alpha else 1.0
    img.pixels.foreach_set(px.ravel().astype(np.float32))
    img.update()
    path = folder / f"{len(list(folder.glob('t_*')))}"
    path = folder / f"t_{path.name}.{'png' if alpha else 'jpg'}"
    img.filepath_raw, img.file_format = str(path), "PNG" if alpha else "JPEG"
    img.save(quality=90)
    bpy.data.images.remove(img)
    out = bpy.data.images.load(str(path))
    out.name = name
    out.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    return out


class _Material:
    """A material during the bake: shows one channel as emission, then takes the textures."""

    def __init__(self, mat: Any):
        self.mat, self.nt = mat, mat.node_tree
        self.out = _output(mat)
        self.surface = _source(self.out.inputs["Surface"])
        self.bsdf = self.surface.node
        self.socks = _channels(self.bsdf)
        self.temp: list[Any] = []
        disp = self.out.inputs["Displacement"].is_linked
        need = {k: s is not None and not _is_plain(s) for k, s in self.socks.items()}
        self.color = need["color"] or need["alpha"]
        self.alpha = need["alpha"] or (self.color and _source(self.socks["alpha"]) is not None)
        self.orm = need["rough"] or need["metal"]
        self.normal = need["normal"] or disp
        self.emit = need["emit"] or need["emit_strength"]

    def _feed(self, dst: Any, sock: Any) -> None:
        src = _source(sock)
        if src is not None:
            self.nt.links.new(src, dst)
        elif sock.type == "RGBA" and dst.type in {"RGBA", "VECTOR"}:
            v = sock.default_value
            dst.default_value = v if dst.type == "RGBA" else v[:3]
        else:
            dst.default_value = sock.default_value

    def show(self, what: str) -> None:
        em = self.nt.nodes.new("ShaderNodeEmission")
        self.temp.append(em)
        if what == "orm":
            comb = self.nt.nodes.new("ShaderNodeCombineColor")
            self.temp.append(comb)
            comb.inputs[0].default_value = 1.0
            self._feed(comb.inputs[1], self.socks["rough"])
            self._feed(comb.inputs[2], self.socks["metal"])
            self.nt.links.new(comb.outputs[0], em.inputs["Color"])
        elif what == "emit":
            self._feed(em.inputs["Color"], self.socks["emit"])
            self._feed(em.inputs["Strength"], self.socks["emit_strength"])
        elif what == "alpha":
            self._feed(em.inputs["Strength"], self.socks["alpha"])
            em.inputs["Color"].default_value = (1, 1, 1, 1)
        else:
            self._feed(em.inputs["Color"], self.socks[what])
        self.nt.links.new(em.outputs[0], self.out.inputs["Surface"])

    def restore(self) -> None:
        for n in self.temp:
            self.nt.nodes.remove(n)
        self.temp.clear()
        self.nt.links.new(self.surface, self.out.inputs["Surface"])

    def _clear(self, sock: Any) -> None:
        for link in list(sock.links):
            self.nt.links.remove(link)

    def _tex(self, img: Any) -> Any:
        node = self.nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        return node

    def finish(self, images: dict[str, Any], strength: float) -> None:
        nt = self.nt
        if "color" in images:
            tex = self._tex(images["color"])
            nt.links.new(tex.outputs["Color"], self.socks["color"])
            self._clear(self.socks["alpha"])
            if self.alpha:
                nt.links.new(tex.outputs["Alpha"], self.socks["alpha"])
        if "orm" in images:
            tex = self._tex(images["orm"])
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(tex.outputs["Color"], sep.inputs[0])
            nt.links.new(sep.outputs[1], self.socks["rough"])
            nt.links.new(sep.outputs[2], self.socks["metal"])
        if "normal" in images:
            tex = self._tex(images["normal"])
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], self.socks["normal"])
        if "emit" in images:
            tex = self._tex(images["emit"])
            nt.links.new(tex.outputs["Color"], self.socks["emit"])
            self._clear(self.socks["emit_strength"])
            self.socks["emit_strength"].default_value = strength
        self._clear(self.out.inputs["Displacement"])


def bake_scene(scene: Any, folder: Path, max_size: int, apply_mods: bool) -> dict[str, Any]:
    names, shaders = scene_needs_bake(scene)
    layer = bpy.context.view_layer
    hidden = {o.name: (o.hide_viewport, o.hide_get(), o.hide_render, o.hide_select) for o in layer.objects}
    for o in layer.objects:
        o.hide_viewport = o.hide_select = False
        o.hide_set(False)
    visible = {}
    for coll in scene.collection.children_recursive:
        visible[coll.name] = (coll.hide_viewport, coll.hide_render, coll.hide_select)
        coll.hide_viewport = coll.hide_render = coll.hide_select = False
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    scene.frame_set(scene.frame_current)

    # A material that depends on the object it is on cannot be shared by copies of one mesh.
    for name in names:
        if _alone(bpy.data.materials[name]) or _uses_position(bpy.data.materials[name]):
            for o in layer.objects:
                if o.type == "MESH" and o.data.users > 1 and _needs(o, {name}):
                    o.data = o.data.copy()

    objs = _prepare_objects(scene, set(names), apply_mods)
    unique = list({o.data.name: o for o in objs}.values())
    mats = [bpy.data.materials[n] for n in names if any(_needs(o, {n}) for o in unique)]
    areas = _areas(unique)
    sizes = {m.name: _size_for(areas.get(m.name, 0.0), max_size) for m in mats}
    if mats:
        _bake_uvs(unique, mats, sizes)
        _store_coords(unique)
        for m in mats:
            if not _alone(m):
                _read_coords(m)
        alone = {m.name for m in mats if _alone(m)}
        apart = [o for o in unique if _needs(o, alone)]
        together = [o for o in unique if not _needs(o, alone)]
        meshes = apart + ([_join(together, scene)] if together else [])

        scene.render.engine = "CYCLES"
        cy = scene.cycles
        cy.device, cy.samples = "CPU", 1  # nothing here is noisy
        cy.use_adaptive_sampling = cy.use_denoising = False
        scene.render.use_compositing = scene.render.use_sequencer = False
        scene.render.bake.use_selected_to_active = False
        scene.render.bake.normal_space = "TANGENT"
        for o in layer.objects:
            o.hide_render = True

        # An object can also carry a material that this pass does not bake. Cycles wants an
        # image on every slot, so those get a tiny one to throw away.
        waste = _new_image("ChiselWaste", 4, (0, 0, 0, 1))
        others = {s.material.name: s.material for o in unique for s in o.material_slots if s.material}
        work = {m.name: _Material(m) for m in mats}
        done: dict[str, dict[str, Any]] = {m.name: {} for m in mats}
        strengths = {m.name: 1.0 for m in mats}
        raw: dict[tuple[str, str], Any] = {}
        for what in ("color", "alpha", "orm", "emit", "normal"):
            for active in _chunks([w for w in work.values() if getattr(w, what)], sizes):
                base = (0.5, 0.5, 1.0, 1.0) if what == "normal" else (0.0, 0.0, 0.0, 1.0)
                images = {w.mat.name: _new_image(f"{w.mat.name}_{what}", sizes[w.mat.name], base)
                          for w in active}
                touched = [o for o in meshes if _needs(o, set(images))]
                if what != "normal":
                    for w in active:
                        w.show(what)
                try:
                    _bake_pass(touched, {**{n: waste for n in others}, **images}, others,
                               "NORMAL" if what == "normal" else "EMIT")
                finally:
                    if what != "normal":
                        for w in active:
                            w.restore()
                for name, img in images.items():
                    raw[name, what] = _pixels(img)
                    bpy.data.images.remove(img)
        for name, w in work.items():
            for what in ("color", "orm", "emit", "normal"):
                px = raw.get((name, what))
                if px is None:
                    continue
                if what == "color" and w.alpha:
                    px[:, 3] = raw[name, "alpha"][:, 0]
                if what == "emit":
                    strengths[name] = max(1.0, float(px[:, :3].max()))
                    px[:, :3] /= strengths[name]
                done[name][what] = _save(f"{name}_{what}", px, sizes[name], folder,
                                         srgb=what in ("color", "emit"), alpha=what == "color" and w.alpha)
        for name, w in work.items():
            w.finish(done[name], strengths[name])
        if together:
            bpy.data.objects.remove(meshes[-1])
        _one_uv_layer(unique, {m.name for m in mats})

    for coll in scene.collection.children_recursive:
        coll.hide_viewport, coll.hide_render, coll.hide_select = visible[coll.name]
    for o in layer.objects:
        view, hid, render, sel = hidden.get(o.name, (False, False, False, False))
        o.hide_viewport, o.hide_render, o.hide_select = view, render, sel
        o.hide_set(hid)
    coarse = [f"{n} ({sizes[n] / math.sqrt(areas[n] / 0.6):.0f} px/m)" for n in sizes
              if areas[n] > 0 and sizes[n] / math.sqrt(areas[n] / 0.6) < DENSITY / 8]
    return {"materials": len(mats), "textures": sum(len(d) for d in done.values()) if mats else 0,
            "largest": max(sizes.values(), default=0), "coarse": coarse, "not_baked": shaders}


def _chunks(items: list[Any], sizes: dict[str, int]) -> list[list[Any]]:
    out: list[list[Any]] = []
    room = 0
    for w in items:
        px = sizes[w.mat.name] ** 2
        if px > room:
            out.append([])
            room = CHUNK
        out[-1].append(w)
        room -= px
    return out


def _one_uv_layer(objs: list[Any], baked: set[str]) -> None:
    """Keep a single UV layer, since engines read the first one. Faces that were not baked
    keep their old UVs in it."""
    for o in objs:
        mesh = o.data
        new = mesh.uv_layers[UV_NAME]
        old = next((u for u in mesh.uv_layers if u.active_render and u.name != UV_NAME), None)
        name = old.name if old else "UVMap"
        if old is not None:
            idx = np.empty(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("material_index", idx)
            idx = np.minimum(idx, len(o.material_slots) - 1)
            keep = [i for i, s in enumerate(o.material_slots) if not s.material or s.material.name not in baked]
            loops = np.repeat(np.isin(idx, keep), _loop_totals(mesh))
            a, b = (np.empty(len(mesh.loops) * 2, dtype=np.float32) for _ in range(2))
            new.data.foreach_get("uv", a)
            old.data.foreach_get("uv", b)
            a, b = a.reshape(-1, 2), b.reshape(-1, 2)
            a[loops] = b[loops]
            new.data.foreach_set("uv", a.ravel())
        for n in [u.name for u in mesh.uv_layers if u.name != UV_NAME]:
            mesh.uv_layers.remove(mesh.uv_layers[n])
        mesh.uv_layers[UV_NAME].name = name
        mesh.uv_layers[0].active_render = True
        for attr in ATTRS.values():
            mesh.attributes.remove(mesh.attributes[attr])


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    start = time.monotonic()
    scene = bpy.data.scenes[job["scene"]]
    if bpy.context.window:
        bpy.context.window.scene = scene
    kwargs = dict(job["export"])
    result = bake_scene(scene, Path(job["tex"]), job["max_size"], bool(kwargs.get("export_apply")))
    bpy.ops.export_scene.gltf(**{**kwargs, "filepath": job["out"]})
    result["seconds"] = round(time.monotonic() - start, 1)
    Path(job["report"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
