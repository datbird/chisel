"""Headless Blender tests for baking procedural materials into game GLBs."""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addon"
sys.path.insert(0, str(ADDON_ROOT))

import bpy
import numpy as np

from chisel import bake
from chisel.engine import Engine
from chisel.prefs import ChiselConfig


def fresh(tmp: Path, **cfg) -> Engine:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return Engine(tmp / "out", config=ChiselConfig.for_profile("full", approval_gate="off",
                                                               export_bake_size=512, **cfg))


def ok(res: dict) -> dict:
    assert res["ok"], res
    return res


def shot(path: Path, channel: str = "color") -> np.ndarray:
    """Base color or surface normal as a camera sees it, without lighting."""
    scene = bpy.context.scene
    cam = bpy.data.objects.new("TestCam", bpy.data.cameras.new("TestCam"))
    scene.collection.objects.link(cam)
    cam.data.type, cam.data.ortho_scale = "ORTHO", 5.5
    cam.location, cam.rotation_euler = (0, -10, 0.5), (1.5707963, 0, 0)
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.use_denoising = 16, False
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 330, 90, 100
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Raw"
    scene.render.image_settings.file_format = "OPEN_EXR"
    for mat in bpy.data.materials:
        nt = mat.node_tree
        out = nt.get_output_node("ALL")
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        em = nt.nodes.new("ShaderNodeEmission")
        sock = bsdf.inputs[{"color": "Base Color", "rough": "Roughness"}[channel]]
        if sock.is_linked:
            nt.links.new(sock.links[0].from_socket, em.inputs[0])
        elif channel == "color":
            em.inputs[0].default_value = sock.default_value
        else:
            em.inputs[0].default_value = (*[sock.default_value] * 3, 1)
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(path))
    px = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(90, 330, 4)


SCENE = """
A = box(.8,.8,.8) | at(-2,0,.5)
A | mat_proc('Brick', 'tile', color='#b04020', color2='#202020', scale=8)
B = sphere(.45) | at(-1,0,.5)
B | mat_proc('Noisy', 'concrete', color='#30a060', color2='#101040', scale=4)
C = cyl(.4,.8) | at(0,0,.5)
C | mat_proc('Wooden', 'wood', color='#c08040', scale=6)
D = box(.6,.6,.6) | at(1,0,.5)
D | mat('Plain', '#2040ff', .3, 0)
"""


def add_extras() -> None:
    a = bpy.data.objects["B"]
    twin = bpy.data.objects.new("BTwin", a.data)  # shares the mesh of B
    twin.location = (3, 0, 0)
    twin.matrix_world = twin.matrix_basis @ a.matrix_world
    bpy.context.scene.collection.objects.link(twin)
    d = bpy.data.objects["D"].data  # half plain, half procedural
    d.materials.append(bpy.data.materials["Noisy"])
    for p in list(d.polygons)[::2]:
        p.material_index = 1
    mod = a_mod = bpy.data.objects["A"].modifiers.new("Bev", "BEVEL")
    mod.width = 0.05
    assert a_mod


def test_glb_looks_like_the_scene(tmp: Path) -> None:
    for channel in ("color", "rough"):
        eng = fresh(tmp)
        ok(eng.eval(SCENE))
        add_extras()
        before = {o.name: (len(o.data.vertices), len(o.modifiers), len(o.data.uv_layers)) for o in bpy.data.objects}
        nodes = {m.name: len(m.node_tree.nodes) for m in bpy.data.materials}
        res = eng.export(str(tmp / "game.glb"), fmt="glb", preset="godot")
        assert res["baked"]["materials"] == 3, res
        assert not [w for w in res["warnings"] if "UVs" in w or "NOT baked" in w], res
        # the open scene is untouched
        assert before == {o.name: (len(o.data.vertices), len(o.modifiers), len(o.data.uv_layers)) for o in bpy.data.objects}
        assert nodes == {m.name: len(m.node_tree.nodes) for m in bpy.data.materials}
        want = shot(tmp / f"want_{channel}.exr", channel)

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=res["path"])
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        assert {o.name for o in meshes} == {"A", "B", "C", "D", "BTwin"}, meshes
        assert all(len(o.data.uv_layers) == 1 and not any(k.name.startswith("chisel") for k in o.data.attributes)
                   for o in meshes)
        assert bpy.data.objects["B"].data == bpy.data.objects["BTwin"].data
        for name in ("Brick", "Noisy", "Wooden"):
            m = next(m for m in bpy.data.materials if m.name == name)
            assert any(n.type == "NORMAL_MAP" for n in m.node_tree.nodes), name
        got = shot(tmp / f"got_{channel}.exr", channel)
        inside = (want[..., 3] > 0.99) & (got[..., 3] > 0.99)
        assert inside.sum() > 0.95 * (want[..., 3] > 0.99).sum(), "shapes moved"
        diff = np.abs(want - got)[inside][:, :3]
        spread = want[inside][:, :3].std()
        print(f"{channel}: mean error {diff.mean():.4f}, detail in the scene {spread:.4f}")
        assert diff.mean() < 0.02 and diff.mean() < spread / 4, (channel, diff.mean(), spread)


def test_when_it_bakes(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval("A = box(1,1,1)\nA | mat('Plain', '#ff0000', .4, 0)"))
    assert bake.scene_needs_bake(bpy.context.scene) == ([], [])
    assert "baked" not in eng.export(str(tmp / "plain.glb"), preset="godot")
    ok(eng.eval("B = box(1,1,1) | at(3,0,0)\nB | mat_proc('N', 'noise')"))
    assert bake.scene_needs_bake(bpy.context.scene) == (["N"], [])
    assert "baked" not in eng.export(str(tmp / "raw.glb"))
    eng.config.export_bake_materials = False
    assert "baked" not in eng.export(str(tmp / "off.glb"), preset="unity")
    # a failed bake still exports, and says so
    eng.config.export_bake_materials = True
    real, bake.__file__ = bake.__file__, str(tmp / "missing.py")
    try:
        res = eng.export(str(tmp / "fallback.glb"), preset="godot")
    finally:
        bake.__file__ = real
    assert res["bytes"] > 0 and "baked" not in res, res
    assert any("NOT baked" in w for w in res["warnings"]), res


def test_emission_alpha_and_object_random(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval("A = box(1,1,1)\nA | mat_proc('Glow', 'noise')\nB = box(1,1,1) | at(2,0,0)\nB | mat_proc('Rand', 'noise')"))
    nt = bpy.data.materials["Glow"].node_tree
    bsdf, noise = nt.nodes["Principled BSDF"], nt.nodes["Surface_Noise"]
    nt.links.new(noise.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 5.0
    nt.links.new(noise.outputs["Fac"], bsdf.inputs["Alpha"])
    nt = bpy.data.materials["Rand"].node_tree
    info = nt.nodes.new("ShaderNodeObjectInfo")
    nt.links.new(info.outputs["Location"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    res = eng.export(str(tmp / "glow.glb"), preset="unreal")
    assert res["baked"]["materials"] == 2, res
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=res["path"])
    bsdf = next(n for n in bpy.data.materials["Glow"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert bsdf.inputs["Alpha"].is_linked and bsdf.inputs["Emission Color"].is_linked
    assert 1.5 < bsdf.inputs["Emission Strength"].default_value < 5.01, bsdf.inputs["Emission Strength"].default_value


TESTS = [test_glb_looks_like_the_scene, test_when_it_bakes, test_emission_alpha_and_object_random]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        with tempfile.TemporaryDirectory() as d:
            try:
                t(Path(d))
                print("PASS", t.__name__)
            except Exception:
                failed += 1
                print("FAIL", t.__name__)
                traceback.print_exc()
    sys.exit(1 if failed else 0)
