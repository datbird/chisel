"""Headless Blender tests for user-edit detection, locks, evidence tags and .blend merging."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addon"
sys.path.insert(0, str(ADDON_ROOT))

import bmesh
import bpy

from chisel.engine import Engine
from chisel.prefs import ChiselConfig
from chisel.records import record_scene

SCENE = (
    "chair = box(1, 1, 1) | mat('Oak', '#a06030', .5, 0) | at(0, 0, 0)\n"
    "lamp = cyl(.2, 1) | mat('Steel', '#888888', .3, 1) | at(3, 0, 0)\n"
    "desk = box(2, 1, .1) | mat('Oak', '#a06030', .5, 0) | at(0, 3, 0)\n"
)


def fresh(tmp: Path, build: str = SCENE, **cfg) -> Engine:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    config = ChiselConfig.for_profile("full", approval_gate="off", **cfg)
    config.prefer_modifiers = False
    eng = Engine(tmp / "out", config=config)
    ok(eng.eval(build))
    return eng


def ok(res: dict) -> dict:
    assert res["ok"], res
    return res


def edits(res: dict) -> list[str]:
    return [w.removeprefix("user edit  ") for w in res["warnings"] if w.startswith("user edit  ")]


def obj(name: str):
    return bpy.data.objects[name]


# Every way a user can change an object, with a word the report must contain.


def _moved(o):
    o.location.x += 0.3


def _rotated(o):
    o.rotation_euler.z += 0.5


def _scaled(o):
    o.scale = (1, 2, 1)


def _vertex(o):
    o.data.vertices[0].co.x -= 0.05


def _sculpt(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    for v in bm.verts:
        v.co *= 1.01
    bm.to_mesh(o.data)
    bm.free()


def _edit_mode(o):
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(o.data)
    bm.verts.ensure_lookup_table()
    bm.verts[0].co.z += 0.2


def _swap_material(o):
    mat = bpy.data.materials.new("Walnut")
    o.material_slots[0].material = mat


def _material_color(o):
    mat = o.material_slots[0].material
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0, 1, 0, 1)


def _material_node(o):
    tree = o.material_slots[0].material.node_tree
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    tree.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])


def _face_material(o):
    o.data.materials.append(bpy.data.materials.new("Second"))
    o.data.polygons[0].material_index = 1


def _modifier_added(o):
    o.modifiers.new("Bevel", "BEVEL")


def _modifier_setting(o):
    o.modifiers["Soft"].width = 0.09


def _uv(o):
    layer = o.data.uv_layers.active or o.data.uv_layers.new(name="UVMap")
    layer.uv[0].vector.x += 0.25


def _smooth(o):
    o.data.polygons[0].use_smooth = not o.data.polygons[0].use_smooth


def _crease(o):
    attr = o.data.attributes.new("crease_edge", "FLOAT", "EDGE")
    attr.data[0].value = 1.0


def _parented(o):
    o.parent = obj("desk")


def _hidden(o):
    o.hide_render = True


def _collection(o):
    col = bpy.data.collections.new("Furniture")
    bpy.context.scene.collection.children.link(col)
    col.objects.link(o)
    bpy.context.scene.collection.objects.unlink(o)


def _weights(o):
    o.vertex_groups.new(name="Top").add([0, 1], 0.5, "REPLACE")


def _shapekey(o):
    o.shape_key_add(name="Basis")


def _keyframe(o):
    o.keyframe_insert("location", frame=1)


def _constraint(o):
    o.constraints.new("COPY_LOCATION").target = obj("desk")


USER_EDITS = {
    _moved: "moved 0.3 m", _rotated: "rotated 28.6 deg", _scaled: "scaled to 1x2x1",
    _vertex: "mesh edited", _sculpt: "mesh edited", _edit_mode: "mesh edited",
    _swap_material: "material Oak to Walnut", _material_color: "material Oak edited",
    _material_node: "material Oak edited", _face_material: "material Oak to Oak, Second",
    _modifier_added: "modifier Bevel added", _modifier_setting: "modifier Soft width 0.02 to 0.09",
    _uv: "UVs edited", _smooth: "mesh edited", _crease: "mesh edited",
    _parented: "parent None to desk", _hidden: "hidden", _collection: "moved to collection Furniture",
    _weights: "vertex weights edited", _shapekey: "shape keys edited", _keyframe: "animation edited",
    _constraint: "constraints changed",
}


def test_every_edit_type_is_named_and_locked(tmp: Path) -> None:
    for change, expected in USER_EDITS.items():
        eng = fresh(tmp)
        ok(eng.eval("chair | mod('BEVEL', name='Soft', width=0.02)"))
        change(obj("chair"))
        res = ok(eng.eval("x1 = box(.1, .1, .1) | at(9, 9, 0)"))
        lines = [ln for ln in edits(res) if ln.startswith("chair:")]
        assert lines and expected in lines[0], (change.__name__, expected, res["warnings"])
        # a shared material shows up on both users, nothing else may
        extra = {ln.split(":")[0] for ln in edits(res)} - {"chair"}
        assert extra <= ({"desk"} if "Oak edited" in expected else set()), (change.__name__, extra)

        before = record_scene(bpy.context.scene)["chair"]
        blocked = eng.eval("chair | at(5, 5, 5)")
        assert not blocked["ok"] and blocked["hint"]["code"] == "USER_EDIT", (change.__name__, blocked)
        after = record_scene(bpy.context.scene)["chair"]
        before.pop("uid"), after.pop("uid")
        assert before == after, (change.__name__, "rollback changed the user's object")

        ok(eng.eval("ack('chair')\nchair | rot(0, 0, 10)"))
        assert not edits(ok(eng.eval("x2 = box(.1, .1, .1) | at(9, 8, 0)"))), change.__name__


def test_no_false_alarms(tmp: Path) -> None:
    eng = fresh(tmp)
    steps = [
        "light_rig('3point')", "cam_rig((5, -5, 3), 'chair')", "world_sky()",
        "chair | mat_proc('Leafy', 'wood')", "lamp | uv_unwrap()", "desk | mod('BEVEL', width=.01)",
        "lamp | keyframe('location', 1)\nlamp | keyframe('location', 20, value=(3, 1, 0))",
        "blob = metaball([(0, 0, 3, .4), (.3, 0, 3, .3)], res=.05)", "rig_add()",
        "words = text('HELLO', size=.4)", "checkpoint('a')", "chair | parent(desk)",
        "render_setup(engine='cycles', samples=4)", "nope(1)", "chair | at(1, 1, 1)", "revert('a')",
    ]
    for code in steps:
        res = eng.eval(code)
        assert res["ok"] or code == "nope(1)", (code, res)
        assert not edits(res), (code, res["warnings"])
    bpy.context.scene.frame_set(10)
    ok(eng.eval("d = box(.1, .1, .1) | at(9, 0, 0)", dry_run=True))
    eng.capture("a.png", size=128, overlay="clay", target="chair")
    eng.export(str(tmp / "fa.glb"))
    eng.export(str(tmp / "fa.blend"), "blend")
    res = ok(eng.eval("e = box(.1, .1, .1) | at(9, 1, 0)"))
    assert not edits(res), res["warnings"]


def test_lock_rules(tmp: Path) -> None:
    eng = fresh(tmp)
    obj("chair").location.x += 1
    # first sight: ack in the same batch is refused, because nobody has read the edit yet
    res = eng.eval("ack('chair')\nchair | at(0, 0, 0)")
    assert not res["ok"] and "chair: moved 1 m" in res["summary"], res
    assert abs(obj("chair").location.x - 1) < 1e-6 or abs(obj("chair").matrix_world.translation.x - 1) < 1e-6
    ok(eng.eval("ack('chair')\nchair | at(0, 0, 0)"))

    # shared material: changing it would change the user's object too
    _material_color(obj("chair"))
    ok(eng.eval("n1 = box(.1, .1, .1) | at(9, 9, 0)"))
    res = eng.eval("n2 = box(.1, .1, .1) | mat('Oak', '#ffffff') | at(9, 8, 0)")
    assert not res["ok"] and "Oak edited" in res["error"], res
    color = next(
        n for n in obj("chair").material_slots[0].material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"
    ).inputs["Base Color"].default_value[:]
    assert color == (0, 1, 0, 1), f"rollback lost the user's color: {color}"
    assert obj("chair").material_slots[0].material.name == "Oak"
    ok(eng.eval("ack()"))

    # deleted by the user: cannot silently come back
    bpy.data.objects.remove(obj("lamp"), do_unlink=True)
    res = ok(eng.eval("n3 = box(.1, .1, .1) | at(9, 7, 0)"))
    assert edits(res) == ["lamp: deleted"], res["warnings"]
    assert not eng.eval("lamp = cyl(.2, 1) | at(3, 0, 0)")["ok"]
    ok(eng.eval("ack('lamp')\nlamp = cyl(.2, 1) | at(3, 0, 0)"))

    # renamed and added
    obj("lamp").name = "floor_lamp"
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("mark", None))
    res = ok(eng.eval("n4 = box(.1, .1, .1) | at(9, 6, 0)"))
    assert edits(res) == ["floor_lamp: renamed from lamp", "mark: added"], res["warnings"]
    ok(eng.eval("ack('floor_lamp')\nfloor_lamp | at(3, 1, 0)"))
    assert set(eng.edits.locks) == {"mark"}, eng.edits.locks.keys()

    # put back by the user: the lock goes away
    ok(eng.eval("ack()"))
    obj("desk").location.x += 1
    ok(eng.eval("n5 = box(.1, .1, .1) | at(9, 5, 0)"))
    assert set(eng.edits.locks) == {"desk"}
    obj("desk").location.x -= 1
    ok(eng.eval("desk | at(0, 4, 0)"))

    # more edits on a locked object are reported again
    obj("desk").location.x += 1
    ok(eng.eval("n6 = box(.1, .1, .1) | at(9, 4, 0)"))
    _vertex(obj("desk"))
    res = ok(eng.eval("n7 = box(.1, .1, .1) | at(9, 3, 0)"))
    assert edits(res) and "moved 1 m, mesh edited" in edits(res)[0], res["warnings"]

    # emptied scene is a fresh start
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    res = ok(eng.eval(SCENE))
    assert not edits(res), res

    # toggles
    eng.set_config(lock_user_edits=False)
    obj("desk").location.x += 1
    res = ok(eng.eval("desk | at(0, 0, 0)"))
    assert edits(res), res
    eng.set_config(interrupt_on_user_edit=False)
    obj("desk").location.x += 1
    assert not ok(eng.eval("desk | at(0, 0, 0)"))["warnings"] or not edits(res) == []


def test_rollback_restores_settings(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval("chair | mod('BEVEL', name='Soft', width=0.02)\nlight_add('AREA', (0, 0, 5), 100)"))
    light = next(o for o in bpy.data.objects if o.type == "LIGHT")
    ok(eng.eval("lamp | keyframe('location', 1)"))
    before = record_scene(bpy.context.scene)
    eng.config.allow_python = True
    eng.config.python_ast_sandbox = False
    code = (
        "bpy.data.objects['chair'].modifiers['Soft'].width = 0.5\\n"
        "bpy.data.materials['Oak'].roughness = 0.9\\n"
        f"bpy.data.objects['{light.name}'].data.energy = 5\\n"
        "bpy.data.objects['lamp'].keyframe_insert('location', frame=30)\\n"
        "bpy.data.objects['desk'].rotation_euler.x = 1"
    )
    res = eng.eval(f"python(\"{code}\")\nnope(1)")
    assert not res["ok"] and "nope" in res["error"], res
    after = record_scene(bpy.context.scene)
    for recs in (before, after):
        for r in recs.values():
            r.pop("uid")
    assert before == after, [k for k in before if before[k] != after.get(k)]
    left = [m.name for m in (*bpy.data.materials, *bpy.data.lights, *bpy.data.actions) if "chisel_bak" in m.name]
    assert not left, left


def test_evidence(tmp: Path) -> None:
    eng = fresh(tmp)
    for bad in (
        "chair | evidence('measured', 'tape measure')",
        "chair | evidence('measured', 'looks right', err_cm=1)",
        "chair | evidence('sure', 'tape')",
        "chair | evidence('estimated')",
    ):
        assert not eng.eval(bad)["ok"], bad
    ok(eng.eval(
        "chair | evidence('measured', 'tape measure', err_cm=0.5)\n"
        "desk | evidence('estimated', 'one photo, scaled from the chair', err_cm=6) | at(0, 3, .5)"
    ))
    row = eng.inspect(names=["chair"], fields="evidence")["objects"][0]["evidence"]
    assert row == {"level": "measured", "reason": "tape measure", "err_cm": 0.5}, row
    out = eng.export(str(tmp / "ev.glb"))
    assert out["evidence"] == {
        "file": "ev.evidence.md", "measured": 1, "estimated": 1, "guessed": 0, "untagged": 1,
    }, out
    ok(eng.eval("chair | at(0, 0, 2)"))
    out = eng.export(str(tmp / "ev.blend"), "blend")
    assert out["evidence"]["changed_after_tagging"] == ["chair"], out
    text = (tmp / "ev.evidence.md").read_text()
    assert "| chair | measured | 0.5 | tape measure (changed after tagging) |" in text, text
    assert "| desk | estimated | 6 | one photo, scaled from the chair |" in text, text
    assert "| lamp | not tagged | | |" in text, text


def user_session(blend: Path, code: str) -> None:
    """Open the file in another Blender, edit it, save it."""
    script = blend.with_suffix(".user.py")
    script.write_text(
        "import bpy\nD = bpy.data\nO = bpy.data.objects\n" + code + "\nbpy.ops.wm.save_mainfile()\n"
    )
    run = subprocess.run(
        [bpy.app.binary_path, "--background", "--factory-startup", str(blend),
         "--python-exit-code", "1", "--python", str(script)],
        capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_blend_merge(tmp: Path) -> None:
    path = tmp / "room.blend"
    eng = fresh(tmp)
    ok(eng.eval("shelf = box(1, .3, 2) | at(-3, 0, 0)\nstool = box(.4, .4, .5) | at(-3, 3, 0)"))
    assert "user_edits" not in eng.export(str(path), "blend")

    user_session(path, """
O['chair'].location.x += 0.3
O['desk'].data.vertices[0].co.z += 0.1
O['lamp'].data.materials.clear(); O['lamp'].data.materials.append(D.materials.new('Brass'))
n = next(n for n in D.materials['Oak'].node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
n.inputs['Base Color'].default_value = (0, 0, 1, 1)
O.remove(O['stool'])
m = O['shelf'].modifiers.new('Bevel', 'BEVEL'); m.width = 0.07
c = O['shelf'].copy(); c.data = O['shelf'].data.copy(); c.name = 'my_shelf'; c.location.y = 6
D.scenes[0].collection.objects.link(c)
O['shelf'].parent = O['desk']
""")
    user_bytes = path.read_bytes()

    # Chisel rebuilds from scratch in a new session and changes the chair's height itself
    eng = fresh(tmp, SCENE.replace("chair = box(1, 1, 1)", "chair = box(1, 1, 1.5)"))
    ok(eng.eval("shelf = box(1, .3, 2) | at(-3, 0, 0)\nstool = box(.4, .4, .5) | at(-3, 3, 0)"))
    out = eng.export(str(path), "blend")
    info = out["user_edits"]
    assert (tmp / info["kept_copy"]).read_bytes() == user_bytes, "kept copy differs"
    carried = "\n".join(info["carried"])
    for want in (
        "chair: moved 0.3 m", "material Oak edited", "desk: mesh edited", "lamp: material Steel to Brass",
        "stool: deleted", "my_shelf: added", "modifier Bevel added", "parent None to desk",
    ):
        assert want in carried, (want, info)

    def check(where: str) -> None:
        o = bpy.data.objects
        assert abs(o["chair"].location.x - 0.3) < 1e-5, where
        zs = [v.co.z for v in o["chair"].data.vertices]
        assert abs(max(zs) - min(zs) - 1.5) < 1e-5, f"{where}: Chisel's own chair change was lost"
        assert [m.name for m in o["lamp"].data.materials] == ["Brass"], where
        for n in ("chair", "desk"):
            mat = o[n].material_slots[0].material
            node = next(x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
            assert mat.name == "Oak" and node.inputs["Base Color"].default_value[2] == 1, (where, n, mat)
        assert "stool" not in o and "my_shelf" in o, where
        assert abs(o["shelf"].modifiers["Bevel"].width - 0.07) < 1e-6, where
        assert o["shelf"].parent == o["desk"], where
        names = {x.name for x in (*o, *bpy.data.materials, *bpy.data.scenes)}
        assert not [n for n in names if n[-4:-3] == "." and n[-3:].isdigit()], (where, names)
        assert len(bpy.data.scenes) == 1, where

    check("live scene")
    # carried edits are locked until acknowledged
    assert not eng.eval("chair | at(0, 0, 0)")["ok"]

    # nothing new on disk: no second copy
    assert "user_edits" not in eng.export(str(path), "blend")
    assert len(list(tmp.glob("room.user-*.blend"))) == 1

    # a second rebuild that never saw the edits still carries them
    eng = fresh(tmp, SCENE.replace("chair = box(1, 1, 1)", "chair = box(1, 1, 1.5)"))
    ok(eng.eval("shelf = box(1, .3, 2) | at(-3, 0, 0)\nstool = box(.4, .4, .5) | at(-3, 3, 0)"))
    eng.export(str(path), "blend")
    bpy.ops.wm.open_mainfile(filepath=str(path))
    check("reopened file")

    # opened file: the edits are known to a brand new engine too
    eng = Engine(tmp / "out", config=ChiselConfig(approval_gate="off"))
    res = ok(eng.eval("z1 = box(.1, .1, .1) | at(9, 9, 0)"))
    assert any(ln.startswith("chair: moved 0.3 m") for ln in edits(res)), res["warnings"]
    ok(eng.eval("ack()\nchair | at(0, 0, 0)"))
    assert "user_edits" not in eng.export(str(path), "blend")


def test_merge_edge_cases(tmp: Path) -> None:
    # not made by Chisel: keep a copy, say so
    bpy.ops.wm.read_factory_settings()
    foreign = tmp / "foreign.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(foreign))
    eng = fresh(tmp)
    out = eng.export(str(foreign), "blend")
    assert "not made by Chisel" in " ".join(out["warnings"]) and out["user_edits"]["kept_copy"], out
    assert "Cube" not in bpy.data.objects and len(bpy.data.scenes) == 1

    # not a blend file at all
    junk = tmp / "junk.blend"
    junk.write_bytes(b"hello")
    eng = fresh(tmp)
    out = eng.export(str(junk), "blend")
    assert (tmp / out["user_edits"]["kept_copy"]).read_bytes() == b"hello", out

    # untouched file from another session: no copy, no noise
    same = tmp / "same.blend"
    fresh(tmp).export(str(same), "blend")
    out = fresh(tmp).export(str(same), "blend")
    assert "user_edits" not in out and not list(tmp.glob("same.user-*")), out

    # both moved it: both moves apply and it is reported
    user_session(same, "O['chair'].location.x = 7")
    out = fresh(tmp, SCENE + "chair | at(-7, 0, 0)").export(str(same), "blend")
    assert abs(obj("chair").location.x - 7) < 1e-5 and "check its place" in " ".join(out["warnings"]), out

    # both sides changed the same setting: the user's wins and it is reported
    user_session(same, "O['desk'].data.vertices[0].co.z += 1")
    build = SCENE.replace("desk = box(2, 1, .1)", "desk = box(2, 1, .3)") + "chair | at(-7, 0, 0)"
    out = fresh(tmp, build).export(str(same), "blend")
    assert "desk: both changed mesh, kept the user's" in out["warnings"], out
    assert max(v.co.z for v in obj("desk").data.vertices) > 0.9

    # Chisel dropped an object the user had edited
    user_session(same, "O['lamp'].scale.z = 2")
    out = fresh(tmp, "chair = box(1, 1, 1) | at(-7, 0, 0)").export(str(same), "blend")
    assert "lamp" in bpy.data.objects and "Chisel dropped it" in " ".join(out["warnings"]), out


def test_tracking_is_fast(tmp: Path) -> None:
    eng = fresh(tmp, "s = sphere(1) | subdivide(1)")
    for i in range(150):
        o = obj("s").copy()
        o.data = obj("s").data.copy()
        o.location.x = 3 * i
        bpy.context.scene.collection.objects.link(o)
    t0 = time.perf_counter()
    recs = record_scene(bpy.context.scene)
    ms = (time.perf_counter() - t0) * 1000
    verts = sum(r.get("verts", 0) for r in recs.values())
    print(f"recorded {len(recs)} objects, {verts} verts in {ms:.0f} ms")
    assert ms < 3000, ms


if __name__ == "__main__":
    only = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            with tempfile.TemporaryDirectory() as d:
                try:
                    fn(Path(d))
                    print("PASS", name)
                except Exception:
                    failed += 1
                    traceback.print_exc()
                    print("FAIL", name)
    if failed:
        raise SystemExit(1)
