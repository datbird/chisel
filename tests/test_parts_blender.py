"""Headless Blender tests for join, scatter and plant."""

from __future__ import annotations

import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))

import bpy
from mathutils import Vector

from chisel.engine import Engine
from chisel.prefs import ChiselConfig


def fresh(tmp: Path) -> Engine:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return Engine(tmp / "out", config=ChiselConfig.for_profile("full", approval_gate="off"))


def ok(res: dict) -> dict:
    assert res["ok"], res
    return res


def test_join_keeps_materials_and_is_fast(tmp: Path) -> None:
    eng = fresh(tmp)
    lines = [f"p{i} = box(.1) | rot(0,0,{i * 7}) | at({i * .05:.2f},0,0) | mat('{'red' if i % 2 else 'blue'}','#{'ff0000' if i % 2 else '0000ff'}')"
             for i in range(60)]
    lines.append("Row = join(" + ",".join(f"p{i}" for i in range(60)) + ")")
    t0 = time.time()
    ok(eng.eval("\n".join(lines)))
    assert time.time() - t0 < 20
    assert [o.name for o in bpy.data.objects] == ["Row"]
    mesh = bpy.data.objects["Row"].data
    assert sorted(m.name for m in mesh.materials) == ["blue", "red"] and len(mesh.polygons) == 360
    red = [m.name for m in mesh.materials].index("red")
    assert sum(p.material_index == red for p in mesh.polygons) == 180
    assert eng.inspect(names=["Row"])["objects"][0]["manifold"]
    # parts can be used again, no material is fine, and the texture map comes along
    ok(eng.eval("a = box(1)\nb = box(1) | at(3,0,0) | mat('m','#808080') | uv_unwrap()\nc = join(a,b)\nd = a | at(0,5,0)"))
    c = bpy.data.objects["c"].data
    assert len(c.materials) == 2 and c.uv_layers and "d" in bpy.data.objects
    assert not eng.eval("join(c)")["ok"] and not eng.eval("join(c,5)")["ok"]


def test_previews_leave_the_materials_alone(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval("T = join(box(1) | mat('a','#ff0000'), box(.5) | at(2,0,0) | mat('b','#0000ff'))\nU = T | instance()"))
    mesh = bpy.data.objects["T"].data
    look = lambda: ([m.name for m in mesh.materials], [p.material_index for p in mesh.polygons])
    before = look()
    assert set(before[1]) == {0, 1}
    for i, overlay in enumerate(("clay", "sil", "xray", "wire")):
        eng.capture(f"{i}.png", view="front", size=64, overlay=overlay, engine="cycles")
        assert look() == before, (overlay, look())
    res = ok(eng.eval("T | at(0,0,3)"))
    assert not [w for w in res["warnings"] if "user edit" in w], res


def test_copies_move_on_their_own(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval("p = box(.1)\nq = p | instance()"))
    assert bpy.data.objects["q"].data is bpy.data.objects["p"].data
    ok(eng.eval("a = cyl(.1,.1) | mat('m','#ff0000')\nb = a | instance() | at(1,0,0)\nc = a | instance() | at(2,0,0)"))
    o = bpy.data.objects
    ok(eng.eval("b | at(1,5,0) | scale(2,2,2)\nc | rot(0,0,45) | at(z=3)\nd = box(.1) | bevel(vertical,.01)"))
    bpy.context.view_layer.update()
    mid = lambda n: sum((o[n].matrix_world @ v.co for v in o[n].data.vertices), Vector()) / len(o[n].data.vertices)
    for n, want in (("a", (0, 0, 0)), ("b", (1, 5, 0)), ("c", (2, 0, 3))):
        assert (mid(n) - Vector(want)).length < 1e-4, (n, mid(n))
    assert abs(o["a"].dimensions.x - 0.2) < 1e-3 and abs(o["b"].dimensions.x - 0.4) < 1e-3
    ok(eng.eval("t = join(a,b,c)"))
    assert abs(bpy.data.objects["t"].dimensions.y - 5.3) < 0.02, tuple(bpy.data.objects["t"].dimensions)


def test_scatter_sits_on_the_surface(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval("Tree = cone(.5,.01,1.8) | at(2,1,z0=.2)\nBalls = sphere(.03) | mat('r','#ff0000') | scatter(Tree,n=100,z0=.4,vary=0)"))
    balls, tree = bpy.data.objects["Balls"], bpy.data.objects["Tree"]
    n = len(balls.data.vertices) // 100
    inv = tree.matrix_world.inverted()
    for i in range(100):
        mid = sum((v.co for v in balls.data.vertices[i * n : (i + 1) * n]), Vector()) / n
        assert (tree.closest_point_on_mesh(inv @ mid)[1] - inv @ mid).length < 1e-3 and mid.z >= 0.39, mid
    side = sum(balls.data.vertices[i * n].co.x > 2 for i in range(100))
    assert 25 < side < 75, "all on one side"
    assert not eng.eval("sphere(.1) | scatter(Tree,n=99999)")["ok"]
    assert not eng.eval("sphere(.1) | scatter(Tree,z0=50,z1=51)")["ok"]


def test_plants_have_the_size_asked_for(tmp: Path) -> None:
    for kind, h, r in (("fir", 1.9, 0.6), ("leafy", 0.6, 0.35), ("grass", 0.5, 0.3), ("fir", 0.3, 0.1)):
        eng = fresh(tmp)
        t0 = time.time()
        res = ok(eng.eval(f"P = plant('{kind}',h={h},r={r}) | at(1,2,.5)"))
        # at() moves the center
        o = bpy.data.objects["P"]
        d = o.dimensions
        assert abs(d.z / h - 1) < 0.2 and 0.6 < d.x / (2 * r) < 1.35 and 0.6 < d.y / (2 * r) < 1.35, (kind, tuple(d))
        assert time.time() - t0 < 30 and len(o.data.polygons) < 400_000, (time.time() - t0, len(o.data.polygons))
        assert eng.inspect(names=["P"])["objects"][0]["manifold"], (kind, res)
        assert len(o.data.materials) == 3
    eng = fresh(tmp)
    assert not eng.eval("plant('cactus')")["ok"] and not eng.eval("plant('fir',h=900)")["ok"]
    ok(eng.eval("P = plant('leafy',color='#aa3355',seed=2)"))
    a = bpy.data.objects["P"].data.vertices[5].co.copy()
    ok(eng.eval("Q = plant('leafy',seed=2)\nR = plant('leafy',seed=3)"))
    assert (bpy.data.objects["Q"].data.vertices[5].co - a).length < 1e-6
    assert (bpy.data.objects["R"].data.vertices[5].co - a).length > 1e-5


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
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
