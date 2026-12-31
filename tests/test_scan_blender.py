"""Headless Blender test of the scan tools, on a made-up room that is really solved first."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

import bpy
import numpy as np
from mathutils import Vector

from chisel.engine import Engine
from chisel.prefs import ChiselConfig

MAKE = """
import sys; sys.path[:0] = [r'{root}/tests', r'{root}/src']
from scan_package import capture
from scan_synth import ROOMS, Room
capture(r'{tmp}/a.chiselcap', Room(**ROOMS['turned']), with_roomplan=True)
from chisel_scan.cli import main
sys.exit(main(['solve', r'{tmp}/a.chiselcap', '-o', r'{tmp}/place', '--max-frames', '12']))
"""


def ok(res: dict) -> dict:
    assert res["ok"], res
    return res


def room(tmp: Path) -> tuple[Engine, dict]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    eng = Engine(tmp / "out", config=ChiselConfig.for_profile("full", approval_gate="off"))
    ok(eng.eval(f"place_import('{(SOLVED / 'place.json').as_posix()}')"))
    return eng, json.loads((SOLVED / "place.json").read_text())


def pixels(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    buf = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(buf)
    out = buf.reshape(img.size[1], img.size[0], 4)[::-1, :, :3]
    bpy.data.images.remove(img)
    return out


def test_the_room_is_straight(tmp: Path) -> None:
    _, doc = room(tmp)
    assert all(abs((o["rot_z"] + 45) % 90 - 45) < 0.5 for o in doc["objects"] if o["kind"] == "wall")


def test_views(tmp: Path) -> None:
    eng, _ = room(tmp)
    names = set(bpy.data.objects.keys())
    for i, (view, target) in enumerate((("scan", None), ("scan@11", "100,50,420,290"), ("scan@Wall_1", None),
                                        ("scan@Floor", None), ("cloud@top", None))):
        out = eng.capture(f"v{i}.png", view=view, size=600, target=target)
        assert (tmp / "out" / out["file"]).is_file() and max(out["width"], out["height"]) <= 600, out
    for bad in (("scan@Nope", None), ("scan@11", "1,2,3"), ("scan@4000", None), ("scan#99", None)):
        try:
            eng.capture("bad.png", view=bad[0], target=bad[1])
        except ValueError:
            continue
        raise AssertionError(bad)
    assert set(bpy.data.objects.keys()) == names
    res = ok(eng.eval("scan_check()"))
    text = "\n".join(res["notes"])
    assert "scan#1" not in text and "scan@Wall_1" not in text and "scan@Wall_2" in text, text


def test_compare_is_exact_and_can_zoom(tmp: Path) -> None:
    """The model edge must land on the same pixels as in the video, on a frame the solver did not pick."""
    eng, doc = room(tmp)
    picked = {c["frame"] for c in doc["cameras"]}
    frame = next(f for f in range(10, 40) if f not in picked)
    for name, target in (("a", None), ("b", "160,120,480,360")):
        out = eng.capture(f"{name}.png", view=f"camera@{frame}", mode="compare", size=320, engine="cycles", target=target)
        assert out["frame"] == frame, out
        im = pixels(tmp / "out" / f"{name}.png")
        h = im.shape[0] // 2
        photo, model = im[: h - 1], im[-(h - 1):]
        edge = lambda a: np.abs(np.diff(a.mean(2), axis=1))
        p, m = edge(photo) > 0.12, edge(model) > 0.04
        if p.sum() < 20 or m.sum() < 20:
            continue
        wide = m.copy()
        for s in (1, 2, 3):
            wide[:, s:] |= m[:, :-s]
            wide[:, :-s] |= m[:, s:]
        assert (p & wide).sum() / p.sum() > 0.35, (name, (p & wide).sum(), p.sum())
    assert not [o for o in bpy.data.objects if o.name.startswith("_chisel")]
    assert bpy.context.scene.camera.name == "PlaceCamera"


def test_point_on_a_surface_and_from_lidar(tmp: Path) -> None:
    eng, _ = room(tmp)
    res = ok(eng.eval("p = scan_point(12,320,300)\nscan_find(p)\nq = box(.05) | at(p.x, p.y, p.z)"))
    spot = Vector(bpy.data.objects["q"].bound_box[0]) + Vector((0.025,) * 3)
    near = min(
        (o.matrix_world @ o.closest_point_on_mesh(o.matrix_world.inverted() @ spot)[1] - spot).length
        for o in bpy.data.objects if o.type == "MESH" and o.name != "q"
    )
    assert near < 0.05 and "scan_find frame" in "\n".join(res["notes"]), (near, res)
    res = ok(eng.eval("p = scan_point(12,320,470,on=0)"))
    assert "12:320,470 is (" in res["notes"][0] and ",0.000) on z=0" in res["notes"][0], res
    assert not eng.eval("scan_point(12,320,300,on='Nope')")["ok"]
    # just past the edge of a thing its flat side is carried on, far from it is an error
    ok(eng.eval("Slab = box(.2,.2,.02) | at(p.x+.2,p.y,z1=0)".replace("p.x", "q.center[0]").replace("p.y", "q.center[1]")))
    q = bpy.data.objects["q"]
    at = sum((q.matrix_world @ Vector(c) for c in q.bound_box), Vector()) / 8
    from mathutils import Matrix
    cam = Matrix(next(c for c in json.loads((SOLVED / "scan/scan.json").read_text())["cameras"] if c["frame"] == 12)["matrix"])
    eye = cam.translation
    from chisel.modules.scan import _hit
    slab = bpy.data.objects["Slab"]
    for away, good in ((0.05, True), (0.25, True), (0.6, False)):
        goal = Vector((at.x + 0.3 + away, at.y, 0))
        notes: list[str] = []
        try:
            got = _hit("Slab", list(eye), list((goal - eye).normalized()), notes)
            assert good and (got - goal).length < 1e-3 and notes, (away, got, goal)
        except ValueError:
            assert not good, away
    assert not eng.eval("scan_point(12,320)")["ok"]
    ok(eng.eval("b = scan_box(12,280,260,360,340)\nc = box(b[1].x-b[0].x+.01, .1, .1)"))


def test_pixels_of_any_picture_work(tmp: Path) -> None:
    """The same spot, given as pixels of a frame, of a zoom into it, and of a zoom into that zoom."""
    eng, doc = room(tmp)
    spot = lambda code: [float(v) for v in ok(eng.eval(code))["notes"][0].split(" is (")[1].split(")")[0].split(",")]
    want = spot("scan_point(12,320,300)")
    a = eng.capture("a.png", view="scan@12", size=1000)
    assert "Picture v1" in a["say"], a
    k = a["width"] / 640
    b = eng.capture("b.png", view="scan@v1", size=1000, target=f"{220*k},{220*k},{420*k},{380*k}")
    assert "Picture v2" in b["say"], b
    q = b["width"] / 200
    c = eng.capture("c.png", view="scan@v2", size=900, target=f"{50*q},{30*q},{150*q},{130*q}")
    r = c["width"] / 100
    for code in (f"scan_point('v1',{320*k},{300*k})", f"scan_point('v2',{100*q},{80*q})", f"scan_point('v3',{50*r},{50*r})"):
        got = spot(code)
        assert max(abs(x - y) for x, y in zip(got, want)) < 0.01, (code, got, want)
    out = eng.capture("d.png", view="camera@v2", mode="compare", size=200, engine="cycles", target=f"0,0,{100*q},{80*q}")
    assert out["frame"] == 12, out
    # a wall photo: its pixels are on the wall
    wall = next(o for o in doc["objects"] if o["kind"] == "wall")
    w = eng.capture("w.png", view=f"scan@{wall['name']}", size=600)
    name = w["say"].split()[1].rstrip(":")
    p = spot(f"scan_point('{name}',{(w['width']+44)/2},{(w['height']+18)/2})")
    mid = wall["center"]
    assert abs(p[2] - mid[2]) < 0.02 and 0.03 < math.dist(p[:2], mid[:2]) < 0.07, (p, mid)
    ok(eng.eval(f"Art = scan_cutout('{name}',[(150,60),(250,130)])"))
    t = eng.capture("t.png", view="cloud@top", size=600)
    name = t["say"].split()[1].rstrip(":")
    ok(eng.eval(f"scan_box('v1',{280*k},{260*k},{360*k},{340*k})\nscan_item('Thing',frame='v1')\nscan_item('Thing2',frame='{name}')"))
    assert not eng.eval("scan_point('v99',1,1)")["ok"] and not eng.eval(f"scan_box('{name}',1,1,9,9)")["ok"]


def test_paint_keeps_shape_and_evidence(tmp: Path) -> None:
    eng, doc = room(tmp)
    wall = max((o for o in doc["objects"] if o["kind"] == "wall"), key=lambda o: o["size"][0])["name"]
    obj = bpy.data.objects[wall]
    before = [tuple(v.co) for v in obj.data.vertices], obj.matrix_world.copy()
    res = ok(eng.eval(f"{wall} | scan_paint(res=256)"))
    assert "the video shows" in res["notes"][0] and not [w for w in res["warnings"] if "overlaps Floor" in w], res
    assert before == ([tuple(v.co) for v in obj.data.vertices], obj.matrix_world)
    mat = obj.active_material
    img = next(n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE")
    assert img.packed_file and tuple(img.size) == (256, 256)
    out = eng.export(str(tmp / "room.glb"))
    assert "changed_after_tagging" not in out["evidence"], out
    assert not list((tmp / "out").glob("chisel_paint_*"))
    assert not eng.eval("x9 = box(.1) | at(50,50,50) | scan_paint()")["ok"]


def test_mat_has_real_size_and_the_scan_colors(tmp: Path) -> None:
    eng, doc = room(tmp)
    wall = max((o for o in doc["objects"] if o["kind"] == "wall"), key=lambda o: o["size"][0])
    res = ok(eng.eval(f"{wall['name']} | scan_mat('plaster',res=256)"))
    got = [int(res["notes"][0].split("colors ")[1].split()[1][i : i + 2], 16) / 255 for i in (1, 3, 5)]
    assert max(abs(a - b) for a, b in zip(got, wall["color"])) < 0.15, (got, wall["color"])
    # 1 UV unit is one tile, 0.6 m for plaster
    obj = bpy.data.objects[wall["name"]]
    face = max(obj.data.polygons, key=lambda p: p.area)
    uv = [obj.data.uv_layers.active.data[i].uv for i in face.loop_indices]
    us = [obj.data.vertices[i].co.x for i in face.vertices]
    assert abs((max(u.x for u in uv) - min(u.x for u in uv)) * 0.6 - (max(us) - min(us))) < 1e-3
    out = eng.export(str(tmp / "room.glb"))
    assert "changed_after_tagging" not in out["evidence"], out
    # without any scan, from a given color, with the grain along the long side
    bpy.ops.wm.read_factory_settings(use_empty=True)
    eng = Engine(tmp / "out2", config=ChiselConfig.for_profile("full", approval_gate="off"))
    ok(eng.eval("Plank = box(.2,1.6,.03) | scan_mat('oak',color='#8a6a48',res=256)"))
    obj = bpy.data.objects["Plank"]
    uv = [d.uv for d in obj.data.uv_layers.active.data]
    assert abs((max(u.x for u in uv) - min(u.x for u in uv)) * 0.8 - 1.6) < 1e-3
    from chisel.bake import classify
    assert classify(obj.active_material) == "plain" and obj.active_material.node_tree.nodes
    assert all(n.image.packed_file for n in obj.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
    for bad in ("scan_mat('cheese',color='#888888')", "scan_mat('wood')", "scan_mat('copy',color='#888888')",
                "scan_mat('wood',color='#888888',grain='q')"):
        assert not eng.eval(f"Plank | {bad}")["ok"], bad


def test_cutout_lies_on_the_wall(tmp: Path) -> None:
    eng, doc = room(tmp)
    # aim at the middle of a wall from a frame that shows it
    from mathutils import Matrix
    for c in doc["cameras"]:
        inv = Matrix(c["matrix"]).inverted()
        for o in doc["objects"]:
            if o["kind"] != "wall":
                continue
            p = inv @ Vector(o["center"])
            fx, fy, cx, cy = c["intrinsics"]
            x, y = cx + fx * p.x / -p.z, cy - fy * p.y / -p.z
            if p.z > -0.5 or not (80 < x < c["width"] - 80 and 80 < y < c["height"] - 80):
                continue
            s = 640 / c["width"]
            x, y = x * s, y * s
            code = f"Sign = scan_cutout({c['frame']},[({x-30},{y-20}),({x+30},{y+20})],on={o['name']},thick=.02)"
            if not eng.eval(code)["ok"]:
                continue
            sign, wall = bpy.data.objects["Sign"], bpy.data.objects[o["name"]]
            local = [wall.matrix_world.inverted() @ (sign.matrix_world @ v.co) for v in sign.data.vertices]
            assert abs(max(v.y for v in local) + o["size"][1] / 2) < 2e-3, local
            assert abs(max(v.y for v in local) - min(v.y for v in local) - 0.02) < 2e-3, local
            assert sign["chisel_evidence"] == "estimated" and len(sign.data.polygons) == 6
            return
    raise AssertionError("no frame shows the middle of a wall")


def test_check_finds_what_is_missing(tmp: Path) -> None:
    eng, doc = room(tmp)
    box = next(o for o in doc["objects"] if o["kind"] == "box")
    gaps = lambda: [n for n in ok(eng.eval("scan_check(20)"))["notes"] if n.startswith("  ")]
    before = len(gaps())
    bpy.data.objects.remove(bpy.data.objects[box["name"]], do_unlink=True)
    lines = gaps()
    assert len(lines) > before, lines
    x, y, _ = box["center"]
    spans = [[float(v) for p in line.split(" m, ")[1].split(", see")[0].split(" ")[1::2] for v in p.split("..")] for line in lines]
    assert any(s[0] - 0.2 < x < s[1] + 0.2 and s[2] - 0.2 < y < s[3] + 0.2 for s in spans), (box, lines)
    res = ok(eng.eval("scan_item('Lamp',frame=3)\nscan_item('Old rug',skip='not wanted')\nscan_item('Big bench')"))
    assert res["notes"] == ["scan list: 3 things, 2 to build"], res
    ok(eng.eval("Lamp_shade = box(.1) | at(0,0,1)"))
    text = "\n".join(ok(eng.eval("scan_check()"))["notes"])
    assert "2 of 3 listed things done. To build: Big bench" in text, text


def test_without_a_scan_it_says_so(tmp: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    eng = Engine(tmp / "out", config=ChiselConfig.for_profile("full", approval_gate="off"))
    res = eng.eval("scan_check()")
    assert not res["ok"] and "place_solve" in res["error"], res
    eng.set_config(module_real_place=False)
    assert eng.eval("scan_check()")["hint"]["code"] == "PERMISSION_DENIED"


if __name__ == "__main__":
    only = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    failed = 0
    with tempfile.TemporaryDirectory() as shared:
        venv = ROOT / ".venv/bin/python"
        python = str(venv) if venv.is_file() else shutil.which("python") or shutil.which("python3")
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        subprocess.run([python, "-c", MAKE.format(root=ROOT, tmp=shared)], check=True, env=env)
        SOLVED = Path(shared) / "place"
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
