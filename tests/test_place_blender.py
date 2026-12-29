"""Headless Blender tests for real-place import, the solver job and the photo compare view."""

from __future__ import annotations

import json
import math
import os
import stat
import sys
import tempfile
import time
import traceback
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addon"
sys.path.insert(0, str(ADDON_ROOT))

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

from chisel.engine import Engine
from chisel.prefs import ChiselConfig

W, H, FX, CX, CY = 640, 480, 500.0, 300.0, 260.0


def fresh(tmp: Path, **cfg) -> Engine:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return Engine(tmp / "out", config=ChiselConfig.for_profile("full", approval_gate="off", **cfg))


def ok(res: dict) -> dict:
    assert res["ok"], res
    return res


def ev(level="measured", err=1.0):
    out = {"level": level, "reason": "LiDAR scan"}
    if err is not None:
        out["err_cm"] = err
    return out


def place(**extra) -> dict:
    objs = [
        {"name": "Floor", "kind": "floor", "center": [0, 0, -0.05], "size": [4, 3, 0.1], "evidence": ev()},
        {"name": "Wall 1", "kind": "wall", "center": [0, 1.5, 1.25], "size": [4, 0.1, 2.5],
         "color": [0.8, 0.2, 0.2], "evidence": ev()},
        {"name": "Wall 2", "kind": "wall", "center": [2, 0, 1.25], "size": [3, 0.1, 2.5], "rot_z": 90,
         "evidence": ev("estimated", None)},
        {"name": "Door", "kind": "door", "center": [-1, 1.5, 1.0], "size": [0.9, 0.05, 2.0],
         "wall": "Wall 1", "evidence": ev()},
        {"name": "Window", "kind": "window", "center": [1, 1.5, 1.5], "size": [1, 0.05, 0.8],
         "wall": "Wall 1", "evidence": ev()},
        {"name": "Arch", "kind": "opening", "center": [2, 0.2, 1.1], "size": [1, 0.1, 2.2], "rot_z": 90,
         "wall": "Wall 2", "evidence": ev()},
        {"name": "Table", "kind": "box", "category": "table", "center": [0.5, 0, 0.4],
         "size": [1.2, 0.6, 0.8], "rot_z": 30, "evidence": ev("guessed", None)},
    ]
    return {"format": "chisel-place", "version": 1, "units": "m", "up": "z", "source": "roomplan",
            "objects": objs, "warnings": ["one test warning"], **extra}


def cameras(folder: Path) -> list[dict]:
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    cams = []
    for i, frame in enumerate((0, 10, 20)):
        img = bpy.data.images.new("f", W, H)
        img.generated_color = (1.0, 0.0, 0.0, 1.0) if i == 1 else (0.0, 0.0, 1.0, 1.0)
        img.filepath_raw = str(folder / f"frames/{frame:06d}.png")
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)
        look = (Vector((0.5, 0, 0.8)) - Vector((-1.5 + i * 0.2, -1.2, 1.6))).to_track_quat("-Z", "Y")
        m = Matrix.Translation((-1.5 + i * 0.2, -1.2, 1.6)) @ look.to_matrix().to_4x4()
        cams.append({"frame": frame, "t": frame / 30, "matrix": [list(r) for r in m],
                     "intrinsics": [FX, FX, CX, CY], "width": W, "height": H,
                     "exposure": 0.01 * 2**i, "iso": 100, "image": f"frames/{frame:06d}.png"})
    return cams


def test_import_builds_clean_room(tmp: Path) -> None:
    eng = fresh(tmp)
    path = tmp / "place.json"
    path.write_text(json.dumps(place()))
    res = ok(eng.eval(f"place_import('{path.as_posix()}')"))
    assert "one test warning" in res["warnings"] and "6 objects" in " ".join(res["notes"]), res
    rows = {o["name"]: o for o in eng.inspect(names=["Wall_1", "Wall_2", "Door", "Table", "Floor"])["objects"]}
    assert all(r["manifold"] for r in rows.values()), rows
    # volume proves the holes: the door reaches the floor, the window sits inside
    want = (4 * 2.5 - 0.9 * 2.0 - 1 * 0.8) * 0.1
    assert abs(rows["Wall_1"]["volume"] - want) < 1e-3, (rows["Wall_1"], want)
    assert abs(rows["Wall_2"]["volume"] - (3 * 2.5 - 2.2) * 0.1) < 1e-3, rows["Wall_2"]
    o = bpy.data.objects
    assert "Arch" not in o and o["Door"].parent == o["Wall_1"]
    assert (o["Door"].matrix_world.translation - Vector((-1, 1.5, 1.0))).length < 1e-5
    assert all(len(p.vertices) == 4 for p in o["Wall_1"].data.polygons)
    assert o["Table"]["chisel_evidence"] == "guessed" and o["Table"]["category"] == "table"
    # names work as variables, and nothing looks like a user edit afterwards
    res = ok(eng.eval("Table | at(0, 0, .4)"))
    assert not [w for w in res["warnings"] if "user edit" in w], res
    out = eng.export(str(tmp / "room.glb"))
    assert out["evidence"]["measured"] == 4 and out["evidence"]["guessed"] == 1, out
    assert out["evidence"]["changed_after_tagging"] == ["Table"], out


def test_camera_and_compare(tmp: Path) -> None:
    eng = fresh(tmp)
    data = place(cameras=cameras(tmp))
    path = tmp / "place.json"
    path.write_text(json.dumps(data))
    ok(eng.eval(f"place_import('{path.as_posix()}')"))
    scene, cam = bpy.context.scene, bpy.context.scene.camera
    for row in data["cameras"]:
        scene.frame_set(row["frame"])
        for p in ((0.5, 0, 0.8), (0, 1.5, 1.25), (1, 1, 0)):
            local = Matrix(row["matrix"]).inverted() @ Vector(p)
            u, v = FX * local.x / -local.z + CX, CY - FX * local.y / -local.z
            got = world_to_camera_view(scene, cam, Vector(p))
            assert abs(got.x * W - u) < 0.2 and abs((1 - got.y) * H - v) < 0.2, (p, got, u, v)
    assert scene.render.fps == 30 and (scene.frame_start, scene.frame_end) == (0, 20)
    scene.frame_set(20)
    assert abs(scene.view_settings.exposure - 1) < 1e-4, scene.view_settings.exposure

    scene.frame_set(3)
    out = eng.capture("cmp.png", view="camera@11", size=160, mode="compare")
    assert out["frame"] == 10 and scene.frame_current == 3, out
    img = bpy.data.images.load(str(tmp / "out" / "cmp.png"))
    w, h = img.size
    px = img.pixels[:]
    top = px[4 * (w * (h - 10) + w // 2) :][:3]
    assert w == 160 and h == 242 and top[0] > 0.95 and top[2] < 0.05, (w, h, top)
    for bad in ({"view": "iso", "mode": "compare"}, {"view": "camera@x"}):
        try:
            eng.capture("bad.png", **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_object_capture_model(tmp: Path) -> None:
    fresh(tmp)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1)
    bpy.context.object.name = bpy.context.object.data.name = "Vase"
    bpy.ops.wm.usd_export(filepath=str(tmp / "model.usdz"))
    eng = fresh(tmp)
    path = tmp / "place.json"
    path.write_text(json.dumps({**place(), "objects": [], "model": "model.usdz"}))
    res = ok(eng.eval(f"place_import('{path.as_posix()}')"))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(meshes) == 1 and meshes[0]["chisel_evidence"] == "estimated", res
    assert abs(meshes[0].dimensions.x - 0.2) < 1e-3, meshes[0].dimensions


def test_bad_files_leave_no_trace(tmp: Path) -> None:
    eng = fresh(tmp)
    path = tmp / "place.json"
    for data in (
        {"format": "other"},
        place(version=9),
        {**place(), "objects": [{"name": "A", "kind": "box", "center": [0, 0], "size": [1, 1, 1]}]},
        {**place(), "objects": [{"name": "A", "kind": "box", "center": [0, 0, float("nan")], "size": [1, 1, 1]}]},
        place(model="../../secret.glb"),
    ):
        path.write_text(json.dumps(data))
        res = eng.eval(f"place_import('{path.as_posix()}')")
        assert not res["ok"] and "expected" not in res["error"], (data, res)
        assert not bpy.data.objects[:] and not bpy.data.cameras[:], (data, bpy.data.objects.keys())
    assert not eng.eval("place_import('nope')")["ok"]


def test_roomplan_usdz(tmp: Path) -> None:
    eng = fresh(tmp)
    # same names and box shapes as Apple's export, turned 25 degrees
    turn = Matrix.Rotation(math.radians(25), 4, "Z")
    parts = {
        "Wall0": ((0, 1.5, 1.25), (4, 0.02, 2.5), 0), "Wall1": ((2, 0, 1.25), (3, 0.02, 2.5), 90),
        "Door0": ((-1, 1.5, 1.0), (0.9, 0.02, 2.0), 0), "Table0": ((0.3, 0, 0.4), (1.2, 0.7, 0.8), 0),
        "Floor0": ((0, 0, 0), (4, 3, 0.01), 0),
    }
    for name, (c, s, rot) in parts.items():
        bpy.ops.mesh.primitive_cube_add(size=1)
        o = bpy.context.object
        o.name = o.data.name = name
        o.matrix_world = (
            turn @ Matrix.Translation(c) @ Matrix.Rotation(math.radians(rot), 4, "Z") @ Matrix.Diagonal((*s, 1))
        )
    usdz = tmp / "Room.usdz"
    bpy.ops.wm.usd_export(filepath=str(usdz))
    eng = fresh(tmp)
    ok(eng.eval(f"place_import('{usdz.as_posix()}')"))
    o = bpy.data.objects
    assert set(o.keys()) >= set(parts), o.keys()
    assert abs(o["Wall0"].dimensions.x - 4) < 1e-3 and o["Door0"].parent == o["Wall0"], o["Wall0"].dimensions
    ang = math.degrees(o["Wall1"].matrix_world.to_euler().z) % 180
    assert abs(ang - 115) < 0.1, ang
    want = turn @ Vector(parts["Table0"][0])
    assert (o["Table0"].matrix_world.translation - want).length < 1e-3
    hole = eng.inspect(names=["Wall0"])["objects"][0]
    assert hole["manifold"] and abs(hole["volume"] - (10 - 1.8) * 0.02) < 1e-3, hole
    assert o["Wall0"]["chisel_evidence"] == "measured"


def fake_solver(tmp: Path, body: str) -> str:
    script = tmp / "fake.py"
    script.write_text(body)
    if os.name == "nt":
        run = tmp / "fake.bat"
        run.write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        run = tmp / "fake.sh"
        run.write_text(f'#!/bin/sh\nexec python3 "{script}" "$@"\n')
        run.chmod(run.stat().st_mode | stat.S_IEXEC)
    return str(run)


def wait_job(eng: Engine, job: str) -> str:
    for _ in range(100):
        note = " ".join(ok(eng.eval(f"place_status('{job}')"))["notes"])
        if "running" not in note:
            return note
        time.sleep(0.1)
    raise AssertionError("solver never finished")


def test_solver_job(tmp: Path) -> None:
    (tmp / "room.mp4").write_bytes(b"x")
    good = (
        "import json,sys,time\nout=sys.argv[sys.argv.index('-o')+1]\n"
        "assert '--known' in sys.argv\ntime.sleep(.3)\n"
        f"open(out+'/place.json','w').write({json.dumps(json.dumps(place()))})\n"
    )
    eng = fresh(tmp, scan_command=fake_solver(tmp, good))
    res = ok(eng.eval(f"place_solve('{(tmp / 'room.mp4').as_posix()}', known='tile=0.6')"))
    job = res["notes"][0].split("'")[1]
    assert not eng.eval(f"place_import('{job}')")["ok"], "imported before it finished"
    assert "done" in wait_job(eng, job)
    ok(eng.eval(f"place_import('{job}')"))
    assert "Wall_1" in bpy.data.objects

    # a mesh scan is sampled to points first, and the scan itself is not left in the scene
    bpy.ops.mesh.primitive_cube_add(size=2)
    glb = tmp / "scan.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB")
    check = (
        "import sys,zipfile\nassert sys.argv[2].endswith('scan.npz')\n"
        "assert {'points.npy','normals.npy'}<=set(zipfile.ZipFile(sys.argv[2]).namelist())\n"
        "sys.exit('no floor found')\n"
    )
    eng = fresh(tmp, scan_command=fake_solver(tmp, check))
    res = ok(eng.eval(f"place_solve('{glb.as_posix()}')"))
    assert not bpy.data.objects[:], bpy.data.objects.keys()
    note = wait_job(eng, res["notes"][0].split("'")[1])
    assert "failed" in note and "no floor found" in note, note

    assert not eng.eval("place_solve('/nope.mp4')")["ok"]
    eng.set_config(module_real_place=False)
    assert eng.eval("place_solve('/nope.mp4')")["hint"]["code"] == "PERMISSION_DENIED"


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
