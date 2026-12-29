"""End-to-end check of real places: synthetic captures through chisel-scan into Blender.

1. python scripts/check_place.py make DIR          (needs numpy, pillow, ffmpeg)
2. blender -b --python scripts/check_place.py -- DIR
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make(out: Path) -> None:
    sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]
    from scan_package import capture
    from scan_synth import ROOMS, Room

    room = Room(**ROOMS["turned"])
    capture(out / "roomplan.chiselcap", room, with_roomplan=True)
    capture(out / "depth.chiselcap", room)
    (out / "truth.json").write_text(json.dumps({"w": room.w, "d": room.d, "h": room.h, "boxes": len(room.boxes)}))


def check(out: Path) -> None:
    sys.path.insert(0, str(ROOT / "addon"))
    import bpy
    from chisel.engine import Engine
    from chisel.prefs import ChiselConfig

    truth = json.loads((out / "truth.json").read_text())

    def fresh(name: str) -> Engine:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        return Engine(out / name, config=ChiselConfig.for_profile("full", approval_gate="off"))

    def ok(res: dict) -> dict:
        assert res["ok"], res
        return res

    def start(eng: Engine, path: Path, extra: str = "") -> str:
        res = ok(eng.eval(f"place_solve('{path.as_posix()}'{extra})"))
        return res["notes"][0].split("'")[1]

    def wait(eng: Engine, job: str) -> None:
        for _ in range(600):
            note = ok(eng.eval(f"place_status('{job}')"))["notes"][0]
            if "running" not in note:
                assert "done" in note, note
                return
            time.sleep(0.5)
        raise AssertionError("solver took over 5 minutes")

    def walls() -> list:
        return sorted(round(max(o.dimensions[:2]), 2) for o in bpy.data.objects if o.name.startswith("Wall"))

    for name in ("roomplan", "depth"):
        eng = fresh(name)
        t0 = time.time()
        job = start(eng, out / f"{name}.chiselcap")
        wait(eng, job)
        res = ok(eng.eval(f"place_import('{job}')"))
        objs = bpy.data.objects
        print(name, f"{time.time() - t0:.0f}s", res["notes"], res["warnings"][:4], walls())
        want = sorted([truth["w"], truth["d"]] * 2)
        assert all(abs(a - b) < 0.05 for a, b in zip(walls(), want)), (walls(), want)
        boxes = [o for o in objs if o.type == "MESH" and not o.name.startswith(("Wall", "Floor", "Ceiling", "Door", "Window"))]
        assert len(boxes) == truth["boxes"], [o.name for o in boxes]
        assert all(r["manifold"] for r in eng.inspect(limit=100)["objects"] if r["type"] == "MESH")
        shot = eng.capture(f"compare-{int(t0)}.png", view="camera@20", mode="compare", size=640)
        img = bpy.data.images.load(str(out / name / shot["file"]))
        w = img.size[0]
        px = img.pixels[: 4 * w * (img.size[1] // 2 - 2)]  # Blender counts from the bottom: the render
        light = sum(px[0::4]) + sum(px[1::4]) + sum(px[2::4])
        light /= 3 * len(px) / 4
        print("  compare", shot, f"render brightness {light:.2f}")
        assert light > 0.1, "the render is black"
        info = eng.export(str(out / f"{name}.blend"), "blend")
        print("  evidence", info["evidence"])

    # a mesh scan sees the inside of the room only
    eng = fresh("mesh")
    w, d, h = truth["w"], truth["d"], truth["h"]
    for size, at in (((w, d, h), (0, 0, h / 2)), ((1.2, 0.6, 0.75), (0.4, -1, 0.375)), ((0.6, 0.6, 1.0), (-1, 1, 0.5))):
        bpy.ops.mesh.primitive_cube_add(size=1, location=at)
        bpy.context.object.scale = size
    room = next(o for o in bpy.data.objects if o.scale.z == h or abs(o.scale.z - h) < 1e-4)
    room.data.flip_normals()
    bpy.ops.export_scene.gltf(filepath=str(out / "scan.glb"), export_format="GLB")
    eng = fresh("mesh")
    job = start(eng, out / "scan.glb")
    wait(eng, job)
    res = ok(eng.eval(f"place_import('{job}')"))
    print("mesh", res["notes"], res["warnings"][:4], walls())
    assert all(abs(a - b) < 0.05 for a, b in zip(walls(), sorted([w, d] * 2))) and len(walls()) == 4, walls()
    assert len([o for o in bpy.data.objects if o.name.startswith("Box")]) == 2, bpy.data.objects.keys()
    print("PLACE CHECK OK")


if __name__ == "__main__":
    if "--" in sys.argv:
        check(Path(sys.argv[-1]).resolve())
    else:
        make(Path(sys.argv[2]))
