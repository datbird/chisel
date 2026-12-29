"""Phase 2 & 3 integration test suite running inside headless Blender."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = REPO_ROOT / "addon"
BENCH_DIR = REPO_ROOT / "bench"

for p in (str(ADDON_DIR), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import bmesh
    import bpy
    from mathutils import Matrix
except ImportError:
    bpy = None


def _clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def _check_manifold(obj) -> tuple[bool, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        manifold = (
            len(bm.faces) > 0
            and all(e.is_manifold for e in bm.edges)
            and all(v.is_manifold for v in bm.verts)
        )
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        bmin = (min(xs), min(ys), min(zs))
        bmax = (max(xs), max(ys), max(zs))
        dims = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
        return manifold, bmin, bmax, dims
    finally:
        bm.free()


def _assert_close_tuple(actual, expected, tol=1e-3, label=""):
    for a, b in zip(actual, expected):
        assert abs(a - b) <= tol, f"{label}: {actual} != {expected} (tol={tol})"


def _assert_identity_matrix(obj) -> None:
    ident = Matrix.Identity(4)
    for r in range(4):
        for c in range(4):
            assert abs(obj.matrix_world[r][c] - ident[r][c]) < 1e-6, (
                f"{obj.name}.matrix_world not identity: {obj.matrix_world}"
            )


def _run_primitives_tests(engine) -> None:
    _clear_scene()
    res = engine.eval(
        "\n".join(
            [
                "b1 = box(2)",
                "b2 = box(w=1.5, d=2.5, h=0.5)",
                "c1 = cyl(0.5, 2.0)",
                "c2 = cyl(radius=0.4, height=1.2, axis='x')",
                "c3 = cyl(0.4, 1.2, axis='y')",
                "h6 = cyl(1.0, 0.8, segs=6)",
                "k1 = cone(1.0, 0.5, 1.4)",
                "k2 = cone(0.8, 0.0, 1.2)",
                "k3 = cone(0.0, 0.8, 1.2)",
                "s1 = sphere(0.75)",
                "t1 = torus(1.0, 0.25)",
                "t2 = torus(1.0, 0.25, axis='x')",
                "p1 = plane(2.0, 1.0)",
                "pr = profile([(0,0), (2,0), (2,1), (0,1)]) | extrude(0.5)",
                "rev_open = revolve([(0,0), (0.6,0), (0.6,0.2), (0.3,0.6), (0,0.6)])",
                "rev_loop = revolve([(0.5,-0.2), (0.8,-0.2), (0.8,0.2), (0.5,0.2)])",
                "rev_part = revolve([(0,0), (0.5,0), (0.5,0.5), (0,0.5)], segs=16, angle=180)",
                "tb = tube([(0,0,0), (1,0,0), (1,0,1)], 0.1, smooth=2)",
            ]
        )
    )
    assert res["ok"] is True

    expected_solids = {
        "b1": (2.0, 2.0, 2.0),
        "b2": (1.5, 2.5, 0.5),
        "c1": (1.0, 1.0, 2.0),
        "c2": (1.2, 0.8, 0.8),
        "c3": (0.8, 1.2, 0.8),
        "h6": (2.0, math.sqrt(3.0), 0.8),
        "k1": (2.0, 2.0, 1.4),
        "k2": (1.6, 1.6, 1.2),
        "k3": (1.6, 1.6, 1.2),
        "s1": (1.5, 1.5, 1.5),
        "t1": (2.5, 2.5, 0.5),
        "t2": (0.5, 2.5, 2.5),
        "pr": (2.0, 1.0, 0.5),
        "rev_open": (1.2, 1.2, 0.6),
        "rev_loop": (1.6, 1.6, 0.4),
        "rev_part": (1.0, 0.5, 0.5),
    }
    for name, exp_dims in expected_solids.items():
        obj = bpy.context.scene.objects[name]
        _assert_identity_matrix(obj)
        manifold, _bmin, _bmax, dims = _check_manifold(obj)
        assert manifold, f"{name} is not manifold"
        _assert_close_tuple(dims, exp_dims, tol=1e-2, label=name)

    # Hex orientation check: X in [-1, 1], Y in [-sqrt(3)/2, sqrt(3)/2]
    _, hbmin, hbmax, _ = _check_manifold(bpy.context.scene.objects["h6"])
    _assert_close_tuple(hbmin, (-1.0, -math.sqrt(3.0) / 2.0, -0.4), tol=1e-4, label="h6 min")
    _assert_close_tuple(hbmax, (1.0, math.sqrt(3.0) / 2.0, 0.4), tol=1e-4, label="h6 max")

    # Plane is a 2D quad at Z=0
    p1 = bpy.context.scene.objects["p1"]
    assert len(p1.data.polygons) == 1
    assert all(abs(v.co.z) < 1e-6 for v in p1.data.vertices)

    # Tube manifold
    tb = bpy.context.scene.objects["tb"]
    manifold, tbmin, tbmax, _ = _check_manifold(tb)
    assert manifold, "tube is not manifold"
    assert abs(tbmin[0] - 0.0) < 1e-3 and tbmax[0] > 1.05 and abs(tbmax[2] - 1.0) < 1e-3


def _run_ops_and_security_tests(engine, engine_py) -> None:
    _clear_scene()
    from chisel.lang import SelectorError

    # Mesh ops
    res = engine.eval(
        "\n".join(
            [
                "bev = box(2, 2, 1) | bevel(vertical, width=0.1, segments=2)",
                "sh = box(2, 2, 1) | at(z=0.5) | shell(0.15, open=top, floor=0.2)",
                "ext = box(1, 1, 1) | extrude(top, 0.5)",
                "ins = box(2, 2, 1) | inset(top, 0.2, depth=0.1)",
                "sub = box(1, 1, 1) | subdivide(2, smooth=True)",
                "sm = box(1, 1, 1) | subdivide(1, smooth=False) | smooth(2, factor=0.5)",
                "mir = box(1, 1, 1) | at(x=1.0) | mirror('x', merge=True)",
                "arr = box(0.5, 0.5, 0.5) | array(3, (1.0, 0.0, 0.0))",
                "dec = sphere(1.0) | decimate(0.5)",
                "colored = box(1, 1, 1) | mat('Steel', color='#8090a0', rough=0.3, metal=0.9)",
                "child = box(0.5, 0.5, 0.5) | parent(colored) | hide()",
                "victim = box(1, 1, 1)",
                "delete(victim, confirm=True)",
            ]
        )
    )
    assert res["ok"] is True
    assert "victim" not in bpy.context.scene.objects
    for solid_name in ("bev", "sh", "ext", "ins", "sub", "sm", "mir", "arr", "dec", "colored"):
        obj = bpy.context.scene.objects[solid_name]
        manifold, _, _, _ = _check_manifold(obj)
        assert manifold, f"{solid_name} is not manifold"

    assert len(bpy.context.scene.objects["arr"].data.polygons) == 18
    assert bpy.context.scene.objects["colored"].data.materials[0].name == "Steel"
    assert bpy.context.scene.objects["child"].parent == bpy.context.scene.objects["colored"]
    assert bpy.context.scene.objects["child"].hide_get() is True

    # shell floor=0.2 check
    sh_obj = bpy.context.scene.objects["sh"]
    bm = bmesh.new()
    try:
        bm.from_mesh(sh_obj.data)
        bm.normal_update()
        floor_faces = [
            f for f in bm.faces if f.normal.z > 0.7 and f.calc_center_median().z < 0.9
        ]
        assert floor_faces, "expected interior floor faces in shell"
        assert abs(floor_faces[0].calc_center_median().z - 0.2) < 1e-4
    finally:
        bm.free()

    # python() blocked by default (rolled back cleanly)
    py_fail = engine.eval("python('x = 1')")
    assert py_fail["ok"] is False
    assert py_fail["rolled_back"] is True
    assert "fail line 1:" in py_fail["error"]

    # delete(confirm=False) rejected (rolled back cleanly)
    del_fail = engine.eval("delete(bev, confirm=False)")
    assert del_fail["ok"] is False
    assert del_fail["rolled_back"] is True
    assert "fail line 1:" in del_fail["error"]

    # python() works when allow_python=True
    py_res = engine_py.eval("python('bpy.data.objects[\"bev\"].pass_index = 7')")
    assert py_res["ok"] is True
    assert bpy.data.objects["bev"].pass_index == 7

    # Empty selector rolls back cleanly with SelectorError message
    sel_fail = engine.eval("cyl(0.5, 1.0) | bevel(edges(z=99.0), 0.05)")
    assert sel_fail["ok"] is False
    assert sel_fail["rolled_back"] is True
    assert "fail line 1:" in sel_fail["error"]


def _run_selector_and_placement_tests(engine) -> None:
    _clear_scene()
    # Selectors across box, cylinder, beveled box, hex prism
    res = engine.eval(
        "\n".join(
            [
                "bx = box(4, 2, 1) | bevel(edges(longest=4, axis='x'), 0.1, 1)",
                "cy = cyl(0.5, 1.0) | bevel(bottom_rim, 0.05, 1)",
                "hx = cyl(1.0, 0.8, segs=6) | bevel(outer_rim, 0.1, 1)",
                "bv = box(2, 2, 1) | bevel(vertical, 0.2, 2) | bevel(top_rim, 0.05, 1)",
                "bx_h = box(2, 2, 1) | bevel(horizontal, 0.05, 1)",
                "bx_c = box(2, 2, 1) | bevel(corners, 0.05, 1)",
                "bx_f = box(2, 2, 1) | inset(faces(normal=+z), 0.2)",
                "bx_s = box(2, 2, 1) | inset(sides, 0.1)",
                "bx_b = box(2, 2, 1) | inset(bottom, 0.1)",
            ]
        )
    )
    assert res["ok"] is True
    for name in ("bx", "cy", "hx", "bv", "bx_h", "bx_c", "bx_f", "bx_s", "bx_b"):
        manifold, _, _, _ = _check_manifold(bpy.context.scene.objects[name])
        assert manifold, f"{name} is not manifold"

    # Placement helpers, consumption + template reuse, existing scene lookup, unassigned name
    _clear_scene()
    res = engine.eval(
        "\n".join(
            [
                "base = box(2, 2, 1) | at(z0=0)",
                "topper = box(1, 1, 0.5) | on(base)",
                "al = box(0.5, 0.5, 0.5) | align(base, x='max', y='min', z='center')",
                "gp = box(0.5, 0.5, 0.5) | gap(base, 0.25, axis='+x')",
                "rt = box(2, 1, 1) | rot(z=90)",
                "sc = box(1, 1, 1) | scale(2, 3, 4)",
                "sc_u = box(1, 1, 1) | scale(2)",
                "tmpl = cyl(0.1, 1.0)",
                "p_a = tmpl | place([(1, 1), (-1, -1)])",
                "p_b = tmpl | at(x=5) | rot(y=90)",
            ]
        )
    )
    assert res["ok"] is True
    assert "tmpl" not in bpy.context.scene.objects, "consumed template should be unlinked"
    _assert_close_tuple(_check_manifold(bpy.context.scene.objects["topper"])[1], (-0.5, -0.5, 1.0), 1e-4, "on")
    _assert_close_tuple(_check_manifold(bpy.context.scene.objects["al"])[2], (1.0, -0.5, 0.75), 1e-4, "align")
    _assert_close_tuple(_check_manifold(bpy.context.scene.objects["gp"])[1][0:1], (1.25,), 1e-4, "gap")
    _assert_close_tuple(_check_manifold(bpy.context.scene.objects["rt"])[3], (1.0, 2.0, 1.0), 1e-4, "rot")
    _assert_close_tuple(_check_manifold(bpy.context.scene.objects["sc"])[3], (2.0, 3.0, 4.0), 1e-4, "scale")
    _assert_close_tuple(_check_manifold(bpy.context.scene.objects["sc_u"])[3], (2.0, 2.0, 2.0), 1e-4, "scale_u")
    assert bpy.context.scene.objects["p_a"] is not None
    assert bpy.context.scene.objects["p_b"] is not None

    # Existing scene object lookup + unassigned expression keeps LHS name
    res2 = engine.eval("base - (box(0.5, 0.5, 2.0) | at(z=0.5))")
    assert res2["ok"] is True
    assert "base" in bpy.context.scene.objects
    assert res2["changed"] == ["base"]
    # Temporary unlinked meshes purged
    unlinked_meshes = [m.name for m in bpy.data.meshes if m.users == 0]
    assert not unlinked_meshes, f"Expected temp meshes purged, found: {unlinked_meshes}"


def _run_12_benchmark_tasks(engine) -> dict[str, dict]:
    from tasks import load_task
    from verify import verify_scene

    programs = {
        "arched_bridge": (
            "arch = cyl(1.1, 2.0, axis='y')\n"
            "bridge = (box(4.0, 1.2, 1.6) | at(z=0.8) - arch) | bevel(top_rim, 0.1, 2)"
        ),
        "beveled_enclosure": (
            "enclosure = box(2.4, 1.6, 1.0) | at(z=0.5) | bevel(vertical, 0.15, 3) | shell(0.15, open=top)"
        ),
        "chess_pawn": (
            "base = cyl(0.65, 0.20) | at(z0=0)\n"
            "skirt = cone(0.55, 0.28, 0.50) | at(z0=0.20)\n"
            "waist = cone(0.28, 0.20, 0.70) | at(z0=0.70)\n"
            "collar = cyl(0.36, 0.15) | at(z0=1.40)\n"
            "neck = cyl(0.20, 0.15) | at(z0=1.55)\n"
            "head = sphere(0.38) | at(z=2.02)\n"
            "pawn = base + skirt + waist + collar + neck + head"
        ),
        "flange_plate": (
            "plate = box(4.0, 2.0, 0.4)\n"
            "center_hole = cyl(0.5, 1.0)\n"
            "bolts = cyl(0.25, 1.0) | place([(1.4, 0.5), (-1.4, 0.5), (1.4, -0.5), (-1.4, -0.5)])\n"
            "flange = plate - center_hole - bolts"
        ),
        "hex_nut": (
            "nut = cyl(1.0, 0.8, segs=6) | bevel(outer_rim, 0.1, 1) - cyl(0.5, 1.2)"
        ),
        "l_bracket": (
            "base = box(2.0, 1.0, 0.4) | at(z0=-1.0)\n"
            "wall = box(0.4, 1.0, 2.0) | at(x0=-1.0, z0=-1.0)\n"
            "h1 = cyl(0.25, 1.0) | at(x=0.4, y=0.0, z=-0.8)\n"
            "h2 = cyl(0.25, 1.0, axis='x') | at(x=-0.8, y=0.0, z=0.4)\n"
            "bracket = base + wall - h1 - h2"
        ),
        "pedestal_bowl": (
            "bowl = revolve([\n"
            "    (0, 0), (0.55, 0), (0.55, 0.15), (0.22, 0.15), (0.22, 0.60),\n"
            "    (0.35, 0.60), (1.0, 1.30), (0.90, 1.30), (0.25, 0.70), (0, 0.70)\n"
            "])"
        ),
        "pipe_tee": (
            "outer = cyl(0.6, 4.0, axis='x') + (cyl(0.5, 2.6) | at(z=0.7))\n"
            "inner = cyl(0.4, 4.4, axis='x') + (cyl(0.32, 2.4) | at(z=1.2))\n"
            "tee = outer - inner"
        ),
        "slotted_block": (
            "blk = box(3.0, 2.0, 1.2)\n"
            "slot = box(3.4, 1.0, 0.6) | at(z=0.4)\n"
            "hole = cyl(0.25, 2.4, axis='y') | at(z=-0.2)\n"
            "res = blk - slot - hole"
        ),
        "stepped_shaft": (
            "s1 = cyl(0.9, 0.4) | at(z0=0.0)\n"
            "s2 = cyl(0.5, 1.2) | at(z0=0.4)\n"
            "s3 = cyl(0.75, 0.6) | at(z0=1.6)\n"
            "s4 = cyl(0.4, 1.0) | at(z0=2.2)\n"
            "s5 = cyl(0.25, 0.4) | at(z0=3.2)\n"
            "shaft = s1 + s2 + s3 + s4 + s5"
        ),
        "subdiv_mug": (
            "cup = cyl(0.6, 1.4) | at(z=0.7) | shell(0.12, open=top, floor=0.14)\n"
            "handle = tube([(0.52,0,0.35), (0.97,0,0.35), (0.97,0,1.05), (0.52,0,1.05)], 0.08, smooth=3)\n"
            "mug = cup + handle"
        ),
        "table_frame": (
            "top = box(2.4, 1.4, 0.12) | at(z=0.94)\n"
            "leg = box(0.12, 0.12, 0.88) | at(z=0.44)\n"
            "legs = leg | place(top.bottom.corners, inset=0.16)\n"
            "frame = top + legs"
        ),
    }

    results: dict[str, dict] = {}
    for task_id, code in programs.items():
        _clear_scene()
        eval_res = engine.eval(code)
        assert eval_res["ok"] is True
        task = load_task(task_id)
        v = verify_scene(task)
        results[task_id] = {
            "passed": v["passed"],
            "lines": eval_res["lines"],
            "warnings": eval_res["warnings"],
            "volume": v["volume"],
            "bbox_err": v["bbox_err"],
            "watertight": v["watertight"],
            "components": v["components"],
            "failed_probes": v["failed_probe_details"],
        }
        assert v["passed"], f"Task '{task_id}' failed verify.py: {json.dumps(v)}"
    return results


def _run_in_blender() -> None:
    from chisel.engine import Engine

    with tempfile.TemporaryDirectory(prefix="chisel-p23-") as tmp:
        engine = Engine(Path(tmp) / "out", allow_python=False)
        engine_py = Engine(Path(tmp) / "out_py", allow_python=True)

        _run_primitives_tests(engine)
        _run_ops_and_security_tests(engine, engine_py)
        _run_selector_and_placement_tests(engine)
        bench_results = _run_12_benchmark_tasks(engine)
        _clear_scene()

        print("CHISEL_PHASE2_3_PASS")
        print(json.dumps({"passed_tasks": len(bench_results), "results": bench_results}, indent=2))


def test_phase2_3_blender():
    if bpy is None:
        import pytest

        pytest.skip("Requires running inside Blender (--python)")
    _run_in_blender()


if __name__ == "__main__":
    if bpy is None:
        raise SystemExit("Run this script inside Blender: blender -b --factory-startup --python ...")
    _run_in_blender()
