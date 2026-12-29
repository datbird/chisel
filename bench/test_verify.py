"""Self-test suite for bench/verify.py, executed inside Blender."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from tasks import load_all_tasks, load_task  # noqa: E402
from verify import verify_file, verify_scene  # noqa: E402


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_box_object(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = v.co.x * size[0] + center[0]
        v.co.y = v.co.y * size[1] + center[1]
        v.co.z = v.co.z * size[2] + center[2]
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def make_cylinder_object(
    name: str,
    radius: float,
    depth: float,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = 32,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    for v in bm.verts:
        v.co.x += center[0]
        v.co.y += center[1]
        v.co.z += center[2]
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def add_boolean_modifier(
    target: bpy.types.Object,
    cutter: bpy.types.Object,
    operation: str,
) -> None:
    mod = target.modifiers.new(name=f"Bool_{cutter.name}", type="BOOLEAN")
    mod.operation = operation
    mod.object = cutter
    solver_items = {item.identifier for item in mod.bl_rna.properties["solver"].enum_items}
    if "EXACT" in solver_items:
        mod.solver = "EXACT"
    elif "MANIFOLD" in solver_items:
        mod.solver = "MANIFOLD"


def apply_and_remove_cutters(
    target: bpy.types.Object,
    cutters: list[bpy.types.Object],
) -> None:
    bpy.context.view_layer.objects.active = target
    for mod in list(target.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    for cutter in cutters:
        bpy.data.objects.remove(cutter, do_unlink=True)


def build_valid_flange_plate() -> bpy.types.Object:
    plate = make_box_object("FlangePlate", (4.0, 2.0, 0.4), (0.0, 0.0, 0.0))
    holes = [
        ("CenterHole", 0.5, (0.0, 0.0, 0.0), 32),
        ("Bolt1", 0.25, (1.4, 0.5, 0.0), 24),
        ("Bolt2", 0.25, (-1.4, 0.5, 0.0), 24),
        ("Bolt3", 0.25, (1.4, -0.5, 0.0), 24),
        ("Bolt4", 0.25, (-1.4, -0.5, 0.0), 24),
    ]
    cutters = []
    for name, radius, center, segs in holes:
        cyl = make_cylinder_object(name, radius, 1.0, center, segments=segs)
        add_boolean_modifier(plate, cyl, "DIFFERENCE")
        cutters.append(cyl)
    apply_and_remove_cutters(plate, cutters)
    return plate


def build_non_manifold_box() -> bpy.types.Object:
    mesh = bpy.data.meshes.new("NonManifoldBox")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= 4.0
        v.co.y *= 2.0
        v.co.z *= 0.4
    bm.faces.ensure_lookup_table()
    # Remove top face to create boundary edges, then add an internal fin sharing an edge.
    top_face = max(bm.faces, key=lambda f: f.calc_center_median().z)
    bm.faces.remove(top_face)
    bm.verts.ensure_lookup_table()
    bottom_verts = sorted(bm.verts, key=lambda v: v.co.z)[:2]
    top_vert = max(bm.verts, key=lambda v: v.co.z)
    bm.faces.new((bottom_verts[0], bottom_verts[1], top_vert))
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("NonManifoldBox", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_valid_table_frame() -> bpy.types.Object:
    top = make_box_object("TableTop", (2.4, 1.4, 0.12), (0.0, 0.0, 0.94))
    legs = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            # Slight Z overlap into tabletop ensures a clean manifold boolean union.
            leg = make_box_object(
                f"Leg_{int(sx)}_{int(sy)}",
                (0.12, 0.12, 0.90),
                (sx * 1.04, sy * 0.54, 0.45),
            )
            add_boolean_modifier(top, leg, "UNION")
            legs.append(leg)
    apply_and_remove_cutters(top, legs)
    return top


def run_tests() -> None:
    all_tasks = load_all_tasks()
    assert len(all_tasks) == 12, f"Expected 12 tasks, found {len(all_tasks)}"
    print(f"Task loader check passed: {len(all_tasks)} tasks loaded.")

    flange_task = load_task("flange_plate")
    table_task = load_task("table_frame")

    # 1. Valid flange_plate
    clear_scene()
    build_valid_flange_plate()
    res_flange = verify_scene(flange_task)
    print("CASE 1 (valid flange_plate):", json.dumps(res_flange))
    assert res_flange["passed"] is True, f"Expected pass: {res_flange}"
    assert res_flange["watertight"] is True
    assert res_flange["components"] == 1
    assert res_flange["solid_probes_failed"] == 0
    assert res_flange["void_probes_failed"] == 0

    # 2. Undrilled solid box (should fail void probes and volume)
    clear_scene()
    make_box_object("UndrilledBox", (4.0, 2.0, 0.4), (0.0, 0.0, 0.0))
    res_undrilled = verify_scene(flange_task)
    print("CASE 2 (undrilled box vs flange_plate):", json.dumps(res_undrilled))
    assert res_undrilled["passed"] is False, f"Expected fail: {res_undrilled}"
    assert res_undrilled["watertight"] is True
    assert res_undrilled["void_probes_failed"] == len(flange_task["void_probes"])
    assert res_undrilled["volume"] > flange_task["volume_range"][1]

    # 3. Non-manifold mesh (should fail watertight)
    clear_scene()
    build_non_manifold_box()
    res_nm = verify_scene(flange_task)
    print("CASE 3 (non-manifold vs flange_plate):", json.dumps(res_nm))
    assert res_nm["passed"] is False, f"Expected fail: {res_nm}"
    assert res_nm["watertight"] is False
    assert res_nm["boundary_edges"] > 0 or res_nm["non_manifold_edges"] > 0

    # 4. Valid table_frame
    clear_scene()
    build_valid_table_frame()
    res_table = verify_scene(table_task)
    print("CASE 4 (valid table_frame):", json.dumps(res_table))
    assert res_table["passed"] is True, f"Expected pass: {res_table}"
    assert res_table["watertight"] is True
    assert res_table["components"] == 1
    assert res_table["solid_probes_failed"] == 0
    assert res_table["void_probes_failed"] == 0

    # 5. File load round-trip (.blend, .glb, .obj, .stl) via verify_file
    clear_scene()
    build_valid_flange_plate()
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "flange.blend"
        glb_path = Path(tmpdir) / "flange.glb"
        obj_path = Path(tmpdir) / "flange.obj"
        stl_path = Path(tmpdir) / "flange.stl"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB")
        bpy.ops.wm.obj_export(filepath=str(obj_path))
        bpy.ops.wm.stl_export(filepath=str(stl_path))

        for label, fpath in (
            (".blend", blend_path),
            (".glb", glb_path),
            (".obj", obj_path),
            (".stl", stl_path),
        ):
            res_file = verify_file("flange_plate", str(fpath))
            print(f"CASE 5 ({label} round-trip):", json.dumps(res_file))
            assert res_file["passed"] is True, f"Expected {label} pass: {res_file}"

        # 6. CLI subprocess invocation of verify.py with --out and --strict
        out_path = Path(tmpdir) / "cli_out.json"
        proc = subprocess.run(
            [
                bpy.app.binary_path,
                "--background",
                "--factory-startup",
                "--python",
                str(BENCH_DIR / "verify.py"),
                "--",
                "--task",
                "flange_plate",
                "--input",
                str(blend_path),
                "--out",
                str(out_path),
                "--strict",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "CHISEL_VERIFY_JSON_START" in proc.stdout
        assert "CHISEL_VERIFY_JSON_END" in proc.stdout
        cli_data = json.loads(out_path.read_text(encoding="utf-8"))
        print("CASE 6 (CLI --out --strict):", json.dumps(cli_data))
        assert cli_data["passed"] is True

    print("ALL VERIFIER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
