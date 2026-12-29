"""Blender-native mesh verifier for Chisel Phase 0 benchmark tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from tasks import load_task  # noqa: E402

# Five prime-ratio non-axis-aligned ray directions spanning distinct octants.
RAY_DIRECTIONS = (
    Vector((3.0, 5.0, 7.0)).normalized(),
    Vector((-7.0, 11.0, 13.0)).normalized(),
    Vector((13.0, -17.0, 19.0)).normalized(),
    Vector((-19.0, -23.0, 29.0)).normalized(),
    Vector((29.0, 31.0, -37.0)).normalized(),
)


def load_input_file(input_path: str) -> None:
    """Load a .blend file or import a mesh file into a clean empty scene."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ext = path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
        return

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=True)
        # glTF splits vertices across sharp-normal / UV seams; weld float32-coincident verts.
        for obj in bpy.context.scene.objects:
            if obj.type == "MESH" and obj.data is not None:
                bm = bmesh.new()
                try:
                    bm.from_mesh(obj.data)
                    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
                    bm.to_mesh(obj.data)
                finally:
                    bm.free()
                obj.data.update()
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(path))
        else:
            bpy.ops.import_mesh.stl(filepath=str(path))
    else:
        raise ValueError(f"Unsupported input format '{ext}' for {input_path}")


def collect_scene_bmesh() -> tuple[bmesh.types.BMesh, int]:
    """Evaluate all visible MESH objects with modifiers and world transforms into one BMesh."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    combined = bmesh.new()
    mesh_count = 0

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not obj.visible_get():
            continue
        mesh_count += 1
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        if eval_mesh is None:
            continue
        try:
            if len(eval_mesh.vertices) == 0 and len(eval_mesh.polygons) == 0:
                continue
            tmp_bm = bmesh.new()
            try:
                tmp_bm.from_mesh(eval_mesh)
                bmesh.ops.transform(
                    tmp_bm,
                    matrix=eval_obj.matrix_world,
                    verts=tmp_bm.verts,
                )
                if eval_obj.matrix_world.determinant() < 0:
                    bmesh.ops.reverse_faces(tmp_bm, faces=tmp_bm.faces)
                tmp_mesh = bpy.data.meshes.new("_chisel_verify_tmp")
                try:
                    tmp_bm.to_mesh(tmp_mesh)
                    combined.from_mesh(tmp_mesh)
                finally:
                    bpy.data.meshes.remove(tmp_mesh)
            finally:
                tmp_bm.free()
        finally:
            eval_obj.to_mesh_clear()

    return combined, mesh_count


def count_components(bm: bmesh.types.BMesh) -> int:
    """Count connected face components via BFS over shared vertices/edges."""
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    if not bm.faces:
        return 0

    visited = [False] * len(bm.faces)
    components = 0
    for idx, face in enumerate(bm.faces):
        if visited[idx]:
            continue
        components += 1
        stack = [face]
        visited[idx] = True
        while stack:
            cur = stack.pop()
            for vert in cur.verts:
                for neighbor in vert.link_faces:
                    nidx = neighbor.index
                    if not visited[nidx]:
                        visited[nidx] = True
                        stack.append(neighbor)
    return components


def count_ray_hits(
    bvh: BVHTree,
    origin: Vector,
    direction: Vector,
    eps: float = 1e-4,
    max_hits: int = 256,
) -> int:
    """Count ray-mesh intersections along a half-line."""
    hits = 0
    cursor = origin.copy()
    for _ in range(max_hits):
        loc, _norm, _idx, _dist = bvh.ray_cast(cursor, direction)
        if loc is None:
            break
        hits += 1
        cursor = loc + direction * eps
    return hits


def is_point_inside(bvh: BVHTree, point: list[float]) -> tuple[bool, int]:
    """Check inside/outside using 5-ray parity majority vote."""
    origin = Vector(point)
    inside_votes = 0
    for direction in RAY_DIRECTIONS:
        if count_ray_hits(bvh, origin, direction) % 2 == 1:
            inside_votes += 1
    return (inside_votes >= 3, inside_votes)


def verify_scene(task: dict[str, Any]) -> dict[str, Any]:
    """Verify the current Blender scene against a Chisel benchmark task spec."""
    bm, mesh_count = collect_scene_bmesh()
    try:
        verts = len(bm.verts)
        faces = len(bm.faces)
        nan_verts = sum(
            1 for v in bm.verts if not all(math.isfinite(coord) for coord in v.co)
        )

        boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
        non_manifold_edges = sum(
            1 for e in bm.edges if not e.is_manifold and not e.is_boundary
        )
        non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)

        watertight = (
            faces > 0
            and nan_verts == 0
            and non_manifold_edges == 0
            and boundary_edges == 0
            and non_manifold_verts == 0
        )

        components = count_components(bm)

        exp_min, exp_max = task["expected_bbox"]
        diag = math.sqrt(sum((exp_max[i] - exp_min[i]) ** 2 for i in range(3)))
        bbox_tol = max(0.08, 0.03 * diag)

        if verts > 0 and nan_verts == 0:
            xs = [v.co.x for v in bm.verts]
            ys = [v.co.y for v in bm.verts]
            zs = [v.co.z for v in bm.verts]
            bbox_min = [min(xs), min(ys), min(zs)]
            bbox_max = [max(xs), max(ys), max(zs)]
            bbox_err = max(
                max(abs(bbox_min[i] - exp_min[i]), abs(bbox_max[i] - exp_max[i]))
                for i in range(3)
            )
        else:
            bbox_min = None
            bbox_max = None
            bbox_err = None

        if faces > 0 and nan_verts == 0:
            volume = abs(bm.calc_volume(signed=True))
            bvh = BVHTree.FromBMesh(bm)
        else:
            volume = 0.0
            bvh = None

        solid_probes = task["solid_probes"]
        void_probes = task["void_probes"]
        solid_passed = 0
        solid_failed = 0
        void_passed = 0
        void_failed = 0
        failed_probe_details: list[dict[str, Any]] = []

        if bvh is None:
            solid_failed = len(solid_probes)
            void_passed = len(void_probes)
            for pt in solid_probes:
                failed_probe_details.append(
                    {"kind": "solid", "point": pt, "inside_votes": 0}
                )
        else:
            for pt in solid_probes:
                inside, votes = is_point_inside(bvh, pt)
                if inside:
                    solid_passed += 1
                else:
                    solid_failed += 1
                    failed_probe_details.append(
                        {"kind": "solid", "point": pt, "inside_votes": votes}
                    )
            for pt in void_probes:
                inside, votes = is_point_inside(bvh, pt)
                if not inside:
                    void_passed += 1
                else:
                    void_failed += 1
                    failed_probe_details.append(
                        {"kind": "void", "point": pt, "inside_votes": votes}
                    )

        vol_min, vol_max = task["volume_range"]
        bbox_ok = bbox_err is not None and bbox_err <= bbox_tol
        volume_ok = vol_min <= volume <= vol_max
        components_ok = (
            components == 1
            if task.get("require_single_component", True)
            else components >= 1
        )
        watertight_ok = (
            watertight if task.get("require_watertight", True) else True
        )
        probes_ok = solid_failed == 0 and void_failed == 0

        passed = (
            mesh_count >= 1
            and faces > 0
            and watertight_ok
            and components_ok
            and bbox_ok
            and volume_ok
            and probes_ok
        )

        return {
            "task_id": task["id"],
            "passed": passed,
            "mesh_count": mesh_count,
            "verts": verts,
            "faces": faces,
            "nan_verts": nan_verts,
            "non_manifold_edges": non_manifold_edges,
            "boundary_edges": boundary_edges,
            "non_manifold_verts": non_manifold_verts,
            "watertight": watertight,
            "components": components,
            "bbox_min": [round(x, 6) for x in bbox_min] if bbox_min is not None else None,
            "bbox_max": [round(x, 6) for x in bbox_max] if bbox_max is not None else None,
            "bbox_err": round(bbox_err, 6) if bbox_err is not None else None,
            "bbox_tol": round(bbox_tol, 6),
            "volume": round(volume, 6),
            "volume_range": [vol_min, vol_max],
            "solid_probes_passed": solid_passed,
            "solid_probes_failed": solid_failed,
            "void_probes_passed": void_passed,
            "void_probes_failed": void_failed,
            "failed_probe_details": failed_probe_details,
        }
    finally:
        bm.free()


def verify_file(task_id: str, input_path: str) -> dict[str, Any]:
    """Load task and input file into Blender and return verification result dict."""
    task = load_task(task_id)
    load_input_file(input_path)
    result = verify_scene(task)
    result["input"] = str(input_path)
    return result


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI args after Blender's '--' separator."""
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Chisel Phase 0 mesh verifier")
    parser.add_argument("--task", required=True, help="Task ID in bench/tasks/")
    parser.add_argument(
        "--input",
        required=True,
        help="Input .blend, .glb, .gltf, .obj, or .stl file",
    )
    parser.add_argument("--out", help="Optional path to write JSON result")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if verification fails",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args(sys.argv)
    result = verify_file(args.task, args.input)
    payload = json.dumps(result, indent=2, allow_nan=False)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")

    print("CHISEL_VERIFY_JSON_START")
    print(payload)
    print("CHISEL_VERIFY_JSON_END")

    if args.strict and not result["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
