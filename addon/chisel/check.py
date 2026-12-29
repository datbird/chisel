"""Geometry verification and pairwise mesh overlap detection for Chisel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


@dataclass(frozen=True)
class ObjectCheck:
    name: str
    btype: str
    dims: tuple[float, float, float]
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    tris: int
    manifold: bool
    manifold_reason: str
    volume: float
    components: int


def _count_components(bm: bmesh.types.BMesh) -> int:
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


def check_object(
    obj: bpy.types.Object,
    depsgraph: Any,
    btype: str = "solid",
) -> ObjectCheck:
    """Evaluate a Blender object via depsgraph and return geometry/manifold metrics."""
    if obj.type != "MESH":
        return ObjectCheck(
            name=obj.name,
            btype="object" if btype == "solid" else btype,
            dims=(0.0, 0.0, 0.0),
            bbox_min=(0.0, 0.0, 0.0),
            bbox_max=(0.0, 0.0, 0.0),
            tris=0,
            manifold=True,
            manifold_reason="",
            volume=0.0,
            components=0,
        )

    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    if eval_mesh is None:
        return ObjectCheck(
            name=obj.name,
            btype=btype,
            dims=(0.0, 0.0, 0.0),
            bbox_min=(0.0, 0.0, 0.0),
            bbox_max=(0.0, 0.0, 0.0),
            tris=0,
            manifold=False,
            manifold_reason="evaluated mesh is None",
            volume=0.0,
            components=0,
        )

    bm = bmesh.new()
    try:
        bm.from_mesh(eval_mesh)
        bmesh.ops.transform(bm, matrix=eval_obj.matrix_world, verts=bm.verts)
        if eval_obj.matrix_world.determinant() < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)

        nan_verts = sum(
            1 for v in bm.verts if not all(math.isfinite(coord) for coord in v.co)
        )
        faces_count = len(bm.faces)
        tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)

        if len(bm.verts) > 0 and nan_verts == 0:
            xs = [v.co.x for v in bm.verts]
            ys = [v.co.y for v in bm.verts]
            zs = [v.co.z for v in bm.verts]
            bbox_min = (min(xs), min(ys), min(zs))
            bbox_max = (max(xs), max(ys), max(zs))
            dims = (
                bbox_max[0] - bbox_min[0],
                bbox_max[1] - bbox_min[1],
                bbox_max[2] - bbox_min[2],
            )
        else:
            bbox_min = (0.0, 0.0, 0.0)
            bbox_max = (0.0, 0.0, 0.0)
            dims = (0.0, 0.0, 0.0)

        boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
        non_manifold_edges = sum(
            1 for e in bm.edges if not e.is_manifold and not e.is_boundary
        )
        non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)

        if faces_count == 0:
            manifold = False
            manifold_reason = "empty mesh (0 faces)"
        elif nan_verts > 0:
            manifold = False
            manifold_reason = f"{nan_verts} non-finite vertex/vertices"
        elif non_manifold_edges > 0:
            manifold = False
            manifold_reason = f"{non_manifold_edges} non-manifold edge(s)"
        elif boundary_edges > 0:
            manifold = False
            manifold_reason = f"{boundary_edges} boundary edge(s)"
        elif non_manifold_verts > 0:
            manifold = False
            manifold_reason = f"{non_manifold_verts} non-manifold vertex/vertices"
        else:
            manifold = True
            manifold_reason = ""

        volume = (
            abs(bm.calc_volume(signed=True))
            if faces_count > 0 and nan_verts == 0
            else 0.0
        )
        components = _count_components(bm)

        return ObjectCheck(
            name=obj.name,
            btype=btype,
            dims=dims,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            tris=tris,
            manifold=manifold,
            manifold_reason=manifold_reason,
            volume=volume,
            components=components,
        )
    finally:
        bm.free()
        eval_obj.to_mesh_clear()


_RAY_DIR = Vector((0.2371, 0.5193, 0.8209)).normalized()


def _point_inside_bvh(pt: Vector, bvh: BVHTree) -> bool:
    origin = pt.copy()
    hits = 0
    for _ in range(64):
        loc, _, _, _ = bvh.ray_cast(origin, _RAY_DIR)
        if loc is None:
            break
        hits += 1
        origin = loc + _RAY_DIR * 1e-5
    return (hits % 2) == 1


def _face_crosses_plane(
    face: bmesh.types.BMFace,
    plane_pt: Vector,
    plane_nrm: Vector,
    eps: float,
) -> bool:
    min_d = math.inf
    max_d = -math.inf
    for v in face.verts:
        d = (v.co - plane_pt).dot(plane_nrm)
        if d < min_d:
            min_d = d
        if d > max_d:
            max_d = d
    return min_d < -eps and max_d > eps


def _build_world_bmesh_bvh(
    obj: bpy.types.Object,
    depsgraph: Any,
) -> tuple[bmesh.types.BMesh, BVHTree] | None:
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    if eval_mesh is None:
        return None
    bm = bmesh.new()
    try:
        bm.from_mesh(eval_mesh)
        bmesh.ops.transform(bm, matrix=eval_obj.matrix_world, verts=bm.verts)
        if eval_obj.matrix_world.determinant() < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.normal_update()
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        if len(bm.faces) == 0:
            bm.free()
            return None
        bvh = BVHTree.FromBMesh(bm)
        return bm, bvh
    except Exception:
        bm.free()
        raise
    finally:
        eval_obj.to_mesh_clear()


def _meshes_truly_overlap(
    chk_a: ObjectCheck,
    bm_a: bmesh.types.BMesh,
    bvh_a: BVHTree,
    chk_b: ObjectCheck,
    bm_b: bmesh.types.BMesh,
    bvh_b: BVHTree,
    eps: float,
) -> bool:
    """Confirm actual volumetric penetration, ignoring concave cavities and flush contact."""
    pairs = bvh_a.overlap(bvh_b)
    if pairs:
        faces_a = bm_a.faces
        faces_b = bm_b.faces
        for idx_a, idx_b in pairs:
            fa = faces_a[idx_a]
            fb = faces_b[idx_b]
            na = fa.normal
            nb = fb.normal
            if nb.length > 1e-8 and _face_crosses_plane(fa, fb.verts[0].co, nb, eps):
                return True
            if na.length > 1e-8 and _face_crosses_plane(fb, fa.verts[0].co, na, eps):
                return True
        # Touching/coplanar faces without plane crossing: check if one solid's interior
        # penetrates the other (catches identical/coincident overlapping solids while
        # ignoring a mug resting flush inside a recessed coaster rim).
        step = max(eps * 2.0, 2e-4)
        if chk_b.manifold and chk_b.btype != "sheet":
            for idx_a, _ in pairs[:16]:
                fa = faces_a[idx_a]
                if fa.normal.length > 1e-8:
                    probe = fa.calc_center_median() - fa.normal * step
                    if _point_inside_bvh(probe, bvh_b):
                        return True
        if chk_a.manifold and chk_a.btype != "sheet":
            for _, idx_b in pairs[:16]:
                fb = faces_b[idx_b]
                if fb.normal.length > 1e-8:
                    probe = fb.calc_center_median() - fb.normal * step
                    if _point_inside_bvh(probe, bvh_a):
                        return True
        return False

    # No surface intersection: check strict solid containment (small solid inside solid).
    if chk_b.manifold and chk_b.btype != "sheet" and len(bm_a.verts) > 0:
        if _point_inside_bvh(bm_a.verts[0].co, bvh_b):
            return True
    if chk_a.manifold and chk_a.btype != "sheet" and len(bm_b.verts) > 0:
        if _point_inside_bvh(bm_b.verts[0].co, bvh_a):
            return True
    return False


def find_overlaps(
    checks: list[ObjectCheck],
    eps: float = 1e-4,
    *,
    objs_by_name: dict[str, bpy.types.Object] | None = None,
    depsgraph: Any = None,
) -> list[tuple[str, str]]:
    """Return pairs of objects whose meshes overlap beyond eps (AABB + optional BVH confirm)."""
    candidates: list[tuple[ObjectCheck, ObjectCheck]] = []
    for i in range(len(checks)):
        a = checks[i]
        if a.tris == 0:
            continue
        for j in range(i + 1, len(checks)):
            b = checks[j]
            if b.tris == 0:
                continue
            if all(
                a.bbox_min[k] + eps < b.bbox_max[k]
                and b.bbox_min[k] + eps < a.bbox_max[k]
                for k in range(3)
            ):
                candidates.append((a, b))

    if not candidates or objs_by_name is None or depsgraph is None:
        return [(a.name, b.name) for a, b in candidates]

    cache: dict[str, tuple[bmesh.types.BMesh, BVHTree] | None] = {}
    overlaps: list[tuple[str, str]] = []
    try:
        for a, b in candidates:
            obj_a = objs_by_name.get(a.name)
            obj_b = objs_by_name.get(b.name)
            if obj_a is None or obj_b is None:
                overlaps.append((a.name, b.name))
                continue
            if a.name not in cache:
                cache[a.name] = _build_world_bmesh_bvh(obj_a, depsgraph)
            if b.name not in cache:
                cache[b.name] = _build_world_bmesh_bvh(obj_b, depsgraph)
            entry_a = cache[a.name]
            entry_b = cache[b.name]
            if entry_a is None or entry_b is None:
                continue
            bm_a, bvh_a = entry_a
            bm_b, bvh_b = entry_b
            if _meshes_truly_overlap(a, bm_a, bvh_a, b, bm_b, bvh_b, eps):
                overlaps.append((a.name, b.name))
        return overlaps
    finally:
        for entry in cache.values():
            if entry is not None:
                entry[0].free()
