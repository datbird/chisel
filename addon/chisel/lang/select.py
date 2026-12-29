"""Chisel geometry selectors for edges, faces, and axis directions."""

from __future__ import annotations

import math
from typing import Any

import bmesh
from mathutils import Vector

from .runtime import SelectorError, Shape, Vec3

AXIS_X = Vec3(1.0, 0.0, 0.0)
AXIS_Y = Vec3(0.0, 1.0, 0.0)
AXIS_Z = Vec3(0.0, 0.0, 1.0)


def _to_axis_vector(axis: Any) -> Vector:
    if isinstance(axis, str):
        key = axis.strip().lower()
        table = {
            "x": (1.0, 0.0, 0.0),
            "+x": (1.0, 0.0, 0.0),
            "-x": (-1.0, 0.0, 0.0),
            "y": (0.0, 1.0, 0.0),
            "+y": (0.0, 1.0, 0.0),
            "-y": (0.0, -1.0, 0.0),
            "z": (0.0, 0.0, 1.0),
            "+z": (0.0, 0.0, 1.0),
            "-z": (0.0, 0.0, -1.0),
        }
        if key not in table:
            raise ValueError(f"invalid axis '{axis}'; expected x, y, or z")
        return Vector(table[key])
    if isinstance(axis, (tuple, list)) and len(axis) == 3:
        vec = Vector((float(axis[0]), float(axis[1]), float(axis[2])))
        if vec.length < 1e-9:
            raise ValueError("axis/normal vector cannot be zero")
        return vec.normalized()
    raise ValueError(f"invalid axis/normal '{axis}'")


class Selector:
    """Declarative geometry selector resolved against a BMesh."""

    def __init__(self, kind: str, **params: Any):
        self.kind = kind
        self.params = params

    def __add__(self, other: Any) -> "Selector":
        if isinstance(other, Selector):
            return Selector("union", items=(self, other))
        return NotImplemented

    def describe(self) -> str:
        if self.kind == "union":
            return " + ".join(item.describe() for item in self.params["items"])
        if not self.params:
            return self.kind
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items() if v is not None)
        return f"{self.kind}({args})"


def faces(normal: Any = None, z: float | None = None) -> Selector:
    """Select faces by normal direction and/or Z height."""
    return Selector("faces", normal=normal, z=z)


def edges(
    longest: int | None = None,
    shortest: int | None = None,
    axis: Any = None,
    z: float | None = None,
) -> Selector:
    """Select edges by axis, Z height, or top-N longest/shortest length."""
    return Selector("edges", longest=longest, shortest=shortest, axis=axis, z=z)


SEL_VERTICAL = Selector("vertical")
SEL_HORIZONTAL = Selector("horizontal")
SEL_TOP = Selector("top")
SEL_BOTTOM = Selector("bottom")
SEL_SIDES = Selector("sides")
SEL_TOP_RIM = Selector("top_rim")
SEL_BOTTOM_RIM = Selector("bottom_rim")
SEL_OUTER_RIM = Selector("outer_rim")
SEL_CORNERS = Selector("corners")
SEL_ALL = Selector("all")


def _coerce_selector(sel: Any) -> Selector:
    if isinstance(sel, Selector):
        return sel
    if sel in (edges, faces) or getattr(sel, "name", None) in ("edges", "faces"):
        return SEL_ALL
    if isinstance(sel, str):
        tokens = {
            "vertical": SEL_VERTICAL,
            "horizontal": SEL_HORIZONTAL,
            "top": SEL_TOP,
            "bottom": SEL_BOTTOM,
            "sides": SEL_SIDES,
            "top_rim": SEL_TOP_RIM,
            "bottom_rim": SEL_BOTTOM_RIM,
            "outer_rim": SEL_OUTER_RIM,
            "corners": SEL_CORNERS,
            "all": SEL_ALL,
            "edges": SEL_ALL,
            "faces": SEL_ALL,
        }
        if sel in tokens:
            return tokens[sel]
    if isinstance(sel, (list, tuple)) and sel:
        items = tuple(_coerce_selector(item) for item in sel)
        return Selector("union", items=items)
    raise SelectorError(f"invalid selector {sel!r}")


def _shape_summary(bm: bmesh.types.BMesh, shape: Shape | None) -> str:
    name = shape.name if shape is not None else "<mesh>"
    if bm.verts:
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        dims = (
            round(max(xs) - min(xs), 4),
            round(max(ys) - min(ys), 4),
            round(max(zs) - min(zs), 4),
        )
    else:
        dims = (0.0, 0.0, 0.0)
    return (
        f"'{name}' ({len(bm.verts)} verts, {len(bm.edges)} edges, "
        f"{len(bm.faces)} faces, dims={dims})"
    )


def _edge_dir(edge: bmesh.types.BMEdge) -> Vector | None:
    vec = edge.verts[1].co - edge.verts[0].co
    length = vec.length
    if length <= 1e-8:
        return None
    return vec / length


def _is_top_rim_edge(edge: bmesh.types.BMEdge, max_z: float, tol: float = 1e-4) -> bool:
    if not all(abs(v.co.z - max_z) <= tol for v in edge.verts):
        return False
    if edge.is_boundary:
        return True
    if len(edge.link_faces) == 2:
        z0 = edge.link_faces[0].normal.z
        z1 = edge.link_faces[1].normal.z
        return (z0 > 0.7 and z1 <= 0.7) or (z1 > 0.7 and z0 <= 0.7)
    return False


def _is_bottom_rim_edge(edge: bmesh.types.BMEdge, min_z: float, tol: float = 1e-4) -> bool:
    if not all(abs(v.co.z - min_z) <= tol for v in edge.verts):
        return False
    if edge.is_boundary:
        return True
    if len(edge.link_faces) == 2:
        z0 = edge.link_faces[0].normal.z
        z1 = edge.link_faces[1].normal.z
        return (z0 < -0.7 and z1 >= -0.7) or (z1 < -0.7 and z0 >= -0.7)
    return False


def _select_edges_raw(bm: bmesh.types.BMesh, sel: Selector) -> list[bmesh.types.BMEdge]:
    bm.normal_update()
    if not bm.verts or not bm.edges:
        return []
    zs = [v.co.z for v in bm.verts]
    min_z = min(zs)
    max_z = max(zs)

    kind = sel.kind
    if kind == "union":
        seen: set[int] = set()
        out: list[bmesh.types.BMEdge] = []
        for sub in sel.params["items"]:
            for e in _select_edges_raw(bm, sub):
                eid = id(e)
                if eid not in seen:
                    seen.add(eid)
                    out.append(e)
        return out

    if kind == "vertical":
        return [e for e in bm.edges if (d := _edge_dir(e)) is not None and abs(d.z) > 0.9]

    if kind == "horizontal":
        return [e for e in bm.edges if (d := _edge_dir(e)) is not None and abs(d.z) < 0.1]

    if kind in ("top_rim", "top"):
        return [e for e in bm.edges if _is_top_rim_edge(e, max_z)]

    if kind in ("bottom_rim", "bottom"):
        return [e for e in bm.edges if _is_bottom_rim_edge(e, min_z)]

    if kind == "outer_rim":
        return [
            e
            for e in bm.edges
            if _is_top_rim_edge(e, max_z) or _is_bottom_rim_edge(e, min_z)
        ]

    if kind == "sides":
        return [e for e in bm.edges if (d := _edge_dir(e)) is not None and abs(d.z) > 0.1]

    if kind == "corners":
        sharp = math.radians(45.0)
        return [
            e
            for e in bm.edges
            if e.is_boundary or (len(e.link_faces) == 2 and e.calc_face_angle(0.0) > sharp)
        ]

    if kind == "all":
        return list(bm.edges)

    if kind == "edges":
        candidates = list(bm.edges)
        axis = sel.params.get("axis")
        if axis is not None:
            axis_vec = _to_axis_vector(axis)
            candidates = [
                e
                for e in candidates
                if (d := _edge_dir(e)) is not None and abs(d.dot(axis_vec)) >= 0.99
            ]
        z_val = sel.params.get("z")
        if z_val is not None:
            zf = float(z_val)
            candidates = [
                e for e in candidates if all(abs(v.co.z - zf) <= 1e-4 for v in e.verts)
            ]
        longest = sel.params.get("longest")
        if longest is not None:
            n = int(longest)
            if n <= 0:
                return []
            candidates.sort(key=lambda e: e.calc_length(), reverse=True)
            candidates = candidates[:n]
        shortest = sel.params.get("shortest")
        if shortest is not None:
            n = int(shortest)
            if n <= 0:
                return []
            candidates.sort(key=lambda e: e.calc_length())
            candidates = candidates[:n]
        return candidates

    raise SelectorError(f"selector '{sel.describe()}' cannot be used to select edges")


def _select_faces_raw(bm: bmesh.types.BMesh, sel: Selector) -> list[bmesh.types.BMFace]:
    bm.normal_update()
    if not bm.faces:
        return []

    kind = sel.kind
    if kind == "union":
        seen: set[int] = set()
        out: list[bmesh.types.BMFace] = []
        for sub in sel.params["items"]:
            for f in _select_faces_raw(bm, sub):
                fid = id(f)
                if fid not in seen:
                    seen.add(fid)
                    out.append(f)
        return out

    if kind == "top":
        up = [f for f in bm.faces if f.normal.z > 0.7]
        if not up:
            return []
        top_z = max(f.calc_center_median().z for f in up)
        return [f for f in up if abs(f.calc_center_median().z - top_z) <= 1e-4]

    if kind == "bottom":
        down = [f for f in bm.faces if f.normal.z < -0.7]
        if not down:
            return []
        bot_z = min(f.calc_center_median().z for f in down)
        return [f for f in down if abs(f.calc_center_median().z - bot_z) <= 1e-4]

    if kind == "sides":
        return [f for f in bm.faces if abs(f.normal.z) < 0.7]

    if kind == "vertical":
        return [f for f in bm.faces if abs(f.normal.z) < 0.1]

    if kind == "horizontal":
        return [f for f in bm.faces if abs(f.normal.z) > 0.9]

    if kind == "all":
        return list(bm.faces)

    if kind == "faces":
        candidates = list(bm.faces)
        normal = sel.params.get("normal")
        if normal is not None:
            target = _to_axis_vector(normal)
            candidates = [f for f in candidates if f.normal.dot(target) >= 0.9]
        z_val = sel.params.get("z")
        if z_val is not None:
            zf = float(z_val)
            candidates = [
                f for f in candidates if abs(f.calc_center_median().z - zf) <= 1e-3
            ]
        return candidates

    raise SelectorError(f"selector '{sel.describe()}' cannot be used to select faces")


def resolve_edges(
    bm: bmesh.types.BMesh,
    sel: Any,
    shape: Shape | None = None,
) -> list[bmesh.types.BMEdge]:
    """Resolve an edge selector on bm, raising SelectorError if zero edges match."""
    selector = _coerce_selector(sel)
    matched = _select_edges_raw(bm, selector)
    if not matched:
        raise SelectorError(
            f"selector '{selector.describe()}' matched 0 edges on {_shape_summary(bm, shape)}"
        )
    return matched


def resolve_faces(
    bm: bmesh.types.BMesh,
    sel: Any,
    shape: Shape | None = None,
) -> list[bmesh.types.BMFace]:
    """Resolve a face selector on bm, raising SelectorError if zero faces match."""
    selector = _coerce_selector(sel)
    matched = _select_faces_raw(bm, selector)
    if not matched:
        raise SelectorError(
            f"selector '{selector.describe()}' matched 0 faces on {_shape_summary(bm, shape)}"
        )
    return matched
