"""Many small parts as one object: join without cutting, scatter copies over a surface, and grow plants."""

from __future__ import annotations

import math
import random
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..lang.runtime import BatchContext, GeometryError, Shape
from . import require_flag

MAX_FACES = 400_000


def _mesh_object(ctx: BatchContext, label: str, verts: list[Any], faces: list[Any], idx: list[int],
                 mats: list[Any], smooth: bool = False) -> Shape:
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(verts, [], faces)
    for m in mats:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", idx)
    mesh.polygons.foreach_set("use_smooth", [smooth] * len(faces))
    mesh.update()
    obj = bpy.data.objects.new(ctx.next_name(label), mesh)
    ctx.target_collection().objects.link(obj)
    ctx.temp_meshes.add(mesh)
    return Shape(obj, btype="solid", ctx=ctx)


def _parts(shapes: tuple[Any, ...]) -> list[Shape]:
    flat: list[Any] = []
    for s in shapes:
        flat += s if isinstance(s, (list, tuple)) else [s]
    if any(not isinstance(s, Shape) for s in flat):
        raise TypeError("join takes objects: join(a,b,c)")
    out = []
    for s in flat:
        if not any(s is t for t in out):
            out.append(s)
    return out


def op_join(ctx: BatchContext, *shapes: Any) -> Shape:
    """Put parts together as one object. Nothing is cut, every part keeps its material, and it is fast."""
    parts = _parts(shapes)
    if len(parts) < 2:
        raise ValueError("join needs two or more objects")
    bm = bmesh.new()
    mats: list[Any] = []
    try:
        for s in parts:
            obj = s.ensure_linked()
            if obj.type != "MESH":
                raise GeometryError(f"join needs meshes, '{obj.name}' is a {obj.type.lower()}")
            deps = bpy.context.evaluated_depsgraph_get()
            ev = obj.evaluated_get(deps)
            mesh = ev.to_mesh()
            start = len(bm.faces)
            bm.from_mesh(mesh)
            slots = [sl.material for sl in obj.material_slots] or [None]
            where = []
            for m in slots:
                if m not in mats:
                    mats.append(m)
                where.append(mats.index(m))
            bm.faces.ensure_lookup_table()
            for f in bm.faces[start:]:
                f.material_index = where[min(f.material_index, len(where) - 1)]
            ev.to_mesh_clear()
        if len(bm.faces) > MAX_FACES:
            raise GeometryError(f"that makes {len(bm.faces)} faces, the limit is {MAX_FACES}")
        mesh = bpy.data.meshes.new("join")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    for m in mats:
        mesh.materials.append(m)
    sheet = any(s.btype == "sheet" for s in parts)
    for s in parts:
        s.consume()
    obj = bpy.data.objects.new(ctx.next_name("join"), mesh)
    ctx.target_collection().objects.link(obj)
    ctx.temp_meshes.add(mesh)
    ctx.record_note(f"join put {len(parts)} parts together, {len(mesh.polygons)} faces")
    return Shape(obj, btype="sheet" if sheet else "solid", ctx=ctx)


def op_scatter(ctx: BatchContext, shape: Any, on: Any, n: int = 50, out: float = 0.0, vary: float = 0.25,
               z0: float | None = None, z1: float | None = None, align: bool = False, seed: int = 0) -> Shape:
    """Copies of a small thing spread over the outside of another object, as one object."""
    if not isinstance(shape, Shape) or not isinstance(on, Shape):
        raise TypeError("scatter follows the small thing: Ball | scatter(Tree,n=80)")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 5000:
        raise ValueError("n must be 1 to 5000")
    src, host = shape.ensure_linked(), (on._obj if on.is_linked else on.ensure_linked())
    if src.type != "MESH" or host.type != "MESH":
        raise GeometryError("scatter needs meshes")
    count = len(src.data.polygons) * n
    if count > MAX_FACES:
        raise GeometryError(f"that makes {count} faces, the limit is {MAX_FACES}: use a simpler thing or fewer")
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev = host.evaluated_get(deps)
    mesh = ev.to_mesh()
    tree = BVHTree.FromPolygons([host.matrix_world @ v.co for v in mesh.vertices],
                                [tuple(p.vertices) for p in mesh.polygons])
    ev.to_mesh_clear()
    (x0, y0, a0), (x1, y1, a1) = on.bbox
    low, high = a0 if z0 is None else float(z0), a1 if z1 is None else float(z1)
    if high <= low:
        raise ValueError("z1 must be above z0")
    mid = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0))
    reach = math.hypot(x1 - x0, y1 - y0)
    rng = random.Random(seed)
    center = Vector(shape.center)
    base = [v.co - center for v in src.data.vertices]
    polys = [tuple(p.vertices) for p in src.data.polygons]
    slot = [p.material_index for p in src.data.polygons]
    spots: list[tuple[Vector, Vector]] = []
    # one can look through a plant's branches, so there keep only what lies near its outline
    airy = on.btype == "sheet"
    rows: dict[int, float] = {}
    if airy:
        for i in range(600):
            ang, t = i * 2.399963, (i + 0.5) / 600
            away = Vector((math.cos(ang), math.sin(ang), 0))
            aim = mid + Vector((0, 0, low + (high - low) * t))
            hit = tree.ray_cast(aim + away * reach, -away, reach * 1.5)[0]
            if hit is not None:
                k = int(t * 15)
                rows[k] = max(rows.get(k, 0.0), (hit - aim).length)
    for i in range(n * 12):
        if len(spots) == n:
            break
        ang = i * 2.399963 + rng.uniform(-0.4, 0.4)
        height = low + (high - low) * rng.random()
        away = Vector((math.cos(ang), math.sin(ang), 0))
        aim = mid + Vector((0, 0, height))
        hit, normal, _, dist = tree.ray_cast(aim + away * reach, -away, reach * 1.5)
        if hit is None:
            continue
        if airy and (hit - aim).length < 0.7 * rows.get(int((height - low) / (high - low) * 15 - 1e-6), 0.0):
            continue
        # a cone has less room at its top, so take fewer there
        if rng.random() > ((hit - aim).length + 0.03 * reach) / (reach * 0.45):
            continue
        spots.append((hit + away * out, normal if normal.dot(away) > 0 else away))
    if not spots:
        raise GeometryError(f"found no place on '{host.name}' between z={low:.2f} and z={high:.2f}")
    verts: list[Any] = []
    faces: list[Any] = []
    idx: list[int] = []
    for at, normal in spots:
        turn = (normal.to_track_quat("Z", "Y").to_matrix() if align
                else Matrix.Rotation(rng.uniform(0, math.tau), 3, "Z"))
        size = 1 + rng.uniform(-vary, vary)
        start = len(verts)
        verts += [at + turn @ (v * size) for v in base]
        faces += [tuple(start + i for i in p) for p in polys]
        idx += slot
    mats = [s.material for s in src.material_slots]
    smooth = bool(src.data.polygons and src.data.polygons[0].use_smooth)
    shape.consume()
    made = _mesh_object(ctx, "scatter", verts, faces, idx, mats, smooth)
    ctx.record_note(f"scatter placed {len(spots)} copies on '{on.name}'")
    return made


# ---------------------------------------------------------------- plants

def _material(name: str, color: tuple[float, float, float], rough: float) -> Any:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = rough
        mat.diffuse_color = (*color, 1)
    return mat


class _Grow:
    def __init__(self, seed: int):
        self.v: list[Any] = []
        self.f: list[Any] = []
        self.i: list[int] = []
        self.rng = random.Random(seed)

    def spike(self, p: Vector, d: Vector, length: float, width: float, mat: int) -> None:
        """A thin closed pyramid: a needle or a twig."""
        d = d.normalized()
        a = d.orthogonal().normalized()
        b = d.cross(a)
        n = len(self.v)
        for k in range(3):
            self.v.append(p + (a * math.cos(k * 2.0944) + b * math.sin(k * 2.0944)) * width)
        self.v.append(p + d * length)
        self.f += [(n, n + 1, n + 3), (n + 1, n + 2, n + 3), (n + 2, n, n + 3), (n + 2, n + 1, n)]
        self.i += [mat] * 4

    def leaf(self, p: Vector, d: Vector, length: float, width: float, mat: int, droop: float) -> None:
        """A curved leaf with a little thickness, closed."""
        d = d.normalized()
        side = d.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
        up = side.cross(d)
        rows, at, aim = [], p.copy(), d.copy()
        steps = 6
        for k in range(steps + 1):
            t = k / steps
            w = max(0.02, math.sin(math.pi * min(1.0, t * 0.92 + 0.06)) ** 0.8) * width / 2
            fold = up * (w * 0.35)
            rows.append((at + side * w + fold, at.copy(), at - side * w + fold))
            aim = (aim - Vector((0, 0, droop / steps))).normalized()
            at = at + aim * (length / steps)
        thin = up * max(0.0004, length * 0.004)
        n = len(self.v)
        for r in rows:
            self.v += list(r)
        for r in rows:
            self.v += [q - thin for q in r]
        m = 3 * (steps + 1)
        g = lambda k, j, under=0: n + under * m + 3 * k + j
        for k in range(steps):
            for j in (0, 1):
                self.f.append((g(k, j), g(k, j + 1), g(k + 1, j + 1), g(k + 1, j)))
                self.f.append((g(k, j, 1), g(k + 1, j, 1), g(k + 1, j + 1, 1), g(k, j + 1, 1)))
            self.f.append((g(k, 0), g(k + 1, 0), g(k + 1, 0, 1), g(k, 0, 1)))
            self.f.append((g(k, 2), g(k, 2, 1), g(k + 1, 2, 1), g(k + 1, 2)))
        for j in (0, 1):
            self.f.append((g(0, j), g(0, j, 1), g(0, j + 1, 1), g(0, j + 1)))
            self.f.append((g(steps, j), g(steps, j + 1), g(steps, j + 1, 1), g(steps, j, 1)))
        self.i += [mat] * (6 * steps + 4)


def _fir(g: _Grow, h: float, r: float, full: float) -> None:
    low = 0.1 * h
    count = int(400 * full)
    needle = max(0.03, 0.022 * h)
    g.spike(Vector((0, 0, 0)), Vector((0, 0, 1)), h * 0.97, 0.013 * h, 2)

    def twig(p: Vector, d: Vector, length: float) -> None:
        d = d.normalized()
        g.spike(p, d, length, 0.0025 * h ** 0.5, 2)
        u = d.orthogonal().normalized()
        v = d.cross(u)
        steps = max(4, int(length / (0.0055 * h ** 0.5)))
        for k in range(steps):
            a = g.rng.uniform(0, math.tau)
            out = d * g.rng.uniform(0.45, 0.85) + u * math.cos(a) + v * math.sin(a)
            g.spike(p + d * (length * (k + 0.5) / steps), out, needle * g.rng.uniform(0.8, 1.2), 0.0014 * h ** 0.5,
                    0 if g.rng.random() < 0.6 else 1)

    for i in range(count):
        t = ((i + 0.5) / count) ** 1.35
        z = low + (h * 0.95 - low) * t
        wide = r * ((1 - t) ** 0.92 * 0.95 + 0.05) * g.rng.uniform(0.8, 1.08)
        a = i * 2.39996 + g.rng.uniform(-0.2, 0.2)
        d = Vector((math.cos(a), math.sin(a), g.rng.uniform(-0.12, 0.2) + 0.35 * t)).normalized()
        start = Vector((0, 0, z)) + d * (0.2 * wide)
        length = max(0.03 * h, wide * 0.8)
        twig(start, d, length)
        across = Vector((-math.sin(a), math.cos(a), 0))
        for s in (-1, 1):
            for at in (0.35, 0.65):
                twig(start + d * (length * at), d + across * (0.75 * s), length * (0.62 - at * 0.35))
    twig(Vector((0, 0, h * 0.9)), Vector((0, 0, 1)), h * 0.1 - needle)


def _leafy(g: _Grow, h: float, r: float, full: float) -> None:
    count = max(5, int(46 * full))
    for i in range(count):
        t = (i + 0.5) / count
        a = i * 2.39996 + g.rng.uniform(-0.3, 0.3)
        out = Vector((math.cos(a), math.sin(a), 0))
        z = h * (0.25 + 0.6 * t)
        wide = r * (0.45 + 0.5 * math.sin(math.pi * min(1.0, 0.25 + 0.7 * t))) * g.rng.uniform(0.75, 1.0)
        root = Vector((0, 0, h * 0.3 * t))
        tip = out * (wide * 0.45) + Vector((0, 0, z))
        g.spike(root, tip - root, (tip - root).length * 1.03, max(0.0015, 0.006 * h), 2)
        size = wide * 0.62
        g.leaf(tip, out + Vector((0, 0, 0.45)), size, size * 0.5, 0 if g.rng.random() < 0.6 else 1, 0.9)


def _grass(g: _Grow, h: float, r: float, full: float) -> None:
    count = max(8, int(70 * full))
    for i in range(count):
        a, k = i * 2.39996, math.sqrt((i + 0.5) / count)
        out = Vector((math.cos(a), math.sin(a), 0))
        d = out * (0.55 * k * r / max(r, h)) + Vector((0, 0, 1))
        size = h * g.rng.uniform(0.8, 1.12) * (1.05 - 0.25 * k)
        g.leaf(out * (0.15 * r * k), d, size, max(0.004, 0.035 * h), 0 if g.rng.random() < 0.6 else 1, 1.1 * k)


_PLANTS = {
    "fir": (_fir, 1.8, 0.5, ((0.018, 0.055, 0.022), (0.045, 0.105, 0.035), (0.05, 0.03, 0.02)), 0.6),
    "leafy": (_leafy, 0.6, 0.35, ((0.03, 0.11, 0.03), (0.07, 0.19, 0.05), (0.05, 0.09, 0.03)), 0.4),
    "grass": (_grass, 0.5, 0.3, ((0.05, 0.13, 0.03), (0.11, 0.21, 0.06), (0.05, 0.09, 0.03)), 0.5),
}


def op_plant(ctx: BatchContext, kind: str = "leafy", h: float | None = None, r: float | None = None,
             full: float = 1.0, color: Any = None, seed: int = 0) -> Shape:
    """A whole plant standing on z=0 at the origin: fir (Christmas tree), leafy (houseplant) or grass."""
    require_flag(ctx.config, "module_mesh_uv", "plant")
    kind = {"tree": "fir", "pine": "fir", "spruce": "fir", "christmas": "fir", "houseplant": "leafy",
            "fern": "grass"}.get(str(kind).lower().strip(), str(kind).lower().strip())
    if kind not in _PLANTS:
        raise ValueError(f"unknown plant '{kind}'; use fir, leafy or grass")
    grow, h0, r0, cols, rough = _PLANTS[kind]
    h = h0 if h is None else float(h)
    r = h * r0 / h0 if r is None else float(r)
    if not (0.05 <= h <= 30 and 0.02 <= r <= 15 and 0.2 <= float(full) <= 2):
        raise ValueError("h must be 0.05 to 30 m, r 0.02 to 15 m and full 0.2 to 2")
    names = [f"{kind}_dark", f"{kind}_light", f"{kind}_stem"]
    if color is not None:
        from ..lang.ops import _parse_color

        c = _parse_color(color)[:3]
        cols = (tuple(v * 0.75 for v in c), tuple(min(1.0, v * 1.3) for v in c), cols[2])
        tag = "%02x%02x%02x" % tuple(int(min(1.0, v) * 255) for v in c)
        names = [f"{kind}_{tag}_dark", f"{kind}_{tag}_light", f"{kind}_stem"]
    g = _Grow(int(seed))
    grow(g, h, r, float(full))
    mats = [_material(n, col, rough) for n, col in zip(names, cols)]
    made = _mesh_object(ctx, "plant", g.v, g.f, g.i, mats)
    # leaves cross each other, so an overlap test against them means nothing
    made.btype = "sheet"
    ctx.record_note(f"plant {kind}, {h:g} m high, {len(g.f)} faces, stands on z=0 at the origin")
    return made
