"""Work from a solved scan: look at it, measure in it, color objects from it, and find what is missing.

The pictures and the LiDAR data stay with `chisel-scan`, which answers one request at a time.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..lang.runtime import BatchContext, GeometryError, Shape, Vec3, create_mesh_object
from . import require_flag
from .evidence import set_evidence
from .realplace import PLACE_KEY, _solver_command

ITEMS_KEY = "chisel_scan_items"
SEEN_KEY = "chisel_scan_seen"
VIEWS_KEY = "chisel_scan_views"
MAX_VIEW = 1600
_SIDES = ("top", "front", "back", "left", "right")
_TIMEOUT = 170  # the relay gives up on a call after 180 seconds
_GAP = 0.08     # LiDAR points further than this from every object are "not built yet"


def folder(scene: Any) -> Path | None:
    """The solved place this scene was built from, if its scan was kept."""
    src = scene.get(PLACE_KEY)
    if not src:
        return None
    base = Path(src).parent
    return base if (base / "scan" / "scan.json").is_file() else None


def _need_folder() -> Path:
    base = folder(bpy.context.scene)
    if base is None:
        raise ValueError(
            "no scan here: solve a capture or video with place_solve() (Chisel 0.3.2 or newer), then place_import()"
        )
    return base


def ask(cfg: Any, base: Path, **request: Any) -> dict[str, Any]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    try:
        run = subprocess.run(
            [*_solver_command(cfg), "ask", str(base)], input=json.dumps(request), capture_output=True,
            text=True, encoding="utf-8", errors="replace", env=env, timeout=_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("chisel-scan took too long; ask for a smaller area, or try again") from exc
    lines = run.stdout.strip().splitlines()
    try:
        out = json.loads(lines[-1])
    except (IndexError, ValueError):
        if "invalid choice" in run.stderr:
            raise RuntimeError(
                "chisel-scan is older than this add-on. Run: pip install -U 'chisel-mcp[scan]'"
            ) from None
        raise RuntimeError(f"chisel-scan failed: {run.stderr.strip()[-300:] or 'no answer'}") from None
    if not out.get("ok"):
        raise ValueError(out.get("error", "chisel-scan failed"))
    return out


# ---------------------------------------------------------------- pictures, called by capture()

def _numbers(target: Any, counts: tuple[int, ...]) -> list[float] | None:
    if target is None or not str(target).strip():
        return None
    vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", str(target))]
    if len(vals) not in counts:
        raise ValueError(f"target must be {' or '.join(map(str, counts))} numbers, e.g. '400,600,900,1200'")
    return vals


def is_view(view: str) -> bool:
    return view == "scan" or view.startswith(("scan@", "scan#", "cloud@"))


def _views(scene: Any) -> dict[str, Any]:
    try:
        return json.loads(scene.get(VIEWS_KEY, "{}"))
    except ValueError:
        return {}


def _view(name: Any) -> dict[str, Any]:
    """What an earlier picture shows. Its pixels are what an agent reads off, so they are what it gives."""
    found = _views(bpy.context.scene).get(str(name).strip().lower())
    if found is None:
        raise ValueError(f"no picture '{name}'. Each scan picture says its own name, like v3")
    return found


def _in_frame(where: Any, pts: list[tuple[float, float]]) -> tuple[int, list[tuple[float, float]]]:
    """A frame number with full-size pixels, or a picture's name with that picture's pixels."""
    if isinstance(where, str) and not where.strip().isdigit():
        m = _view(where)
        if "frame" not in m:
            raise ValueError(f"'{where}' is not a picture of one frame, use capture(view='scan@<frame>') here")
        return int(m["frame"]), [(m["x0"] + x * m["sx"], m["y0"] + y * m["sy"]) for x, y in pts]
    return int(where), [(float(x), float(y)) for x, y in pts]


def _on_flat(m: dict[str, Any], x: float, y: float) -> Vector:
    return Vector(m["at"]) + Vector(m["across"]) * x + Vector(m["down"]) * y


def capture(cfg: Any, view: str, size: int, target: Any, overlay: str, path: Path) -> dict[str, Any]:
    require_flag(cfg, "module_real_place", f"capture(view='{view}')")
    base = _need_folder()
    common = {"size": max(256, min(MAX_VIEW, int(size))), "dest": str(path), "grid": overlay == "grid"}
    seen = view
    if view == "scan" or view.startswith("scan#"):
        page = int(view[5:]) if view[5:].isdigit() else 1
        out = ask(cfg, base, do="overview", page=page, **common)
        seen = f"scan#{page}"
    elif view.startswith("cloud@"):
        out = ask(cfg, base, do="cloud", name=view[6:], clip=_numbers(target, (6,)), **common)
    elif view[5:].isdigit() or re.fullmatch(r"v\d+", view[5:].lower()):
        rect = _numbers(target, (4,))
        where, spots = _in_frame(view[5:], [tuple(rect[:2]), tuple(rect[2:])] if rect else [])
        out = ask(cfg, base, do="frame", frame=where, rect=[v for p in spots for v in p] or None, **common)
        seen = ""
    else:
        out = ask(cfg, base, do="surface", name=view[5:], rect=_numbers(target, (4,)), **common)
    if seen:
        done = set(json.loads(bpy.context.scene.get(SEEN_KEY, "[]"))) | {seen.lower()}
        bpy.context.scene[SEEN_KEY] = json.dumps(sorted(done))
    out.pop("ok")
    where = out.pop("map", None)
    if where is not None:
        views = _views(bpy.context.scene)
        name = f"v{max((int(k[1:]) for k in views), default=0) + 1}"
        views[name] = where
        bpy.context.scene[VIEWS_KEY] = json.dumps(dict(list(views.items())[-200:]))
        what = (f"frame {where['frame']}" if "frame" in where else
                "LiDAR points" if where.get("cloud") else f"{where['name']}, a flat photo")
        out["say"] = f"Picture {name}: {what}. Give spots as pixels of this picture, e.g. scan_point('{name}',x,y)"
    return {"file": path.name, "mode": "single", **out}


def view_frame(name: str) -> int:
    return _in_frame(name, [])[0]


def compare_camera(cfg: Any, scene: Any, frame: Any, size: int, target: Any, photo: Path) -> tuple[Any, Any, dict[str, Any]] | None:
    """A camera that renders exactly what one video frame, or a part of it, shows. None without a scan."""
    base = folder(scene)
    if base is None:
        return None
    rect = _numbers(target, (4,))
    frame, pts = _in_frame(frame, [tuple(rect[:2]), tuple(rect[2:])] if rect else [])
    out = ask(cfg, base, do="compare", frame=frame, rect=[v for p in pts for v in p] or None, size=size, dest=str(photo))
    w, h = out["width"], out["height"]
    span = max(w, h)
    data = bpy.data.cameras.new("_chisel_tmp_cam")
    data.sensor_fit = "HORIZONTAL" if w >= h else "VERTICAL"
    data.sensor_width = data.sensor_height = 36.0
    data.lens = out["focal"] * 36.0 / span
    data.shift_x, data.shift_y = (w / 2 - out["cx"]) / span, (out["cy"] - h / 2) / span
    data.clip_start = 0.02
    cam = bpy.data.objects.new("_chisel_tmp_cam", data)
    scene.collection.objects.link(cam)
    cam.matrix_world = Matrix(out["matrix"])
    return cam, data, out


# ---------------------------------------------------------------- measuring

def _spots(args: tuple[Any, ...]) -> list[tuple[Any, float, float]]:
    """scan_point(f,x,y), scan_point((f,x,y),(f,x,y)) or scan_point([(f,x,y),...]); f is a frame or a picture"""
    if len(args) == 3 and not isinstance(args[0], (tuple, list)):
        args = (args,)
    elif len(args) == 1 and isinstance(args[0], list):
        args = tuple(args[0])
    spots = []
    for a in args:
        if not isinstance(a, (tuple, list)) or len(a) != 3 or isinstance(a[1], str) or isinstance(a[2], str):
            raise ValueError("give spots as picture,x,y, e.g. scan_point('v3',620,880) or scan_point(('v3',620,880),('v5',300,905))")
        spots.append((a[0], float(a[1]), float(a[2])))
    if not spots:
        raise ValueError("scan_point needs picture,x,y")
    return spots


def _say(rows: list[list[float]]) -> str:
    return " + ".join(f"{f}:{x:g},{y:g}" for f, x, y in rows)


def _beside(obj: Any, a: Vector, d: Vector, reach: float = 0.3) -> Vector | None:
    """A near miss: where the line meets the flat side of the object's box, carried on a little past its edge."""
    lo = [min(c[i] for c in obj.bound_box) for i in range(3)]
    hi = [max(c[i] for c in obj.bound_box) for i in range(3)]
    size = obj.matrix_world.to_scale()
    best = None
    for i in range(3):
        if abs(d[i]) < 1e-6:
            continue
        side = hi[i] if d[i] < 0 else lo[i]          # the side that faces the camera
        t = (side - a[i]) / d[i]
        if t <= 0:
            continue
        p = a + d * t
        off = max(max(lo[k] - p[k], p[k] - hi[k], 0.0) * abs(size[k]) for k in range(3) if k != i)
        if off <= reach and (best is None or off < best[0]):
            best = (off, p)
    return best[1] if best else None


def _hit(on: Any, origin: list[float], direction: list[float], warn: list[str] | None = None) -> Vector:
    """Where a line of sight meets an object, or a level plane at height `on`."""
    o, d = Vector(origin), Vector(direction)
    if isinstance(on, (int, float)) and not isinstance(on, bool):
        if abs(d.z) < 1e-6 or (on - o.z) / d.z <= 0:
            raise ValueError(f"that line of sight never reaches z={on}")
        return o + d * ((on - o.z) / d.z)
    if isinstance(on, str):
        found = bpy.context.scene.objects.get(on)
        if found is None:
            raise ValueError(f"no object named '{on}'")
    elif isinstance(on, Shape):
        found = on._obj if on.is_linked else on.ensure_linked()  # looking must not change it
    else:
        raise TypeError("on= takes an object, its name, or a height")
    bpy.context.view_layer.update()
    inv = found.matrix_world.inverted()
    a = inv @ o
    aim = (inv.to_3x3() @ d).normalized()
    ok, loc, _, _ = found.ray_cast(a, aim)
    if not ok:
        near = _beside(found, a, aim)
        if near is not None:
            if warn is not None:
                warn.append(f"that spot is past the edge of '{found.name}', or in an opening of it; "
                            "used its flat side carried on")
            return found.matrix_world @ near
        raise ValueError(f"that line of sight does not hit '{found.name}' (it may pass through an opening in it)")
    return found.matrix_world @ loc


def _model_hit(ctx: BatchContext, base: Path, spot: list[float]) -> tuple[Vector, str] | None:
    o, d = ask(ctx.config, base, do="rays", spots=[spot])["rays"][0]
    bpy.context.view_layer.update()
    ok, at, _, _, found, _ = bpy.context.scene.ray_cast(
        bpy.context.evaluated_depsgraph_get(), Vector(o), Vector(d), distance=30.0)
    return (at, found.name) if ok else None


def op_scan_point(ctx: BatchContext, *spots: Any, on: Any = None) -> Vec3:
    """Real position of a pixel: from LiDAR, from several frames, or on a known surface."""
    require_flag(ctx.config, "module_real_place", "scan_point")
    base, said = _need_folder(), _spots(spots)
    label = _say(said)
    if len(said) == 1 and isinstance(said[0][0], str) and "frame" not in _view(said[0][0]):
        m, x, y = _view(said[0][0]), said[0][1], said[0][2]
        if m.get("cloud"):
            got = ask(ctx.config, base, do="pick", map=m, x=x, y=y)
            p, how = Vector(got["pos"]), f"LiDAR, error about {got['err_cm']:.0f} cm"
        else:
            p, how = _on_flat(m, x, y), f"{m['name']} itself; a thing in front of it is not here, measure it in a frame"
        ctx.record_note(f"scan_point {label} is ({p.x:.3f},{p.y:.3f},{p.z:.3f}) on {how}")
        return Vec3(*p)
    rows = []
    for f, x, y in said:
        frame, pts = _in_frame(f, [(x, y)])
        rows.append([frame, *pts[0]])
    if on is not None:
        if len(rows) != 1:
            raise ValueError("with on= give one spot")
        o, d = ask(ctx.config, base, do="rays", spots=rows)["rays"][0]
        past: list[str] = []
        p = _hit(on, o, d, past)
        ctx.warnings += [f"scan_point {label}: {w}" for w in past]
        name = f"z={on}" if isinstance(on, (int, float)) else getattr(on, "name", on)
        ctx.record_note(f"scan_point {label} is ({p.x:.3f},{p.y:.3f},{p.z:.3f}) on {name}")
        return Vec3(*p)
    try:
        out = ask(ctx.config, base, do="point", spots=rows)
    except ValueError as exc:
        hit = _model_hit(ctx, base, rows[0]) if len(rows) == 1 and "LiDAR saw nothing" in str(exc) else None
        if hit is None:
            raise ValueError(f"scan_point {label}: {exc}") from None
        p, name = hit
        ctx.record_note(f"scan_point {label} is ({p.x:.3f},{p.y:.3f},{p.z:.3f}) on your {name}")
        ctx.warnings.append(f"scan_point {label}: not measured, LiDAR saw nothing there. This is where that "
                            f"line of sight meets {name} in the model. Two frames of the same spot measure it")
        return Vec3(*p)
    p = out["pos"]
    ctx.record_note(f"scan_point {label} is ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) from {out['how']}, error about {out['err_cm']:.0f} cm")
    if out.get("warn"):
        ctx.warnings.append(f"scan_point {label}: {out['warn']}")
    return Vec3(*p)


def op_scan_box(ctx: BatchContext, frame: Any, x0: float, y0: float, x1: float, y1: float) -> list[Vec3]:
    """Low and high corner of what LiDAR saw of the thing in a pixel rectangle."""
    require_flag(ctx.config, "module_real_place", "scan_box")
    frame, pts = _in_frame(frame, [(min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))])
    out = ask(ctx.config, _need_folder(), do="box", frame=frame, rect=[*pts[0], *pts[1]])
    lo, hi = Vec3(*out["lo"]), Vec3(*out["hi"])
    ctx.record_note(
        "scan_box x {:.2f}..{:.2f} y {:.2f}..{:.2f} z {:.2f}..{:.2f}".format(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        + f" ({out['points']} LiDAR points, only the sides this frame saw)"
    )
    if out.get("warn"):
        ctx.warnings.append(f"scan_box: {out['warn']}")
    return [lo, hi]


def op_scan_find(ctx: BatchContext, pos: Any, n: int = 5) -> list[tuple[int, int, int]]:
    """Frames that show a position best, with its pixel in each."""
    require_flag(ctx.config, "module_real_place", "scan_find")
    p = list(pos.center if isinstance(pos, Shape) else pos)
    if len(p) != 3:
        raise ValueError("scan_find needs a position (x,y,z) or an object")
    found = ask(ctx.config, _need_folder(), do="find", at=[p], count=max(1, min(12, int(n))))["found"][0]
    if not found:
        ctx.warnings.append("scan_find: no frame shows that place")
    else:
        ctx.record_note("scan_find " + ", ".join(f"frame {f['frame']} at {f['x']},{f['y']} ({f['m']:g} m)" for f in found))
    return [(f["frame"], f["x"], f["y"]) for f in found]


# ---------------------------------------------------------------- color from the video

def _world_triangles(obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = obj.data
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    vi, li = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", vi)
    mesh.loop_triangles.foreach_get("loops", li)
    tri = co[vi].reshape(n, 3, 3)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.linalg.det(m[:3, :3]) < 0:
        nrm = -nrm
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    return tri, nrm, li


def _uvs(obj: Any, loops: np.ndarray) -> np.ndarray:
    layer = obj.data.uv_layers.active
    uv = np.empty(len(obj.data.loops) * 2, np.float32)
    layer.data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)[loops].reshape(-1, 3, 2)


def _photo_material(name: str, png: Path, rough: float, alpha: float) -> Any:
    old = bpy.data.materials.get(name)
    if old is not None and old.users == 0:
        bpy.data.materials.remove(old)
    img = bpy.data.images.load(str(png), check_existing=False)
    img.name = name
    img.pack()                                   # so the picture travels inside the .blend
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-320, 200)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(rough)
    if alpha < 1:
        bsdf.inputs["Alpha"].default_value = float(alpha)
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    return mat


def _paint(ctx: BatchContext, obj: Any, frames: list[int] | None, res: int, rough: float, alpha: float,
           facing: Vector | None = None) -> dict[str, Any]:
    base = _need_folder()
    tri, nrm, loops = _world_triangles(obj)
    if not len(tri):
        raise GeometryError(f"'{obj.name}' has no faces")
    if len(tri) > 200_000:
        raise ValueError(f"'{obj.name}' has {len(tri)} triangles, the limit is 200000: decimate() it first")
    if facing is not None:
        nrm[:] = facing
    if ctx.output_dir is None:
        raise RuntimeError("scan_paint needs an output folder")
    keep = Path(ctx.output_dir)
    keep.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chisel_paint_", dir=keep) as d:
        npz, png = Path(d) / "mesh.npz", Path(d) / "photo.png"
        np.savez(npz, tri=tri, normal=nrm, uv=_uvs(obj, loops))
        out = ask(ctx.config, base, do="paint", mesh=str(npz), dest=str(png), res=res, frames=frames)
        mat = _photo_material(f"{obj.name}_photo", png, rough, alpha)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.material_index = 0
    return out


def _frames(frame: Any) -> list[int] | None:
    if frame is None:
        return None
    return [_in_frame(f, [])[0] for f in (frame if isinstance(frame, (list, tuple)) else [frame])]


def op_scan_paint(ctx: BatchContext, shape: Any, frame: Any = None, res: int | None = None,
                  rough: float = 0.7) -> Any:
    """Color an object with the video: every spot takes the frames that saw it best."""
    require_flag(ctx.config, "module_real_place", "scan_paint")
    if not isinstance(shape, Shape):
        raise TypeError("scan_paint follows an object: Bench | scan_paint()")
    # ensure_linked() would move the place into the mesh, and coloring must not count as a change of shape
    obj = shape._obj if shape.is_linked else shape.ensure_linked()
    if obj.type != "MESH":
        raise GeometryError(f"scan_paint needs a mesh, got '{obj.name}'")
    from .mesh_uv import unwrap

    bpy.context.view_layer.update()

    if res is None:                              # about 3 mm a pixel, within reason
        area = sum(p.area for p in obj.data.polygons)
        res = 2 ** max(9, min(11, math.ceil(math.log2(math.sqrt(max(area, 1e-6) / 0.6) / 0.003))))
    res = max(64, min(4096, int(res)))
    unwrap(obj, margin=0.005)
    out = _paint(ctx, obj, _frames(frame), res, rough, 1.0)
    ctx.record_note(f"scan_paint '{shape.name}': the video shows {out['seen'] * 100:.0f}% of it, "
                    f"the rest is filled in from around it ({out['res']} px)")
    return shape


def op_scan_cutout(ctx: BatchContext, frame: Any, pts: Any, on: Any = None, thick: float = 0.01,
                   alpha: float = 1.0, rough: float = 0.8) -> Shape:
    """Cut a flat thing (picture, stocking, curtain, sign) out of a frame, at its real size and place."""
    require_flag(ctx.config, "module_real_place", "scan_cutout")
    pts = [tuple(float(v) for v in p) for p in pts]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if len(pts) < 3 or any(len(p) != 2 for p in pts):
        raise ValueError("scan_cutout needs two corners or an outline: [(x,y),(x,y),...] in the frame's pixels")
    thick = float(thick)
    if not 0.001 <= thick <= 0.5:
        raise ValueError("thick must be 0.001 to 0.5 meters")
    base = _need_folder()
    wall = _view(frame) if isinstance(frame, str) and "frame" not in _view(frame) else None
    if wall is not None:                         # an outline on a wall photo is already on the wall
        if wall.get("cloud") or on is not None:
            raise ValueError("cut out of a picture of a frame, or of a flat photo of a wall without on=")
        flat = [_on_flat(wall, x, y) for x, y in pts]
        eye = flat[0] + Vector(wall["toward"])
        how, err, on = f"on {wall['name']}", None, wall["name"]
    else:
        frame, pts = _in_frame(frame, pts)
        rays = ask(ctx.config, base, do="rays", spots=[[frame, x, y] for x, y in pts])["rays"]
        eye = Vector(rays[0][0])
    if wall is not None:
        pass
    elif on is not None:
        flat = [_hit(on, o, d) for o, d in rays]
        how, err = "on a known surface", None
    else:
        plane = ask(ctx.config, base, do="plane", frame=int(frame), pts=pts)
        n, at = Vector(plane["normal"]), Vector(plane["at"])
        flat = []
        for o, d in rays:
            o, d = Vector(o), Vector(d)
            if abs(d.dot(n)) < 0.05:
                raise ValueError("this frame sees it almost edge-on, use another frame")
            flat.append(o + d * ((at - o).dot(n) / d.dot(n)))
        how, err = "LiDAR", max(1.0, plane["err_cm"])
    normal = Vector((0, 0, 0))
    for a, b in zip(flat, flat[1:] + flat[:1]):
        normal += a.cross(b)
    if normal.length < 1e-6:
        raise GeometryError("that outline has no area")
    normal.normalize()
    mid = sum(flat, Vector()) / len(flat)
    if normal.dot(eye - mid) < 0:
        normal.negate()
    if on is not None and max(abs((p - mid).dot(normal)) for p in flat) > 0.02:
        raise ValueError("the outline goes around a corner of that object; keep it on one flat side")
    # on a surface it sticks out by its thickness; LiDAR saw its front
    front = [p + normal * thick for p in flat] if on is not None else flat
    bm = bmesh.new()
    try:
        a = [bm.verts.new(p) for p in front]
        b = [bm.verts.new(p - normal * thick) for p in front]
        bm.faces.new(a)
        bm.faces.new(b[::-1])
        for i in range(len(a)):
            j = (i + 1) % len(a)
            bm.faces.new((a[i], b[i], b[j], a[j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        shape = create_mesh_object(ctx, ctx.next_name("cutout"), bm)
    finally:
        bm.free()
    obj = shape.ensure_linked()
    up = Vector((0, 0, 1)) if abs(normal.z) < 0.9 else Vector((0, 1, 0))
    right = up.cross(normal).normalized()
    up = normal.cross(right)
    layer = obj.data.uv_layers.new(name="UVMap")
    uv = [(v.co.dot(right), v.co.dot(up)) for v in obj.data.vertices]
    lo = [min(p[i] for p in uv) for i in (0, 1)]
    span = max(max(p[i] for p in uv) - lo[i] for i in (0, 1))
    for loop in obj.data.loops:
        p = uv[loop.vertex_index]
        layer.data[loop.index].uv = ((p[0] - lo[0]) / span * 0.98 + 0.01, (p[1] - lo[1]) / span * 0.98 + 0.01)
    res = 2 ** max(8, min(11, math.ceil(math.log2(span / 0.0015))))
    _paint(ctx, obj, None if wall is not None else [frame], res, rough, max(0.05, min(1.0, float(alpha))), facing=normal)
    set_evidence(obj, "estimated", f"cut out of {'the video' if wall is not None else f'video frame {frame}'}, placed by {how}; back not seen", err)
    w, h, _ = (max(c) - min(c) for c in zip(*((p.dot(right), p.dot(up), 0.0) for p in front)))
    ctx.record_note(f"scan_cutout {w:.2f} x {h:.2f} m, {how}")
    return shape


# ---------------------------------------------------------------- clean materials in the scan's colors

KINDS = ("wood", "planks", "weave", "knit", "plush", "carpet", "leather", "plaster", "stone", "concrete",
         "metal", "paper", "copy")
_WORDS = {
    "oak": "wood", "walnut": "wood", "pine": "wood", "veneer": "wood", "floorboards": "planks", "hardwood": "planks",
    "laminate": "planks", "fabric": "weave", "cloth": "weave", "linen": "weave", "cotton": "weave", "canvas": "weave",
    "upholstery": "weave", "denim": "weave", "curtain": "weave", "wool": "knit", "sweater": "knit", "crochet": "knit",
    "velvet": "plush", "fleece": "plush", "fur": "plush", "rug": "carpet", "paint": "plaster", "drywall": "plaster",
    "wall": "plaster", "marble": "stone", "granite": "stone", "quartz": "stone", "steel": "metal", "aluminum": "metal",
    "pattern": "copy", "print": "copy", "pattern cloth": "copy",
}


def _tile_axes(normal: Any) -> tuple[int, int]:
    """Which world axes run across and up a face, so textures stand upright on every side."""
    k = max(range(3), key=lambda i: abs(normal[i]))
    return ((1, 2), (0, 2), (0, 1))[k]


def _tile_uv(obj: Any, size: list[float], grain: int | None) -> None:
    """Lay the texture on at real size. The grain (across the picture) follows world axis `grain` where it can."""
    mesh = obj.data
    layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = layer
    layer.active_render = True
    turn = obj.matrix_world.to_3x3().inverted_safe().transposed()
    co = [obj.matrix_world @ v.co for v in mesh.vertices]
    for poly in mesh.polygons:
        a, b = _tile_axes(turn @ poly.normal)
        if grain is not None and b == grain:
            a, b = b, a
        for li in poly.loop_indices:
            p = co[mesh.loops[li].vertex_index]
            layer.data[li].uv = (p[a] / size[0], p[b] / size[1])


def _tile_material(name: str, stem: Path, metal: bool) -> Any:
    old = bpy.data.materials.get(name)
    if old is not None and old.users == 0:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = {}
    for i, part in enumerate(("color", "orm", "normal")):
        img = bpy.data.images.load(f"{stem}_{part}.png", check_existing=False)
        img.name = f"{name}_{part}"
        if part != "color":
            img.colorspace_settings.name = "Non-Color"
        img.pack()
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image, node.location = img, (-620, 300 - 300 * i)
        tex[part] = node
    nt.links.new(tex["color"].outputs["Color"], bsdf.inputs["Base Color"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-300, 0)
    nt.links.new(tex["orm"].outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[1], bsdf.inputs["Roughness"])
    if metal:
        nt.links.new(sep.outputs[2], bsdf.inputs["Metallic"])
    bump = nt.nodes.new("ShaderNodeNormalMap")
    bump.location = (-300, -300)
    nt.links.new(tex["normal"].outputs["Color"], bump.inputs["Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _area_quad(ctx: BatchContext, base: Path, obj: Any, frame: int, area: Any, grain: int | None) -> list[list[float]]:
    """The part of the object behind a pixel rectangle: a corner, and the edges across and down the texture."""
    x0, y0, x1, y1 = (float(v) for v in area)
    spots = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    rays = ask(ctx.config, base, do="rays", spots=[[frame, x, y] for x, y in spots])["rays"]
    try:                                         # the real surface, however well the object fits it yet
        flat = ask(ctx.config, base, do="plane", frame=frame, pts=spots)
        n, at = Vector(flat["normal"]), Vector(flat["at"])
        if min(abs(Vector(d).dot(n)) for _, d in rays) < 0.1:
            raise ValueError("seen edge-on")
        pts = [Vector(o) + Vector(d) * ((at - Vector(o)).dot(n) / Vector(d).dot(n)) for o, d in rays]
    except ValueError:                           # no LiDAR there: take the object's own side
        pts = [_hit(obj.name, o, d) for o, d in rays]
        n = (pts[1] - pts[0]).cross(pts[3] - pts[0]) + (pts[2] - pts[1]).cross(pts[0] - pts[1])
        if n.length < 1e-9:
            raise ValueError("that area is too small") from None
        n.normalize()
        if max(abs((p - pts[0]).dot(n)) for p in pts) > 0.03:
            raise ValueError("that area goes around a corner of the object, choose one flat side") from None
    a, b = _tile_axes(n)
    if grain is not None and b == grain:
        a, b = b, a
    k = 3 - a - b
    if abs(n[k]) < 0.5:
        raise ValueError("cannot lay a texture on that slope")
    # the upright rectangle inside the four spots, so no pixel comes from outside the area
    flat = [(p[a], p[b]) for p in pts]
    mid = [sum(q[i] for q in flat) / 4 for i in (0, 1)]
    half = [(max(q[i] for q in flat) - min(q[i] for q in flat)) / 2 for i in (0, 1)]

    def inside(q: tuple[float, float]) -> bool:
        side = [(d[0] - c[0]) * (q[1] - c[1]) - (d[1] - c[1]) * (q[0] - c[0])
                for c, d in zip(flat, flat[1:] + flat[:1])]
        return min(side) >= 0 or max(side) <= 0

    best = 0.0
    for wide in (0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.5):        # try some shapes, keep the biggest
        for k20 in range(40, 0, -1):
            hu, hv = half[0] * wide * k20 / 40, half[1] / wide * k20 / 40
            if all(inside((mid[0] + x * hu, mid[1] + y * hv)) for x in (-1, 1) for y in (-1, 1)):
                if hu * hv > best:
                    best, u, v = hu * hv, (mid[0] - hu, mid[0] + hu), (mid[1] - hv, mid[1] + hv)
                break
    if not best or u[1] - u[0] < 0.01 or v[1] - v[0] < 0.01:
        raise ValueError("that area is too small or too slanted on the object")

    def on_plane(pu: float, pv: float) -> Vector:
        q = Vector((0, 0, 0))
        q[a], q[b] = pu, pv
        q[k] = pts[0][k] - ((pu - pts[0][a]) * n[a] + (pv - pts[0][b]) * n[b]) / n[k]
        return q

    at = on_plane(u[0], v[1])
    return [list(at), list(on_plane(u[1], v[1]) - at), list(on_plane(u[0], v[0]) - at)]


def op_scan_mat(ctx: BatchContext, shape: Any, kind: str, frame: int | None = None, area: Any = None,
                color: Any = None, grain: Any = None, size: float | None = None, rough: float | None = None,
                bump: float = 1.0, res: int = 1024, seed: int = 0) -> Any:
    """A clean, repeating texture of a kind of material, in the colors the video shows."""
    require_flag(ctx.config, "module_real_place", "scan_mat")
    if not isinstance(shape, Shape):
        raise TypeError("scan_mat follows an object: Table | scan_mat('wood')")
    kind = str(kind).strip().lower()
    kind = _WORDS.get(kind, kind)
    if kind not in KINDS:
        raise ValueError(f"unknown kind '{kind}'; use one of {', '.join(KINDS)}")
    obj = shape._obj if shape.is_linked else shape.ensure_linked()
    if obj.type != "MESH" or not len(obj.data.polygons):
        raise GeometryError(f"scan_mat needs a mesh with faces, got '{obj.name}'")
    bpy.context.view_layer.update()
    if grain is None:
        axis = int(max(range(3), key=lambda i: shape.dims[i])) if kind in ("wood", "metal") else None
    else:
        axis = grain if isinstance(grain, str) else getattr(grain, "name", None)
        if axis not in ("x", "y", "z"):
            spin = [abs(float(v)) for v in grain] if isinstance(grain, (tuple, list)) and len(grain) == 3 else [0]
            if max(spin) <= 0:
                raise ValueError("grain must be 'x', 'y' or 'z'")
            axis = "xyz"[spin.index(max(spin))]
        axis = "xyz".index(axis)
    ask_for: dict[str, Any] = {"kind": kind, "res": max(256, min(2048, int(res))), "seed": int(seed),
                               "bump": max(0.0, min(5.0, float(bump)))}
    if size is not None:
        ask_for["size"] = float(size)
    if rough is not None:
        ask_for["rough"] = float(rough)
    if ctx.output_dir is None:
        raise RuntimeError("scan_mat needs an output folder")
    keep = Path(ctx.output_dir)
    keep.mkdir(parents=True, exist_ok=True)
    if color is not None:
        from ..lang.ops import _parse_color

        rows = color if isinstance(color, list) else [color]
        if len(rows) not in (1, 2, 3):
            raise ValueError("color takes one color, or a list of 2 or 3 from dark to light")
        # _parse_color gives linear values; the pictures are sRGB
        ask_for["colors"] = [[255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)
                              for c in list(_parse_color(r))[:3]] for r in rows]
        base = folder(bpy.context.scene) or keep
    else:
        base = _need_folder()
        if (frame is None) != (area is None):
            raise ValueError("frame and area belong together: frame='v3',area=(x0,y0,x1,y1)")
        if area is not None:
            if not isinstance(area, (tuple, list)) or len(area) != 4:
                raise ValueError("area is (x0,y0,x1,y1) in the picture's pixels")
            frame, spots = _in_frame(frame, [tuple(area[:2]), tuple(area[2:])])
            ask_for["frame"] = frame
            ask_for["quad"] = _area_quad(ctx, base, obj, frame, [*spots[0], *spots[1]], axis)
        else:
            tri, nrm, _ = _world_triangles(obj)
            area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            rng = np.random.default_rng(0)
            pick = rng.choice(len(tri), 4000, p=area2 / area2.sum())
            u, v = rng.random((2, 4000, 1))
            flip = u + v > 1
            u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
            t = tri[pick]
            ask_for["points"] = np.round(t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0]), 4).tolist()
            ask_for["normals"] = np.round(nrm[pick], 3).tolist()
    with tempfile.TemporaryDirectory(prefix="chisel_mat_", dir=keep) as d:
        stem = Path(d) / "tile"
        out = ask(ctx.config, base, do="texture", dest=str(stem), **ask_for)
        mat = _tile_material(f"{kind}_{out['colors'][1].lstrip('#')}", stem, kind == "metal")
    _tile_uv(obj, out["size"], axis)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.material_index = 0
    made = "repeats a piece of the video" if kind == "copy" else "generated detail"
    ctx.record_note(f"scan_mat '{obj.name}': {kind}, {made}, {out['size'][0]:.2f} x {out['size'][1]:.2f} m tile, "
                    f"colors {' '.join(out['colors'])} from {out['from']}")
    return shape


# ---------------------------------------------------------------- finding everything

def _items(scene: Any) -> dict[str, dict[str, Any]]:
    try:
        return json.loads(scene.get(ITEMS_KEY, "{}"))
    except ValueError:
        return {}


def op_scan_item(ctx: BatchContext, name: str, objects: str | None = None, frame: int | None = None,
                 note: str = "", skip: str = "") -> None:
    """Write down one thing seen in the scan. It is done once objects with that name exist."""
    require_flag(ctx.config, "module_real_place", "scan_item")
    name = str(name).strip()
    if not name:
        raise ValueError("scan_item needs a name")
    scene = bpy.context.scene
    rows = _items(scene)
    row = rows.setdefault(name, {"objects": re.sub(r"\W+", "_", name).strip("_") + "*"})
    if frame is not None:
        frame = _in_frame(frame, [])[0] if not isinstance(frame, str) or "frame" in _view(frame) else None
    row.update({k: v for k, v in (("objects", objects), ("frame", frame), ("note", note), ("skip", skip)) if v})
    scene[ITEMS_KEY] = json.dumps(rows)
    todo = sum(not _built(scene, r) for r in rows.values())
    ctx.notes[:] = [n for n in ctx.notes if not n.startswith("scan list:")]
    ctx.record_note(f"scan list: {len(rows)} things, {todo} to build")


def _built(scene: Any, row: dict[str, Any]) -> bool:
    if row.get("skip"):
        return True
    pats = [p.strip().lower() for p in str(row["objects"]).split(",") if p.strip()]
    return any(fnmatch.fnmatchcase(o.name.lower(), p) for o in scene.objects for p in pats)


def _unbuilt(scene: Any, base: Path) -> list[dict[str, Any]]:
    """Groups of LiDAR points that no object explains, biggest first."""
    cloud = base / "scan" / "cloud.npz"
    if not cloud.is_file():
        return []
    with np.load(cloud) as z:
        p = z["p"]
    cell = np.floor(p / 0.03).astype(np.int64) + (1 << 20)
    p = p[np.unique(cell[:, 0] << 42 | cell[:, 1] << 21 | cell[:, 2], return_index=True)[1]]
    doc = json.loads((base / "place.json").read_text(encoding="utf-8"))
    for o in doc["objects"]:
        if o["kind"] == "floor":                 # leave out what was seen through windows and doors
            m = np.array(Matrix.Rotation(-math.radians(o["rot_z"]), 3, "Z"))
            q = (p - np.array(o["center"])) @ m.T
            p = p[(np.abs(q[:, :2]) < np.array(o["size"][:2]) / 2 + 0.05).all(1)]
            break
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    verts: list[Any] = []
    polys: list[Any] = []
    for o in scene.objects:
        if o.type != "MESH" or not o.visible_get():
            continue
        ev = o.evaluated_get(deps)
        mesh = ev.to_mesh()
        start = len(verts)
        verts += [o.matrix_world @ v.co for v in mesh.vertices]
        polys += [[start + i for i in f.vertices] for f in mesh.polygons]
        ev.to_mesh_clear()
    if polys:
        tree = BVHTree.FromPolygons(verts, polys)
        far = np.array([tree.find_nearest(q, _GAP)[0] is None for q in p.tolist()], bool)
        p = p[far] if len(p) else p
    # join neighboring 8 cm cells into groups
    groups: list[list[int]] = []
    cells: dict[tuple[int, int, int], list[int]] = {}
    for i, k in enumerate(map(tuple, np.floor(p / 0.08).astype(int).tolist())):
        cells.setdefault(k, []).append(i)
    cells = {k: v for k, v in cells.items() if len(v) >= 3}
    left = set(cells)
    while left:
        stack, got = [left.pop()], []
        while stack:
            k = stack.pop()
            got += cells[k]
            for s in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = (k[0] + s[0], k[1] + s[1], k[2] + s[2])
                if q in left:
                    left.remove(q)
                    stack.append(q)
        groups.append(got)
    out = []
    for g in sorted(groups, key=len, reverse=True):
        if len(g) < 40:
            break
        q = p[g]
        lo, hi = np.percentile(q, [2, 98], axis=0)
        mid = (lo + hi) / 2
        out.append({"n": len(g), "lo": lo, "hi": hi, "at": q[np.linalg.norm(q - mid, axis=1).argmin()]})
    return out


def op_scan_check(ctx: BatchContext, n: int = 10) -> None:
    """What is still missing: things not built, views not looked at, and LiDAR points no object explains."""
    require_flag(ctx.config, "module_real_place", "scan_check")
    scene, base = bpy.context.scene, _need_folder()
    rows = _items(scene)
    todo = [k + (f" (frame {r['frame']})" if r.get("frame") else "") for k, r in rows.items() if not _built(scene, r)]
    if not rows:
        ctx.record_note("scan_check: the list is empty. Look at every view, then scan_item() each thing you see")
    else:
        ctx.record_note(f"scan_check: {len(rows) - len(todo)} of {len(rows)} listed things done"
                        + (f". To build: {', '.join(todo)}" if todo else ""))
    doc = json.loads((base / "place.json").read_text(encoding="utf-8"))
    seen = set(json.loads(scene.get(SEEN_KEY, "[]")))
    views = [f"scan#{i}" for i in range(1, 5)] + [
        f"scan@{re.sub(r'[^A-Za-z0-9_]+', '_', o['name'])}" for o in doc["objects"]
        if o["kind"] in ("wall", "floor", "ceiling")
    ]
    missed = [v for v in views if v.lower() not in seen]
    if missed:
        ctx.record_note("not looked at yet: " + ", ".join(f"capture(view='{v}')" for v in missed))
    gaps = _unbuilt(scene, base)
    top = gaps[: max(1, min(30, int(n)))]
    if top:
        found = ask(ctx.config, base, do="find", at=[[float(v) for v in g["at"]] for g in top], count=1)["found"]
        ctx.record_note(f"{len(gaps)} places where LiDAR saw something and there is no object, biggest first:")
        for g, f in zip(top, found):
            size = " x ".join(f"{b - a:.2f}" for a, b in zip(g["lo"], g["hi"]))
            span = " ".join(f"{ax} {a:.2f}..{b:.2f}" for ax, a, b in zip("xyz", g["lo"], g["hi"]))
            where = f", see frame {f[0]['frame']} at {f[0]['x']},{f[0]['y']}" if f else ""
            ctx.record_note(f"  {size} m, {span}{where}")
    elif (base / "scan" / "cloud.npz").is_file():
        ctx.record_note("every larger group of LiDAR points has an object")
    ctx.record_note("LiDAR cannot find flat things (trim, pictures, switches, lights): check those in the scan@ views")
