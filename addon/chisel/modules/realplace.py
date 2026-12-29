"""Real places: run the scan solver, then rebuild its result as clean Blender objects."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..lang.runtime import BatchContext
from ..vision import load_image_fit
from . import require_flag
from .evidence import set_evidence

_SOLVER_EXTS = {
    ".chiselcap", ".zip", ".json", ".ply", ".npz", ".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm",
}
_MESH_EXTS = {".usdz", ".usd", ".usdc", ".usda", ".glb", ".gltf", ".obj", ".fbx", ".stl"}
_HOLES = ("door", "window", "opening")
_MIN_THICK = 0.01
PLACE_KEY = "chisel_place"
CAMERA_NAME = "PlaceCamera"

_JOBS: dict[str, dict[str, Any]] = {}

# names Apple RoomPlan gives the parts of its USDZ
_ROOMPLAN = re.compile(
    r"^(Wall|Door|Window|Opening|Floor|Storage|Refrigerator|Stove|Bed|Sink|Washer(?:Dryer)?|Toilet"
    r"|Bathtub|Oven|Dishwasher|Table|Sofa|Chair|Fireplace|Television|Stairs)_?\d+(?:\.\d+)?$",
    re.I,
)
_ROOMPLAN_ERR_CM = 5.0


def _solver_command(cfg: Any) -> list[str]:
    custom = str(getattr(cfg, "scan_command", "") or "").strip()
    if custom:
        return [custom]
    exe = "chisel-scan.exe" if os.name == "nt" else "chisel-scan"
    repo = Path(__file__).resolve().parents[3]
    for found in (
        shutil.which("chisel-scan"),
        repo / ".venv" / ("Scripts" if os.name == "nt" else "bin") / exe,
    ):
        if found and Path(found).is_file():
            return [str(found)]
    raise RuntimeError(
        "chisel-scan is not installed. Run: pip install 'chisel-mcp[scan]' "
        "(or set Scan Command in the Chisel preferences)"
    )


def _sample_scene_file(ctx: BatchContext, path: Path, out: Path) -> Path:
    """Turn a mesh scan into a point cloud the solver can fit."""
    objs = _import_mesh_file(path)
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        pts, nrm = [], []
        for obj in objs:
            if obj.type != "MESH":
                continue
            mesh = obj.evaluated_get(depsgraph).to_mesh()
            mesh.transform(obj.matrix_world)
            mesh.calc_loop_triangles()
            n = len(mesh.loop_triangles)
            if n:
                co = np.empty(len(mesh.vertices) * 3, np.float32)
                mesh.vertices.foreach_get("co", co)
                tri = np.empty(n * 3, np.int32)
                mesh.loop_triangles.foreach_get("vertices", tri)
                p, q = _sample_triangles(co.reshape(-1, 3), tri.reshape(-1, 3))
                pts.append(p)
                nrm.append(q)
            obj.evaluated_get(depsgraph).to_mesh_clear()
        if not pts:
            raise ValueError(f"'{path.name}' has no mesh in it")
        out.mkdir(parents=True, exist_ok=True)
        cloud = out / "scan.npz"
        np.savez(cloud, points=np.concatenate(pts), normals=np.concatenate(nrm))
        return cloud
    finally:
        _remove(objs)


def _sample_triangles(co: np.ndarray, tri: np.ndarray, per_m2: float = 900.0) -> tuple[Any, Any]:
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    cross = np.cross(b - a, c - a)
    dbl = np.linalg.norm(cross, axis=1)
    good = dbl > 1e-12
    a, b, c, cross, dbl = a[good], b[good], c[good], cross[good], dbl[good]
    total = float(dbl.sum() / 2)
    count = int(min(400_000, max(5_000, total * per_m2)))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(a), size=count, p=dbl / dbl.sum())
    u, v = rng.random((2, count, 1), dtype=np.float64)
    flip = (u + v) > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    pts = a[pick] + u * (b - a)[pick] + v * (c - a)[pick]
    return pts.astype(np.float32), (cross[pick] / dbl[pick, None]).astype(np.float32)


def _import_mesh_file(path: Path) -> list[Any]:
    before = {o.as_pointer() for o in bpy.data.objects}
    ext = path.suffix.lower()
    if ext.startswith(".usd"):
        bpy.ops.wm.usd_import(filepath=str(path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    bpy.context.view_layer.update()
    return [o for o in bpy.data.objects if o.as_pointer() not in before]


def _remove(objs: list[Any]) -> None:
    datas = {o.data for o in objs if o.data is not None}
    bpy.data.batch_remove(objs)
    bpy.data.batch_remove([d for d in datas if d.users == 0])


def _read_status(job: dict[str, Any]) -> dict[str, Any]:
    out = Path(job["out"])
    status: dict[str, Any] = {"state": "running", "step": "starting"}
    try:
        status.update(json.loads((out / "status.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    code = job["proc"].poll()
    if code is not None:
        if code == 0 and (out / "place.json").is_file():
            status = {"state": "done", "pct": 100}
        else:
            log = Path(job["log"]).read_text(encoding="utf-8", errors="replace").strip()
            tail = log.splitlines()[-1] if log else f"exit code {code}"
            status = {"state": "failed", "error": status.get("error") or tail}
    return status


def op_place_solve(
    ctx: BatchContext,
    path: str,
    known: str | list[str] | None = None,
    marks: str | None = None,
    max_frames: int | None = None,
) -> str:
    """Start solving a scan, capture package or video in the background."""
    require_flag(ctx.config, "module_real_place", "place_solve")
    src = Path(str(path)).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"no such file: {path}")
    ext = src.suffix.lower()
    if not src.is_dir() and ext not in _SOLVER_EXTS | _MESH_EXTS:
        raise ValueError(f"cannot read a place from '{ext}' files")
    if ctx.dry_run:
        ctx.record_note(f"place_solve would solve {src.name}")
        return ""
    if ctx.output_dir is None:
        raise RuntimeError("place_solve needs an output folder")
    cmd = _solver_command(ctx.config)

    stem = re.sub(r"[^A-Za-z0-9]+", "_", src.stem).strip("_") or "place"
    job_id = f"{stem}_{time.strftime('%H%M%S')}"
    n = 2
    while job_id in _JOBS:
        job_id = f"{stem}_{time.strftime('%H%M%S')}_{n}"
        n += 1
    out = Path(ctx.output_dir) / "places" / job_id
    out.mkdir(parents=True, exist_ok=True)
    if ext in _MESH_EXTS:
        src = _sample_scene_file(ctx, src, out)

    cmd += ["solve", str(src), "-o", str(out)]
    if ext in _MESH_EXTS:
        cmd += ["--up", "z"]  # Blender's importers already turned it upright
    for k in [known] if isinstance(known, str) else (known or []):
        cmd += ["--known", str(k)]
    if marks:
        cmd += ["--marks", str(Path(marks).expanduser().resolve())]
    if max_frames:
        cmd += ["--max-frames", str(int(max_frames))]
    log = out / "solve.log"
    # Blender's own Python settings would break the solver's interpreter
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, env=env,
            creationflags=flags,
        )
    _JOBS[job_id] = {"proc": proc, "out": str(out), "log": str(log), "started": time.time()}
    ctx.record_note(f"place_solve started, job '{job_id}'. Poll place_status('{job_id}')")
    return job_id


def _job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(str(job_id))
    if job is None:
        raise ValueError(f"unknown place job '{job_id}'; known: {', '.join(_JOBS) or 'none'}")
    return job


def op_place_status(ctx: BatchContext, job_id: str) -> dict[str, Any]:
    require_flag(ctx.config, "module_real_place", "place_status")
    job = _job(job_id)
    st = _read_status(job)
    parts = [st["state"]]
    if st["state"] == "running":
        parts.append(f"{st.get('step', '')} {st.get('pct', 0):.0f}%")
        parts.append(f"{time.time() - job['started']:.0f}s so far")
    elif st["state"] == "failed":
        parts.append(str(st["error"]))
    else:
        parts.append(f"now place_import('{job_id}')")
    ctx.record_note(f"place '{job_id}' {', '.join(parts)}")
    return st


def _name(raw: Any, used: set[str]) -> str:
    """A name the pipe language can use as a variable."""
    base = re.sub(r"\W+", "_", str(raw)).strip("_") or "Item"
    if base[0].isdigit():
        base = f"Item_{base}"
    name, n = base, 2
    while name in used or name in bpy.data.objects:
        name = f"{base}_{n}"
        n += 1
    used.add(name)
    return name


def _floats(row: dict[str, Any], key: str, count: int) -> list[float]:
    vals = row.get(key)
    if (
        not isinstance(vals, (list, tuple))
        or len(vals) != count
        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
    ):
        raise ValueError(f"place file: '{row.get('name')}' has a bad {key}")
    return [float(v) for v in vals]


def _box_mesh(name: str, size: list[float]) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector(v.co[i] * size[i] for i in range(3))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _wall_mesh(name: str, size: list[float], holes: list[tuple[float, float, float, float]]) -> Any:
    """A wall with clean openings: quads only, cut along the edges of each hole."""
    sx, sy, sz = (s / 2 for s in size)
    xs, zs = {-sx, sx}, {-sz, sz}
    for x0, x1, z0, z1 in holes:
        xs |= {x0, x1}
        zs |= {z0, z1}
    xs, zs = sorted(xs), sorted(zs)
    solid = {}
    for i in range(len(xs) - 1):
        for k in range(len(zs) - 1):
            cx, cz = (xs[i] + xs[i + 1]) / 2, (zs[k] + zs[k + 1]) / 2
            solid[i, k] = not any(a < cx < b and c < cz < d for a, b, c, d in holes)

    bm = bmesh.new()
    verts: dict[tuple[int, int, int], Any] = {}

    def v(i: int, side: int, k: int) -> Any:
        key = (i, side, k)
        if key not in verts:
            verts[key] = bm.verts.new((xs[i], sy * side, zs[k]))
        return verts[key]

    for (i, k), full in solid.items():
        if not full:
            continue
        bm.faces.new((v(i, -1, k), v(i + 1, -1, k), v(i + 1, -1, k + 1), v(i, -1, k + 1)))
        bm.faces.new((v(i, 1, k + 1), v(i + 1, 1, k + 1), v(i + 1, 1, k), v(i, 1, k)))
        if not solid.get((i - 1, k)):
            bm.faces.new((v(i, -1, k), v(i, -1, k + 1), v(i, 1, k + 1), v(i, 1, k)))
        if not solid.get((i + 1, k)):
            bm.faces.new((v(i + 1, 1, k), v(i + 1, 1, k + 1), v(i + 1, -1, k + 1), v(i + 1, -1, k)))
        if not solid.get((i, k - 1)):
            bm.faces.new((v(i, -1, k), v(i, 1, k), v(i + 1, 1, k), v(i + 1, -1, k)))
        if not solid.get((i, k + 1)):
            bm.faces.new((v(i, -1, k + 1), v(i + 1, -1, k + 1), v(i + 1, 1, k + 1), v(i, 1, k + 1)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _hole_in_wall(wall: dict[str, Any], hole: dict[str, Any]) -> tuple[float, float, float, float] | None:
    to_wall = wall["matrix"].inverted()
    mid = to_wall @ hole["matrix"].translation
    hx, hz = wall["size"][0] / 2, wall["size"][2] / 2
    x0, x1 = max(-hx, mid.x - hole["size"][0] / 2), min(hx, mid.x + hole["size"][0] / 2)
    z0, z1 = max(-hz, mid.z - hole["size"][2] / 2), min(hz, mid.z + hole["size"][2] / 2)
    # a door that stops just above the floor line should reach it
    if hole["kind"] != "window" and z0 - -hz < 0.05:
        z0 = -hz
    if x1 - x0 < 0.02 or z1 - z0 < 0.02:
        return None
    return (x0, x1, z0, z1)


def _drop_overlapping(holes: list[Any]) -> list[Any]:
    kept: list[Any] = []
    for h in sorted(holes, key=lambda r: -(r[1] - r[0]) * (r[3] - r[2])):
        if not any(h[0] < k[1] and k[0] < h[1] and h[2] < k[3] and k[2] < h[3] for k in kept):
            kept.append(h)
    return kept


def _material(color: Any, kind: str, category: str) -> Any:
    if color is None:
        return None
    rgb = [max(0.0, min(1.0, float(c))) for c in list(color)[:3]]
    if len(rgb) != 3:
        return None
    name = f"Place_{category or kind}"
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*lin, 1.0)
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.7
    return mat


def _collection(name: str) -> Any:
    scene = bpy.context.scene
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def build_place(ctx: BatchContext, place: dict[str, Any], base: Path) -> list[str]:
    """Create the objects and camera of a place file. Returns the object names."""
    if place.get("format") != "chisel-place":
        raise ValueError("not a Chisel place file")
    if int(place.get("version", 0)) != 1:
        raise ValueError(f"place file version {place.get('version')} is not supported")
    used: set[str] = set()
    rows: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for raw in place.get("objects", []):
        size = [max(_MIN_THICK, s) for s in _floats(raw, "size", 3)]
        row = {
            "raw": raw,
            "kind": str(raw.get("kind", "box")),
            "size": size,
            "matrix": Matrix.Translation(_floats(raw, "center", 3))
            @ Matrix.Rotation(math.radians(float(raw.get("rot_z", 0.0))), 4, "Z"),
            "name": _name(raw.get("name") or raw.get("category") or "Item", used),
        }
        rows.append(row)
        by_name[str(raw.get("name"))] = row

    col = _collection("Place")
    made: list[str] = []
    walls = {id(r): [] for r in rows if r["kind"] == "wall"}
    for r in rows:
        wall = by_name.get(str(r["raw"].get("wall")))
        if r["kind"] in _HOLES and wall is not None and id(wall) in walls:
            hole = _hole_in_wall(wall, r)
            if hole is None:
                ctx.warnings.append(f"{r['name']} does not fit in {wall['name']}, no hole cut")
            else:
                walls[id(wall)].append(hole)

    objs: dict[int, Any] = {}
    for r in rows:
        if r["kind"] == "opening":
            continue
        if r["kind"] == "wall":
            holes = _drop_overlapping(walls[id(r)])
            if len(holes) < len(walls[id(r)]):
                ctx.warnings.append(f"{r['name']} has overlapping openings, kept the larger ones")
            mesh = _wall_mesh(r["name"], r["size"], holes)
        else:
            mesh = _box_mesh(r["name"], r["size"])
        obj = bpy.data.objects.new(r["name"], mesh)
        col.objects.link(obj)
        obj.matrix_world = r["matrix"]
        mat = _material(r["raw"].get("color"), r["kind"], str(r["raw"].get("category") or ""))
        if mat is not None:
            mesh.materials.append(mat)
        if r["raw"].get("category"):
            obj["category"] = str(r["raw"]["category"])
        ev = r["raw"].get("evidence") or {}
        set_evidence(
            obj,
            ev.get("level", "guessed"),
            ev.get("reason") or "no evidence in the place file",
            ev.get("err_cm"),
        )
        objs[id(r)] = obj
        ctx.known_btypes[obj.name] = "solid"
        ctx.record_changed(obj.name)
        made.append(obj.name)
    bpy.context.view_layer.update()
    for r in rows:
        wall = by_name.get(str(r["raw"].get("wall")))
        if r["kind"] in ("door", "window") and wall is not None and id(wall) in objs:
            child, parent = objs[id(r)], objs[id(wall)]
            child.parent = parent
            child.matrix_parent_inverse = parent.matrix_world.inverted()

    if place.get("model"):
        made += _add_model(ctx, _inside(base, place["model"]), col)
    if place.get("cameras"):
        _add_camera(ctx, place["cameras"], col)
    bpy.context.scene[PLACE_KEY] = str(base / "place.json")
    return made


def _inside(base: Path, rel: Any) -> Path:
    """Side files must sit next to the place file."""
    path = (base / str(rel)).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"place file points outside its folder: {rel}")
    return path


def _add_model(ctx: BatchContext, path: Path, col: Any) -> list[str]:
    names = []
    for obj in _import_mesh_file(path):
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        if obj.type == "MESH":
            set_evidence(obj, "estimated", "photogrammetry model from the capture")
            ctx.known_btypes[obj.name] = "asset"
            ctx.record_changed(obj.name)
            names.append(obj.name)
    return names


def _add_camera(ctx: BatchContext, cams: list[dict[str, Any]], col: Any) -> None:
    """One camera that follows the recorded path, with the phone's exposure."""
    scene = bpy.context.scene
    cams = sorted(cams, key=lambda c: int(c["frame"]))
    data = bpy.data.cameras.new(CAMERA_NAME)
    cam = bpy.data.objects.new(CAMERA_NAME, data)
    col.objects.link(cam)
    cam.rotation_mode = "QUATERNION"
    first = cams[0]
    w, h = int(first["width"]), int(first["height"])
    data.sensor_fit = "HORIZONTAL" if w >= h else "VERTICAL"
    data.sensor_width = data.sensor_height = 36.0
    span = max(w, h)
    light = [
        math.log2(c["exposure"] * c["iso"]) for c in cams if c.get("exposure") and c.get("iso")
    ]
    mid = sorted(light)[len(light) // 2] if light else 0.0
    last = None
    for c in cams:
        frame = int(c["frame"])
        loc, quat, _ = Matrix(c["matrix"]).decompose()
        # keep the short way round between keys
        if last is not None and quat.dot(last) < 0:
            quat.negate()
        last = quat
        cam.location, cam.rotation_quaternion = loc, quat
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_quaternion", frame=frame)
        fx, _fy, cx, cy = (float(v) for v in c["intrinsics"])
        data.lens = fx * 36.0 / span
        data.shift_x, data.shift_y = (w / 2 - cx) / span, (cy - h / 2) / span
        for prop in ("lens", "shift_x", "shift_y"):
            data.keyframe_insert(prop, frame=frame)
        if c.get("exposure") and c.get("iso"):
            scene.view_settings.exposure = math.log2(c["exposure"] * c["iso"]) - mid
            scene.keyframe_insert("view_settings.exposure", frame=frame)
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.frame_start, scene.frame_end = int(cams[0]["frame"]), int(cams[-1]["frame"])
    dt = float(cams[-1].get("t", 0)) - float(cams[0].get("t", 0))
    if dt > 0:
        scene.render.fps = max(1, round((scene.frame_end - scene.frame_start) / dt))
    scene.frame_set(scene.frame_start)
    ctx.record_note(f"{CAMERA_NAME} follows {len(cams)} solved frames")


def _roomplan_place(objs: list[Any]) -> dict[str, Any] | None:
    """Read Apple RoomPlan's boxes straight from its USDZ."""
    rows = []
    for obj in objs:
        if obj.type != "MESH":
            continue
        # Blender names a merged prim after its mesh in some versions
        named = obj if _ROOMPLAN.match(obj.name) else obj.data
        found = _ROOMPLAN.match(named.name)
        node, probe = named, obj
        # the mesh can sit under an empty that carries the RoomPlan name
        while found is None and probe.parent is not None:
            probe = probe.parent
            found, node = _ROOMPLAN.match(probe.name), probe
        if found is None:
            continue
        label = found.group(1).lower()
        co = [obj.matrix_world @ v.co for v in obj.data.vertices]
        if not co:
            continue
        rot = _upright_angle(obj, co)
        local = [Matrix.Rotation(-rot, 4, "Z") @ p for p in co]
        lo = Vector(min(p[i] for p in local) for i in range(3))
        hi = Vector(max(p[i] for p in local) for i in range(3))
        size = hi - lo
        center = Matrix.Rotation(rot, 4, "Z") @ ((lo + hi) / 2)
        kind = label if label in ("wall", "door", "window", "opening", "floor") else "box"
        if kind in ("wall", "door", "window", "opening") and size.y > size.x:
            rot += math.pi / 2
            size = Vector((size.y, size.x, size.z))
        rows.append(
            {
                "name": node.name.replace(".", "_"), "kind": kind,
                "category": label if kind == "box" else "",
                "center": list(center), "size": [max(s, _MIN_THICK) for s in size],
                "rot_z": math.degrees(rot),
                "evidence": {
                    "level": "measured",
                    "reason": "RoomPlan LiDAR scan; err_cm is typical, not checked",
                    "err_cm": _ROOMPLAN_ERR_CM,
                },
            }
        )
    if not any(r["kind"] == "wall" for r in rows):
        return None
    _attach_to_walls(rows)
    return {"format": "chisel-place", "version": 1, "source": "roomplan", "objects": rows}


def _upright_angle(obj: Any, co: list[Any]) -> float:
    """Turn about Z that lines the part up with its longest level edge."""
    best, angle = 0.0, 0.0
    for e in obj.data.edges:
        d = co[e.vertices[1]] - co[e.vertices[0]]
        flat = math.hypot(d.x, d.y)
        if flat > best and abs(d.z) < 0.01 * flat:
            best, angle = flat, math.atan2(d.y, d.x)
    return angle


def _attach_to_walls(rows: list[dict[str, Any]]) -> None:
    walls = [r for r in rows if r["kind"] == "wall"]
    for r in rows:
        if r["kind"] not in _HOLES:
            continue
        best = None
        for w in walls:
            turn = Matrix.Rotation(math.radians(w["rot_z"]), 4, "Z")
            local = turn.inverted() @ (Vector(r["center"]) - Vector(w["center"]))
            if abs(local.x) <= w["size"][0] / 2 + 0.05 and abs(local.y) < 0.4:
                skew = abs(math.sin(math.radians(r["rot_z"] - w["rot_z"])))
                if skew < 0.3 and (best is None or abs(local.y) < best[0]):
                    best = (abs(local.y), w["name"])
        if best is not None:
            r["wall"] = best[1]


def op_place_import(ctx: BatchContext, source: str) -> list[str]:
    """Build a solved place, or an Apple RoomPlan USDZ, as clean objects."""
    require_flag(ctx.config, "module_real_place", "place_import")
    if str(source) in _JOBS:
        job = _job(source)
        st = _read_status(job)
        if st["state"] != "done":
            raise RuntimeError(f"place '{source}' is {st['state']}: {st.get('error') or st.get('step')}")
        path = Path(job["out"]) / "place.json"
    else:
        path = Path(str(source)).expanduser().resolve()
        if path.is_dir():
            path = path / "place.json"
        if not path.is_file():
            raise FileNotFoundError(f"no place job or file: {source}")

    if path.suffix.lower().startswith(".usd"):
        objs = _import_mesh_file(path)
        try:
            place = _roomplan_place(objs)
        finally:
            _remove(objs)
        if place is None:
            raise ValueError(f"'{path.name}' is not a RoomPlan room; use place_solve() to fit it")
    else:
        try:
            place = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"'{path.name}' is not a place file: {exc}") from exc
    names = build_place(ctx, place, path.parent)
    levels: dict[str, int] = {}
    for n in names:
        lv = bpy.data.objects[n].get("chisel_evidence", "guessed")
        levels[lv] = levels.get(lv, 0) + 1
    ctx.record_note(
        f"place: {len(names)} objects ({', '.join(f'{v} {k}' for k, v in levels.items())})"
    )
    ctx.warnings += [str(w) for w in place.get("warnings", [])]
    return names


def compare_photo(scene: Any, width: int, height: int) -> tuple[int, int, bytes, int]:
    """The recorded video frame nearest to the current frame, at the render's size."""
    src = scene.get(PLACE_KEY)
    if not src or not Path(src).is_file():
        raise ValueError("compare needs a place built from video; run place_import first")
    place = json.loads(Path(src).read_text(encoding="utf-8"))
    cams = [c for c in place.get("cameras", []) if c.get("image")]
    if not cams:
        raise ValueError("this place has no saved video frames to compare with")
    cam = min(cams, key=lambda c: abs(int(c["frame"]) - scene.frame_current))
    w, h, raw = load_image_fit(_inside(Path(src).parent, cam["image"]), max(width, height))
    if (w, h) != (width, height):
        raise ValueError(f"video frame {cam['image']} does not have the camera's shape")
    return w, h, raw, int(cam["frame"])
