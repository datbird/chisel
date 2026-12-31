"""Pick the best path for an input and write place.json with its side files."""
import json
import shutil
from pathlib import Path

import numpy as np

from . import color, geom, io3d, known, look, place, roomplan, sfm, video
from .capture import Capture
from .fit import find_levels, fit_room

CAMERA_HEIGHT = 1.45      # provisional scale for video: a phone held at about this height
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm"}
CLOUD_EXT = {".ply", ".obj", ".npz"}


def _transform_cameras(cameras, M, scale=1.0):
    for c in cameras:
        C = np.array(c["matrix"])
        C[:3, 3] *= scale
        c["matrix"] = np.round(M @ C, 6).tolist()


def _save_points(out, points, colors=None, cameras=()):
    if len(points) > 200000:
        pick = np.linspace(0, len(points) - 1, 200000).astype(int)
        points, colors = points[pick], None if colors is None else colors[pick]
    if colors is None and cameras:
        colors = color.sample(points, cameras, out)
        colors = np.nan_to_num(colors, nan=0.5)
    io3d.write_ply(out / "points.ply", points, colors)
    return "points.ply"


def _capture_cameras(cap, out, max_frames, note, warnings, extra=()):
    """Cameras from poses.jsonl, with sharp frames written beside them when there is a video."""
    poses = sorted(f for f, p in cap.poses.items() if p.get("tracking", "normal") != "none")
    if not poses:
        warnings.append("no usable camera poses in the capture")
        return []
    if cap.video is None:
        return [cap.camera(f) for f in poses]
    note("extracting frames", 15)
    info = video.probe(cap.video)
    scores = video.sharpness(cap.video, info, autorotate=False)
    frames, blurred = video.choose(scores, max_frames, poses)
    if blurred:
        warnings.append(f"{blurred} blurred frames skipped")
    got = video.extract(cap.video, [*frames, *[f for f in extra if f in cap.poses]], out / "frames",
                        autorotate=False, long_side=1600)
    from PIL import Image
    return [cap.camera(f, f"frames/{f:06d}.jpg", Image.open(p).size) for f, p in got.items()]


def _source_size(cap):
    p = next(iter(cap.poses.values()))
    return p["width"], p["height"]


def _copy_model(cap, out):
    if cap.model is None:
        return None
    shutil.copy(cap.model, out / "model.usdz")
    return "model.usdz"


def _check_known(doc, knowns, size):
    """With true scale already set, a known size is only a cross-check."""
    if not knowns:
        return
    try:
        s, _, _ = known.scale_factor(doc, knowns, size)
        if abs(s - 1) > 0.05:
            doc["warnings"].append(f"the known size disagrees with the scan by {abs(s - 1) * 100:.0f}%; scan kept")
    except ValueError as e:
        doc["warnings"].append(str(e))


def solve_roomplan(room, out, note, cap=None, max_frames=60, knowns=()):
    note("reading RoomPlan", 10)
    objects, floor, warnings = roomplan.parse(room)
    cameras, points_file = [], None
    drop = np.eye(4)
    drop[2, 3] = -floor
    if cap is not None:
        warnings += cap.manifest.get("warnings", [])
        if cap.depth and cap.poses:
            note("checking against depth", 40)
            pts = cap.fuse() - [0, 0, floor]
            roomplan.verify(objects, pts)
            points_file = _save_points(out, pts)
        cameras = _capture_cameras(cap, out, max_frames, note, warnings, [k["frame"] for k in knowns if "p" in k])
        _transform_cameras(cameras, drop)
    doc = place.make("roomplan", True, "LiDAR", 1.0, objects, cameras, warnings, points=points_file,
                     model=None if cap is None else _copy_model(cap, out))
    if cameras and any(c.get("image") for c in cameras):
        note("sampling colors", 80)
        color.apply(doc, out)
        _check_known(doc, knowns, _source_size(cap))
    return doc


def _fit_doc(source, res, cameras, out, note, points, colors, scale_known, scale_src, err_pct, warnings, **extra):
    note("sampling colors", 80)
    if cameras and res["walls"] < 2:
        warnings = warnings + ["the room shape was not recovered (fewer than two walls): do not trust this result"]
        for o in res["objects"]:
            if o["kind"] != "floor":
                o["evidence"]["level"] = "guessed"
    doc = place.make(source, scale_known, scale_src, err_pct, res["objects"], cameras,
                     warnings + res["warnings"], **extra)
    M = res["transform"]
    moved = points @ M[:3, :3].T + M[:3, 3]
    doc["points"] = _save_points(out, moved, colors, cameras)
    if any(c.get("image") for c in cameras):
        color.apply(doc, out)
    return doc


def solve_cloud(path, out, note, up="auto", knowns=()):
    note("reading points", 10)
    pts, normals, colors = io3d.read(path)
    note("fitting planes and boxes", 40)
    res = fit_room(pts, normals, colors, up=up)
    doc = _fit_doc("mesh", res, [], out, note, pts, colors, True, "file units taken as meters", 2.0, [])
    if knowns:
        s, err, src = known.scale_factor(doc, knowns, (1, 1))
        place.scale_place(doc, s)
        doc["scale"] = {"known": True, "source": src, "error_pct": round(err, 2)}
        p, _, c = io3d.read(out / "points.ply")
        io3d.write_ply(out / "points.ply", p * s, c)
    return doc


def solve_depth(cap, out, note, max_frames=60, knowns=()):
    note("fusing depth maps", 10)
    pts = cap.fuse()
    warnings = list(cap.manifest.get("warnings", []))
    cameras = _capture_cameras(cap, out, max_frames, note, warnings, [k["frame"] for k in knowns if "p" in k])
    inside = np.array([np.array(c["matrix"])[:3, 3] for c in cameras])
    note("fitting planes and boxes", 50)
    res = fit_room(pts, up="z", inside=inside)
    _transform_cameras(cameras, res["transform"])
    doc = _fit_doc("mesh", res, cameras, out, note, pts, None, True, "LiDAR", 1.0, warnings,
                   model=_copy_model(cap, out))
    _check_known(doc, knowns, _source_size(cap))
    return doc


def solve_arkit_video(cap, out, note, max_frames=60, knowns=()):
    warnings = list(cap.manifest.get("warnings", []))
    cameras = _capture_cameras(cap, out, max_frames, note, warnings, [k["frame"] for k in knowns if "p" in k])
    if len(cameras) < 3:
        raise ValueError("fewer than 3 posed frames: nothing to triangulate")
    note("matching features", 30)
    names, cams = [], {}
    for c in cameras:
        name = Path(c["image"]).name
        names.append(name)
        cams[name] = (np.array(c["matrix"]), *c["intrinsics"])
    db = out / "work" / "match.db"
    db.parent.mkdir(exist_ok=True)
    sfm.match(out / "frames", db, sequential=len(cameras) > 30)
    note("triangulating", 60)
    pts, err, length = sfm.triangulate(*sfm.read_matches(db), cams)
    if len(pts) < 100:
        raise ValueError(f"only {len(pts)} points triangulated: surfaces are too plain or the camera barely moved")
    inside = np.array([np.array(c["matrix"])[:3, 3] for c in cameras])
    note("fitting planes and boxes", 70)
    res = fit_room(pts, up="z", inside=inside, sparse=True, err_floor_cm=2.0)
    _transform_cameras(cameras, res["transform"])
    warnings.append("geometry is from sparse video points: plain surfaces may be missing")
    doc = _fit_doc("arkit-video", res, cameras, out, note, pts, None, True, "ARKit camera poses", 2.0, warnings,
                   model=_copy_model(cap, out))
    _check_known(doc, knowns, _source_size(cap))
    return doc


def _provisional_floor(points, cams, up):
    """Height of the floor along `up`: the lowest well-populated level under the cameras."""
    h = points @ up
    cam = cams @ up
    below = h[h < np.median(cam)]
    if len(below) < 30:
        raise ValueError("nothing was seen below the camera: film the floor too")
    span = np.percentile(h, 98) - np.percentile(h, 2)
    hist, edges = np.histogram(below, bins=np.arange(np.percentile(below, 0.5), below.max() + span / 100, span / 100))
    i = int(np.argmax(hist >= 0.3 * hist.max()))
    i += int(np.argmax(hist[i:i + 3]))
    return (edges[i] + edges[i + 1]) / 2


def solve_video(path, out, note, max_frames=60, knowns=()):
    sfm.backend()
    note("extracting sharp frames", 5)
    info = video.probe(path)
    scores = video.sharpness(path, info)
    frames, blurred = video.choose(scores, max_frames)
    warnings = [f"{blurred} blurred frames skipped"] if blurred else []
    forced = [k["frame"] for k in knowns if "p" in k and k["frame"] < len(scores)]
    shutil.rmtree(out / "frames", ignore_errors=True)
    got = video.extract(path, frames + forced, out / "frames", long_side=1600)
    if len(got) < 8:
        raise ValueError(f"only {len(got)} usable frames: the video is too short or too blurred")
    note(f"matching features in {len(got)} frames", 15)
    work = out / "work"
    work.mkdir(exist_ok=True)
    sfm.match(out / "frames", work / "match.db", sequential=len(got) > 30)
    note("solving cameras", 45)
    views, pts, err, length = sfm.reconstruct(out / "frames", work / "match.db", work)
    failed = sorted(f for f in got if f"{f:06d}.jpg" not in views)
    if len(views) < 5 or len(pts) < 100:
        raise ValueError(f"automatic solve failed: {len(views)} of {len(got)} frames, {len(pts)} points. "
                         f"Failed frames: {failed[:30]}. Use --marks (see `chisel-scan grid`), or film again "
                         "slowly, moving sideways, with textured things in view")
    if failed:
        warnings.append(f"automatic solve covers {len(views)} of {len(got)} frames; failed frames: {failed}; "
                        "supply --marks for them")

    from PIL import Image
    cameras, ups, k1 = [], [], 0.0
    for f in sorted(got):
        name = f"{f:06d}.jpg"
        if name not in views:
            continue
        R, t, (focal, cx, cy, k1) = views[name]
        M = np.eye(4)
        M[:3, :3] = R.T @ np.diag([1.0, -1, -1])
        M[:3, 3] = -R.T @ t
        W, H = Image.open(got[f]).size
        if abs(k1) > 1e-4:
            sfm.undistort(got[f], focal, cx, cy, k1)
        cameras.append(place.camera(f, info["times"][f], M, [focal, focal, cx, cy], W, H, image=f"frames/{name}"))
        ups.append(M[:3, 1])

    keep = (length >= 3) & (err < 2.0)
    pts, err = pts[keep], err[keep]
    centers = np.array([np.array(c["matrix"])[:3, 3] for c in cameras])
    up = geom.unit(np.mean(ups, axis=0))
    floor = _provisional_floor(pts, centers, up)
    s = CAMERA_HEIGHT / float(np.median(centers @ up) - floor)
    note("fitting planes and boxes", 70)
    # reprojection error turned into centimeters at a typical 2.5 m
    noise_cm = max(2.0, float(np.median(err)) / cameras[0]["intrinsics"][0] * 250 * 3)
    res = fit_room(pts * s, up=up, inside=centers * s, sparse=True, err_floor_cm=noise_cm)
    _transform_cameras(cameras, res["transform"], s)
    warnings.append("geometry is from sparse video points: plain surfaces may be missing")
    doc = _fit_doc("video", res, cameras, out, note, pts * s, None, False, "none", None, warnings)
    if knowns:
        factor, pct, src = known.scale_factor(doc, knowns, _video_size(info), k1)
        _plausible(doc, factor, src)
        place.scale_place(doc, factor)
        p, _, c = io3d.read(out / "points.ply")
        io3d.write_ply(out / "points.ply", p * factor, c)
        doc["scale"] = {"known": True, "source": src, "error_pct": round(pct, 2)}
        doc["warnings"] = [w for w in doc["warnings"] if "relative" not in w]
    else:
        doc["warnings"].append(f"the scene unit assumes the camera was held {CAMERA_HEIGHT} above the floor")
    return doc


def _manifest_sizes(manifest, knowns, doc_warnings):
    """Sizes noted in the app. Only a room height can be used without pixel points."""
    out = []
    for k in manifest.get("known_sizes", []):
        if any(w in k.get("label", "").lower() for w in ("height", "ceiling")):
            out.append(f"{k['label']}={k['meters']}")
        elif not knowns:
            doc_warnings.append(f"known size {k.get('label')!r} has no pixel points: pass "
                                f"--known \"{k.get('label')}={k.get('meters')}@x1,y1,x2,y2,frame\"")
    return out


def _plausible(doc, factor, src):
    """A known size that puts the camera underground or meters overhead means the geometry is wrong."""
    heights = [c["matrix"][2][3] * factor for c in doc["cameras"]]
    height = float(np.median(heights))
    if not 0.35 <= height <= 2.6:
        raise ValueError(f"{src} would put the camera {height:.1f} m above the floor, so the solve or the marked "
                         "pixels are wrong. Check the pixel points, film more textured surfaces, or use --marks")


def _video_size(info):
    w, h = info["width"], info["height"]
    return (h, w) if abs(info["rotation"]) % 180 == 90 else (w, h)


def solve_marks(path, marks_file, out, note, knowns=()):
    from . import marks
    note("reading marks", 5)
    cfg = json.loads(Path(marks_file).read_text())
    info = video.probe(path)
    cfg.setdefault("image_size", list(_video_size(info)))
    note("bundle solving marks", 20)
    sol, objects, cameras, warnings, _ = marks.run(cfg, info["times"])
    note("extracting frames", 70)
    used = [c["frame"] for c in cameras if c["frame"] < len(info["times"])]
    got = video.extract(path, used, out / "frames")
    for c in cameras:
        if c["frame"] in got:
            c["image"] = f"frames/{c['frame']:06d}.jpg"
            if abs(sol["k1"]) > 1e-4:
                sfm.undistort(got[c["frame"]], sol["f"], c["width"] / 2, c["height"] / 2, sol["k1"])
    src = marks.scale_source(cfg)
    doc = place.make("marks", src is not None, src or "none", 2.0 if src else None, objects, cameras, warnings)
    color.apply(doc, out)
    if knowns:
        factor, pct, name = known.scale_factor(doc, knowns, _video_size(info), sol["k1"])
        place.scale_place(doc, factor)
        doc["scale"] = {"known": True, "source": name, "error_pct": round(pct, 2)}
        doc["warnings"] = [w for w in doc["warnings"] if "relative" not in w]
    return doc


def solve(source, out, note=lambda step, pct: None, known_sizes=(), marks=None, max_frames=60, up="auto"):
    """Solve any supported input into `out`. Returns the path of place.json and the document."""
    source, out = Path(source), Path(out)
    if not source.exists():
        raise ValueError(f"no such input: {source}")
    out.mkdir(parents=True, exist_ok=True)
    knowns = [known.parse(k) for k in known_sizes]
    ext = source.suffix.lower()
    cap = None
    if marks:
        if ext not in VIDEO_EXT:
            raise ValueError("--marks needs a video input")
        doc = solve_marks(source, marks, out, note, knowns)
    elif source.is_dir() or ext in (".chiselcap", ".zip"):
        note("opening capture", 2)
        cap = Capture(source, out)
        if cap.room is not None:
            doc = solve_roomplan(cap.room, out, note, cap, max_frames, knowns)
        elif cap.depth and cap.poses:
            doc = solve_depth(cap, out, note, max_frames, knowns)
        elif cap.video is not None and cap.poses:
            doc = solve_arkit_video(cap, out, note, max_frames, knowns)
        elif cap.video is not None:
            notes = list(cap.manifest.get("warnings", []))
            if not knowns:
                knowns = [known.parse(k) for k in _manifest_sizes(cap.manifest, knowns, notes)]
            doc = solve_video(cap.video, out, note, max_frames, knowns)
            doc["warnings"] += notes
        elif cap.model is not None:
            doc = place.make("mesh", True, "Object Capture", None, [], [],
                             ["subject capture: the model is the whole result"], model=_copy_model(cap, out))
        else:
            raise ValueError("capture has nothing to solve: no room.json, depth, video or model")
    elif ext == ".json":
        doc = solve_roomplan(json.loads(source.read_text()), out, note)
    elif ext in CLOUD_EXT:
        doc = solve_cloud(source, out, note, up, knowns)
    elif ext in VIDEO_EXT:
        doc = solve_video(source, out, note, max_frames, knowns)
    else:
        raise ValueError(f"unsupported input type {ext!r} (USDZ and GLB are imported in Blender)")
    if "model" not in doc:                       # a photogrammetry model keeps the capture's own axes
        turn = place.square_up(doc)
        if turn is not None and "points" in doc:
            p, _, c = io3d.read(out / doc["points"])
            io3d.write_ply(out / doc["points"], p @ turn.T, c)
    note("keeping the scan", 85)
    look.keep(doc, out, cap, source if ext in VIDEO_EXT else None, note)
    note("writing", 95)
    shutil.rmtree(out / "work", ignore_errors=True)
    shutil.rmtree(out / "capture", ignore_errors=True)
    return place.write(out, doc), doc
