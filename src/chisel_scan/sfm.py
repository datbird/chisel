"""Cameras and sparse points with pycolmap, or a colmap/glomap binary when pycolmap is missing."""
import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np

from . import geom

THREADS = 4


def backend():
    try:
        import pycolmap  # noqa: F401
        return "pycolmap"
    except ImportError:
        pass
    if shutil.which("colmap"):
        return "colmap"
    raise RuntimeError("video solving needs pycolmap (pip install 'chisel-mcp[scan]') or a colmap binary; "
                       "or supply --marks")


def _run(*args):
    r = subprocess.run(list(map(str, args)), capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{args[0]} {args[1]} failed: {r.stderr.strip()[-300:]}")


def match(images, db, sequential):
    """SIFT features and matches into a COLMAP database. Long videos match neighbors plus a few
    far pairs, which closes loops without comparing everything with everything."""
    db = Path(db)
    db.unlink(missing_ok=True)
    if backend() == "pycolmap":
        import pycolmap
        pycolmap.logging.minloglevel = 2
        ex = pycolmap.FeatureExtractionOptions()
        ex.num_threads, ex.use_gpu = THREADS, False
        ex.sift.peak_threshold = 0.004   # indoor surfaces are low contrast
        ex.sift.max_num_features = 3000
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_RADIAL"
        pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                                  extraction_options=ex, device=pycolmap.Device.cpu)
        mo = pycolmap.FeatureMatchingOptions()
        mo.num_threads, mo.use_gpu = THREADS, False
        if sequential:
            po = pycolmap.SequentialPairingOptions()
            po.overlap, po.quadratic_overlap = 8, True
            pycolmap.match_sequential(db, matching_options=mo, pairing_options=po, device=pycolmap.Device.cpu)
            names = sorted(f.name for f in Path(images).glob("*.jpg"))
            far = names[::max(1, len(names) // 14)]
            listing = db.with_suffix(".pairs")
            listing.write_text("".join(f"{a} {b}\n" for i, a in enumerate(far) for b in far[i + 1:]))
            io = pycolmap.ImportedPairingOptions()
            io.match_list_path = str(listing)
            pycolmap.match_image_pairs(db, matching_options=mo, pairing_options=io, device=pycolmap.Device.cpu)
        else:
            pycolmap.match_exhaustive(db, matching_options=mo, device=pycolmap.Device.cpu)
    else:
        _run("colmap", "feature_extractor", "--database_path", db, "--image_path", images,
             "--ImageReader.single_camera", 1, "--ImageReader.camera_model", "SIMPLE_RADIAL",
             "--SiftExtraction.use_gpu", 0, "--SiftExtraction.num_threads", THREADS,
             "--SiftExtraction.max_num_features", 3000)
        _run("colmap", "sequential_matcher" if sequential else "exhaustive_matcher", "--database_path", db,
             "--SiftMatching.use_gpu", 0, "--SiftMatching.num_threads", THREADS)


def reconstruct(images, db, work):
    """Run the mapper. Returns {name: (R, t, (f, cx, cy, k1))} (world to camera), points, errors, lengths."""
    out = Path(work) / "sparse"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    if backend() == "pycolmap":
        import pycolmap
        opts = pycolmap.IncrementalPipelineOptions()
        opts.num_threads, opts.random_seed = THREADS, 0
        models = pycolmap.incremental_mapping(db, images, out, options=opts)
        if not models:
            return {}, np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        best = max(models.values(), key=lambda m: m.num_reg_images())
        txt = out / "txt"
        txt.mkdir()
        best.write_text(str(txt))
    else:
        if shutil.which("glomap"):
            _run("glomap", "mapper", "--database_path", db, "--image_path", images, "--output_path", out)
        else:
            _run("colmap", "mapper", "--database_path", db, "--image_path", images, "--output_path", out,
                 "--Mapper.num_threads", THREADS)
        models = [d for d in out.iterdir() if d.is_dir()]
        if not models:
            return {}, np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        txt = out / "txt"
        txt.mkdir()
        best = max(models, key=lambda d: (d / "images.bin").stat().st_size)
        _run("colmap", "model_converter", "--input_path", best, "--output_path", txt, "--output_type", "TXT")
    return read_text_model(txt)


def _rows(path):
    return [ln for ln in Path(path).read_text().split("\n") if not ln.startswith("#")]


def quat_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_text_model(txt):
    cams = {}
    for ln in _rows(txt / "cameras.txt"):
        w = ln.split()
        if w:
            p = [float(v) for v in w[4:]]
            cams[int(w[0])] = (p[0], p[1], p[2], p[3] if len(p) > 3 else 0.0)
    views = {}
    rows = _rows(txt / "images.txt")
    for ln in rows[::2]:       # every image is a pose line then a points line
        w = ln.split()
        if w:
            views[w[9]] = (quat_matrix(*map(float, w[1:5])), np.array(w[5:8], float), cams[int(w[8])])
    pts, err, length = [], [], []
    for ln in _rows(txt / "points3D.txt"):
        w = ln.split()
        if w:
            pts.append(w[1:4])
            err.append(w[7])
            length.append((len(w) - 8) // 2)
    return views, np.array(pts, float).reshape(-1, 3), np.array(err, float), np.array(length)


def read_matches(db):
    """Keypoints per image name and verified matches from a COLMAP database."""
    con = sqlite3.connect(db)
    names = dict(con.execute("select image_id, name from images"))
    keys = {names[i]: np.frombuffer(d, np.float32).reshape(r, c)[:, :2].astype(float)
            for i, r, c, d in con.execute("select image_id, rows, cols, data from keypoints") if d}
    pairs = []
    for pid, r, data in con.execute("select pair_id, rows, data from two_view_geometries"):
        if r and data:
            b = pid % 2147483647
            pairs.append((names[(pid - b) // 2147483647], names[b], np.frombuffer(data, np.uint32).reshape(r, 2)))
    con.close()
    return keys, pairs


def triangulate(keys, pairs, cams, max_px=4.0):
    """Points from cameras that are already known. cams: {name: (camera-to-world, fx, fy, cx, cy)}."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, m in pairs:
        if a in cams and b in cams:
            for i, j in m:
                parent[find((a, int(i)))] = find((b, int(j)))
    tracks = {}
    for node in list(parent):
        tracks.setdefault(find(node), []).append(node)
    pts, errs, lengths = [], [], []
    for obs in tracks.values():
        if len(obs) < 3 or len({n for n, _ in obs}) != len(obs):
            continue
        o, d = [], []
        for name, i in obs:
            M, fx, fy, cx, cy = cams[name]
            u, v = keys[name][i]
            o.append(M[:3, 3])
            d.append(M[:3, :3] @ [(u - cx) / fx, -(v - cy) / fy, -1.0])
        o, d = np.array(o), geom.unit(np.array(d))
        use = np.ones(len(obs), bool)
        X = None
        for _ in range(3):
            P = np.eye(3) - d[use][:, :, None] * d[use][:, None, :]
            X = np.linalg.solve(P.sum(0) + 1e-9 * np.eye(3), (P @ o[use][:, :, None]).sum(0))[:, 0]
            e = np.full(len(obs), 1e9)
            for k, (name, i) in enumerate(obs):
                M, fx, fy, cx, cy = cams[name]
                q = (X - M[:3, 3]) @ M[:3, :3]
                if q[2] < -0.05:
                    e[k] = np.hypot(fx * q[0] / -q[2] + cx - keys[name][i][0], cy - fy * q[1] / -q[2] - keys[name][i][1])
            use = e < max(max_px, 2.5 * np.median(e[e < 1e9]) if (e < 1e9).any() else 0)
            use &= e < 3 * max_px
            if use.sum() < 3:
                break
        if use.sum() < 3 or e[use].mean() > max_px:
            continue
        if (d[use] @ d[use].T).min() > np.cos(np.radians(2.5)):
            continue
        pts.append(X)
        errs.append(e[use].mean())
        lengths.append(use.sum())
    return np.array(pts).reshape(-1, 3), np.array(errs), np.array(lengths)


def undistort(path, f, cx, cy, k1):
    """Rewrite an image as a pinhole one with the same focal length."""
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGB"), np.float32)
    h, w = img.shape[:2]
    x, y = np.meshgrid((np.arange(w) + 0.5 - cx) / f, (np.arange(h) + 0.5 - cy) / f)
    k = 1 + k1 * (x * x + y * y)
    u = np.clip(x * k * f + cx - 0.5, 0, w - 1.001)
    v = np.clip(y * k * f + cy - 0.5, 0, h - 1.001)
    u0, v0 = u.astype(int), v.astype(int)
    a, b = (u - u0)[..., None], (v - v0)[..., None]
    out = (img[v0, u0] * (1 - a) * (1 - b) + img[v0, u0 + 1] * a * (1 - b)
           + img[v0 + 1, u0] * (1 - a) * b + img[v0 + 1, u0 + 1] * a * b)
    Image.fromarray(out.round().astype(np.uint8)).save(path, quality=94)
