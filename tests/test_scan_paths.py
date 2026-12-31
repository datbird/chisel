"""Each input path end to end, without pycolmap or Blender."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("PIL")

from chisel_scan import io3d, place  # noqa: E402
from chisel_scan.cli import main  # noqa: E402
from scan_eval import evaluate, unturned  # noqa: E402
from scan_package import BOX_COLORS, SURFACE_COLORS, capture, roomplan  # noqa: E402
from scan_synth import ROOMS, Room, match_boxes, match_walls  # noqa: E402

ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def run(capsys, *args):
    code = main([str(a) for a in args])
    line = capsys.readouterr().out.strip().splitlines()[-1]
    return code, json.loads(line)


def check_schema(doc, root):
    assert doc["format"] == "chisel-place" and doc["version"] == 1 and doc["up"] == "z"
    assert doc["source"] in ("roomplan", "mesh", "video", "arkit-video", "marks")
    for o in doc["objects"]:
        assert o["kind"] in ("wall", "floor", "ceiling", "door", "window", "opening", "box")
        assert len(o["center"]) == 3 and len(o["size"]) == 3 and min(o["size"]) > 0
        ev = o["evidence"]
        assert ev["level"] in place.LEVELS and ev["reason"]
        assert ev["level"] != "measured" or ev["err_cm"] > 0
    for c in doc["cameras"]:
        assert np.array(c["matrix"]).shape == (4, 4) and len(c["intrinsics"]) == 4
        assert not c.get("image") or (root / c["image"]).exists()
    for key in ("points", "model"):
        assert key not in doc or (root / doc[key]).exists()


def test_roomplan_alone_says_its_error_is_unchecked(tmp_path, capsys):
    room = Room(**ROOMS["turned"])
    (tmp_path / "room.json").write_text(json.dumps(roomplan(room)))
    code, line = run(capsys, "solve", tmp_path / "room.json", "-o", tmp_path / "out")
    assert code == 0 and line["source"] == "roomplan"
    doc = json.loads((tmp_path / "out/place.json").read_text())
    check_schema(doc, tmp_path / "out")
    for o in doc["objects"]:
        if o["evidence"]["level"] == "measured":
            assert "not checked" in o["evidence"]["reason"] and o["evidence"]["err_cm"] >= 2, o
    doc = unturned(doc)
    for w in match_walls(room, doc["objects"]):
        assert w[0] < 0.002 and w[1] < 0.002
    for b in match_boxes(room, doc["objects"]):
        assert b[0] < 0.002 and b[1] < 0.002
    door = next(o for o in doc["objects"] if o["kind"] == "door")
    assert door["wall"] == "Wall_1" and np.allclose(door["size"][::2], [0.9, 2.0])
    assert json.loads((tmp_path / "out/status.json").read_text())["state"] == "done"


def test_open_plan_floor_covers_the_part_without_walls(tmp_path, capsys):
    """As a real iPhone wrote it: the outline stops at the walls, `dimensions` covers the whole floor."""
    data = roomplan(Room(**ROOMS["plain"]))
    data["floors"] = [{
        "transform": [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        "dimensions": [12, 10, 0],
        "polygonCorners": [[-1, -5, 0], [-1, 5, 0], [6, 5, 0], [6, -5, 0]],
    }]
    (tmp_path / "room.json").write_text(json.dumps(data))
    code, _ = run(capsys, "solve", tmp_path / "room.json", "-o", tmp_path / "out")
    assert code == 0
    doc = json.loads((tmp_path / "out/place.json").read_text())
    for o in doc["objects"]:
        if o["kind"] in ("floor", "ceiling"):
            assert np.allclose(sorted(o["size"][:2]), [10, 12]) and np.allclose(o["center"][:2], 0, atol=1e-6)


@ffmpeg
def test_capture_roomplan_with_depth_becomes_measured(tmp_path, capsys):
    room = Room(**ROOMS["plain"])
    pkg, cams = capture(tmp_path / "a.chiselcap", room, with_roomplan=True)
    code, line = run(capsys, "solve", pkg, "-o", tmp_path / "out", "--max-frames", 20)
    assert code == 0, line
    doc = json.loads((tmp_path / "out/place.json").read_text())
    check_schema(doc, tmp_path / "out")
    walls = [o for o in doc["objects"] if o["kind"] == "wall"]
    assert all(o["evidence"]["level"] == "measured" and o["evidence"]["err_cm"] < 2 for o in walls)
    assert 18 <= line["cameras"] <= 20
    c = unturned(doc)["cameras"][3]
    assert np.allclose(c["matrix"], cams[c["frame"]], atol=1e-4)


@ffmpeg
@pytest.mark.parametrize("name", ["plain", "turned"])
def test_capture_depth_only(tmp_path, capsys, name):
    room = Room(**ROOMS[name])
    pkg, cams = capture(tmp_path / "a.chiselcap", room)
    code, line = run(capsys, "solve", pkg, "-o", tmp_path / "out", "--max-frames", 30)
    assert code == 0, line
    doc = json.loads((tmp_path / "out/place.json").read_text())
    check_schema(doc, tmp_path / "out")
    r = evaluate(tmp_path / "out/place.json", room, cams)
    print(r)
    assert max(r["wall_offset_cm"]) < 4 and max(r["wall_length_cm"]) < 10 and abs(r["height_cm"]) < 4
    assert r["boxes_found"] == r["boxes_true"] and max(r["box_size_cm"]) < 14
    assert r["cam_pos_cm"][1] < 3 and doc["scale"] == {"known": True, "source": "LiDAR", "error_pct": 1.0}
    # colors come from the frames
    colors = [o["color"] for o in doc["objects"] if o["kind"] in ("wall", "box")]
    truth = np.vstack([SURFACE_COLORS, BOX_COLORS]) / 255
    assert all(np.abs(truth - c).max(1).min() < 0.12 for c in colors)


def test_folder_without_anything_to_solve(tmp_path, capsys):
    (tmp_path / "cap").mkdir()
    (tmp_path / "cap/manifest.json").write_text(json.dumps({"format": "chisel-capture", "version": 1}))
    code, line = run(capsys, "solve", tmp_path / "cap", "-o", tmp_path / "out")
    assert code == 1 and "nothing to solve" in line["error"]
    assert json.loads((tmp_path / "out/status.json").read_text())["state"] == "failed"


def _write_obj(path, room):
    """The room as a low-poly Y-up mesh, the way scan apps export."""
    verts, faces = [], []

    def quad(a, u, v):
        for p in (a, a + u, a + u + v, a + v):
            verts.append((p[0], p[2], -p[1]))
        n = len(verts)
        faces.append((n - 3, n - 2, n - 1, n))

    X, Y, Z = room.R[:, 0] * room.w, room.R[:, 1] * room.d, np.array([0, 0, room.h])
    o = room.world([-room.w / 2, -room.d / 2, 0])
    for a, u, v in ((o, X, Y), (o + Z, X, Y), (o, X, Z), (o + Y, X, Z), (o, Y, Z), (o + X, Y, Z)):
        quad(a, u, v)
    for c, s, r in room.boxes:
        from scan_synth import Rz
        B = Rz(r)
        ax = [B[:, 0] * s[0], B[:, 1] * s[1], np.array([0, 0, s[2]])]
        low = c - (ax[0] + ax[1] + ax[2]) / 2
        quad(low + ax[2], ax[0], ax[1])
        for a, u in ((low, ax[0]), (low, ax[1]), (low + ax[0], ax[1]), (low + ax[1], ax[0])):
            quad(a, u, ax[2])
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in verts)
                    + "".join(f"f {a} {b} {c} {d}\n" for a, b, c, d in faces))


@pytest.mark.parametrize("kind", ["ply", "ply-ascii", "npz", "obj"])
def test_cloud_and_mesh_files(tmp_path, capsys, kind):
    room = Room(**ROOMS["tall"])
    pts = room.cloud(density=300)
    if kind == "ply":
        path = tmp_path / "a.ply"
        io3d.write_ply(path, pts, np.full_like(pts, 0.5))
    elif kind == "ply-ascii":
        path = tmp_path / "a.ply"
        path.write_text("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                        "property float z\nend_header\n" % len(pts) + "".join("%f %f %f\n" % tuple(p) for p in pts))
    elif kind == "npz":
        path = tmp_path / "a.npz"
        np.savez(path, points=pts)
    else:
        path = tmp_path / "a.obj"
        _write_obj(path, room)
    code, line = run(capsys, "solve", path, "-o", tmp_path / "out")
    assert code == 0, line
    doc = json.loads((tmp_path / "out/place.json").read_text())
    check_schema(doc, tmp_path / "out")
    top = next(o for o in doc["objects"] if o["kind"] == "ceiling")
    assert abs(top["center"][2] - 0.025 - room.h) < 0.04
    assert sum(o["kind"] == "box" for o in doc["objects"]) == len(room.boxes)
    if kind != "obj":      # the obj mesh is Y up, so its plan is turned relative to the truth
        assert max(w[0] for w in match_walls(room, unturned(doc)["objects"])) < 0.04
    else:
        lengths = sorted(o["size"][0] for o in doc["objects"] if o["kind"] == "wall")
        assert np.allclose(lengths, sorted([room.w, room.w, room.d, room.d]), atol=0.08)


def test_binary_ply_mesh_with_faces(tmp_path):
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
            "property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n")
    body = np.array([0, 0, 0, 2, 0, 0, 2, 3, 0, 0, 3, 0], "<f4").tobytes() + bytes([4]) \
        + np.array([0, 1, 2, 3], "<i4").tobytes()
    (tmp_path / "q.ply").write_bytes(head.encode() + body)
    pts, normals, _ = io3d.read(tmp_path / "q.ply")
    assert len(pts) > 1000 and np.allclose(np.abs(normals[:, 2]), 1) and np.allclose(pts.max(0), [2, 3, 0], atol=0.02)


@pytest.mark.parametrize("args,text", [(["missing.mp4"], "no such input"), (["x.usdz"], "imported in Blender")])
def test_clear_errors(tmp_path, capsys, args, text):
    (tmp_path / "x.usdz").write_bytes(b"0")
    code, line = run(capsys, "solve", tmp_path / args[0], "-o", tmp_path / "out")
    assert code == 1 and text in line["error"]


@ffmpeg
def test_grid(tmp_path, capsys):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x480:d=1:r=10", str(video)], check=True)
    code, line = run(capsys, "grid", video, "--frames", "0,5", "-o", tmp_path / "g")
    assert code == 0 and len(line["images"]) == 2
    code, line = run(capsys, "grid", video, "--frames", "99", "-o", tmp_path / "g")
    assert code == 1 and "outside" in line["error"]


@ffmpeg
def test_blurred_frames_are_skipped(tmp_path):
    from chisel_scan import video
    v = tmp_path / "v.mp4"
    # every third frame of the second half is sharp, the rest of that half is smeared
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x480:d=3:r=10", "-vf",
                    "boxblur=12:enable='gte(n,15)*not(eq(mod(n,3),0))'", str(v)], check=True)
    info = video.probe(v)
    frames, _ = video.choose(video.sharpness(v, info), 10)
    assert all(f < 15 or f % 3 == 0 for f in frames), frames


def test_fit_and_place_need_numpy_only():
    code = ("import sys; sys.modules['PIL'] = None; sys.modules['pycolmap'] = None\n"
            "import chisel_scan.fit, chisel_scan.roomplan, chisel_scan.io3d, chisel_scan.marks")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_known_size_follows_lens_distortion():
    from chisel_scan import known
    cam = place.camera(0, 0, np.eye(4), [500, 500, 320, 240], 640, 480)
    k1 = -0.1
    x, y = 0.4, 0.3
    k = 1 + k1 * (x * x + y * y)
    _, d = known.ray(cam, (320 + 500 * x * k, 240 + 500 * y * k), (640, 480), k1)
    assert np.allclose(d, np.array([x, -y, -1]) / np.linalg.norm([x, y, 1]), atol=1e-6)


def test_known_size_that_cannot_be_right_is_refused():
    from chisel_scan import pipeline
    doc = {"cameras": [{"matrix": np.eye(4).tolist()}]}
    doc["cameras"][0]["matrix"][2][3] = 1.4
    pipeline._plausible(doc, 1.1, "known size")
    with pytest.raises(ValueError, match="above the floor"):
        pipeline._plausible(doc, 9.0, "known size")


def test_known_size_ignores_surfaces_that_were_only_guessed():
    from chisel_scan import known
    cam = place.camera(0, 0, np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.5], [0, 0, 0, 1.0]]),
                       [500, 500, 320, 240], 640, 480)     # looking straight down from 1.5 m
    floor = place.obj("Floor", "floor", [0, 0, -0.05], [9, 9, 0.1], 0, place.evidence("measured", "x", 1))
    ghost = place.obj("Ceiling", "ceiling", [0, 0, 1.2], [9, 9, 0.1], 0, place.evidence("guessed", "x"))
    doc = {"objects": [floor, ghost], "cameras": [cam]}
    s, _, _ = known.scale_factor(doc, [known.parse("tile=0.6@220,240,420,240,0")], (640, 480))
    assert abs(s - 1) < 0.01


def test_a_guessed_ceiling_is_above_the_cameras():
    from chisel_scan.fit import fit_room
    room = Room(**ROOMS["plain"])
    pts = room.cloud(ceiling=False)
    low = pts[pts[:, 2] < 1.2]
    res = fit_room(low, inside=np.array([[0, 0, 1.5]]))
    assert res["height"] > 1.5


@ffmpeg
def test_rotated_phone_video(tmp_path):
    from PIL import Image
    from chisel_scan import video
    flat, turned = tmp_path / "flat.mp4", tmp_path / "turned.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x480:d=1:r=10", str(flat)], check=True)
    r = subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(flat), "-c", "copy", str(turned)])
    if r.returncode:
        pytest.skip("this ffmpeg cannot set a rotation tag")
    info = video.probe(turned)
    assert len(video.sharpness(turned, info)) == 10
    upright = video.extract(turned, [0], tmp_path / "a")[0]
    stored = video.extract(turned, [0], tmp_path / "b", autorotate=False)[0]
    assert Image.open(upright).size == (480, 640) and Image.open(stored).size == (640, 480)
