"""Going back to a solved scan: pictures, positions from pixels, color from the video."""
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("PIL")
if not shutil.which("ffmpeg"):
    pytest.skip("needs ffmpeg", allow_module_level=True)

from PIL import Image  # noqa: E402

from chisel_scan import look, place  # noqa: E402
from chisel_scan.cli import main  # noqa: E402
from scan_package import BOX_COLORS, SURFACE_COLORS, capture  # noqa: E402
from scan_synth import ROOMS, Room  # noqa: E402


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """The turned room, solved. Returns the folder, the room, true cameras and the turn into place axes."""
    tmp = tmp_path_factory.mktemp("look")
    room = Room(**ROOMS["turned"])
    pkg, cams = capture(tmp / "a.chiselcap", room, with_roomplan=True)
    assert main(["solve", str(pkg), "-o", str(tmp / "out"), "--max-frames", "12"]) == 0
    a = np.radians(json.loads((tmp / "out/place.json").read_text())["turned"])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return tmp / "out", room, cams, R


def truth(solved, frame, x, y):
    """What a pixel really shows, in place axes: position and surface number."""
    out, room, _, R = solved
    c = look.Scan(out).cam(frame)
    o, d = look.ray(c, x, y)
    t, _, sid = room.cast(R.T @ o, (R.T @ d)[None])
    return o + d * t[0], int(sid[0])


def test_readings_beside_a_spot_are_not_the_spot():
    rng = np.random.default_rng(0)
    ring = rng.uniform(-20, 20, (80, 2))
    assert look._surrounds(ring)
    assert not look._surrounds(ring[ring[:, 1] < -6])               # a ceiling above a TV that gave no reading
    d = np.stack(np.meshgrid(np.arange(-20, 21, 5.0), np.arange(-20, 21, 5.0)), 2).reshape(-1, 2)
    slant = 1 / (0.5 + 0.004 * d[:, 0])                             # a floor running away from the camera
    at, spread = look._depth_at(d[d[:, 0] > -12], slant[d[:, 0] > -12])
    assert abs(at - 2.0) < 1e-3 and spread < 1e-3


def test_every_frame_keeps_its_camera(solved):
    out, _, cams, R = solved
    scan = look.Scan(out)
    assert len(scan.cams) == len(cams) and len(json.loads((out / "place.json").read_text())["cameras"]) <= 12
    for f in (0, 7, 23):
        assert np.allclose(scan.cams[f]["M"][:3, 3], R @ cams[f][:3, 3], atol=1e-3)


def test_points_from_lidar_and_from_frames(solved):
    out = solved[0]
    done = 0
    for f in (3, 12, 21, 30):
        for x, y in ((150, 120), (320, 300), (500, 380)):
            want, _ = truth(solved, f, x, y)
            got = look.ask(out, {"do": "point", "spots": [[f, x, y]]})
            if "warn" in got:                    # it says so at an edge
                continue
            assert np.linalg.norm(np.array(got["pos"]) - want) < 0.04, (f, x, y, got, want)
            done += 1
            seen = [s for s in look.ask(out, {"do": "find", "at": [want.tolist()], "count": 6})["found"][0]]
            assert seen
            for s in seen:                       # the frames it names really show that spot
                back, _ = truth(solved, s["frame"], s["x"], s["y"])
                assert np.linalg.norm(back - want) < 0.12, (s, back, want)
    assert done >= 7
    scan = look.Scan(out)
    want, _ = truth(solved, 12, 320, 300)
    spots = []
    for f in (12, 16, 20, 8):
        px, z = look.project(scan.cam(f), want)
        if z[0] > 0 and 0 < px[0, 0] < 640 and 0 < px[0, 1] < 480:
            spots.append([f, *px[0].tolist()])
    got = look.ask(out, {"do": "point", "spots": spots})
    assert len(spots) >= 2 and np.linalg.norm(np.array(got["pos"]) - want) < 0.005, got
    spots[1][1] = (spots[1][1] + 200) % 640
    assert "not the same thing" in look.ask(out, {"do": "point", "spots": spots})["warn"]
    with pytest.raises(ValueError, match="same place"):
        look.ask(out, {"do": "point", "spots": [spots[0], spots[0]]})
    with pytest.raises(ValueError, match="outside frame"):
        look.ask(out, {"do": "point", "spots": [[12, 900, 100]]})
    with pytest.raises(ValueError, match="nearest"):
        look.ask(out, {"do": "point", "spots": [[999, 10, 10]]})


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_upright_camera_matches_the_turned_picture(k):
    """Turning the picture and the camera together must not move anything."""
    rng = np.random.default_rng(k)
    M = np.eye(4)
    M[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    M[:3, 3] = 1, 2, 3
    raw = {"frame": 0, "matrix": M.tolist(), "intrinsics": [500, 510, 300, 260], "width": 640, "height": 480}
    im = np.zeros((480, 640))
    im[100, 200] = 1
    p = look.unproject(look._upright(raw, 0, 640, 480), [[200.5, 100.5]], np.array([2.0]))
    turned, c = np.rot90(im, k), look._upright(raw, k, 640, 480)
    assert turned.shape == (c["h"], c["w"])
    px, z = look.project(c, p)
    y, x = np.argwhere(turned)[0]
    assert np.allclose(px[0], [x + 0.5, y + 0.5]) and abs(z[0] - 2) < 1e-9


def test_a_phone_held_upright_gives_upright_pictures():
    # ARKit stores the sensor's sideways picture; its right side points down when the phone is upright
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = [0, 0, -1], [1, 0, 0], [0, -1, 0]
    assert look._quarter(M) == 3
    c = look._upright({"frame": 0, "matrix": M.tolist(), "intrinsics": [9, 9, 5, 4], "width": 10, "height": 8}, 3, 10, 8)
    assert np.allclose(c["M"][:3, 1], [0, 0, 1]) and (c["w"], c["h"]) == (8, 10)


def test_pictures(solved, tmp_path):
    out = solved[0]
    dest = tmp_path / "a.png"
    got = look.ask(out, {"do": "frame", "frame": 11, "rect": [100, 50, 420, 290], "size": 600, "dest": str(dest)})
    im = np.asarray(Image.open(dest).convert("RGB"))
    assert (got["width"], got["height"]) == im.shape[1::-1] == (600, 450) and got["full"] == [640, 480]
    # a crop pixel is the full-frame pixel its ruler says, seeking lands on the right frame
    for x, y in ((180, 100), (300, 200), (380, 250)):
        _, sid = truth(solved, 11, x, y)
        want = SURFACE_COLORS[sid] if sid < 6 else BOX_COLORS[(sid - 6) // 6 % len(BOX_COLORS)]
        assert np.abs(im[int((y - 50) / 320 * 600), int((x - 100) / 320 * 600)].astype(int) - want).max() < 40
    got = look.ask(out, {"do": "overview", "page": 1, "size": 800, "dest": str(dest)})
    assert len(got["frames"]) >= 10 and got["pages"] >= 1
    for name in ("top", "front", "Wall_1"):
        assert look.ask(out, {"do": "cloud", "name": name, "size": 400, "dest": str(dest)})["across"] in "xy"
    # a pixel of a LiDAR picture is the point one sees there
    got = look.ask(out, {"do": "cloud", "name": "top", "size": 400, "dest": str(dest)})
    pts, _ = look.Scan(out).cloud()
    want = pts[np.argsort(pts[:, 2])[len(pts) // 2]]
    m = got["map"]
    step = np.dot(m["across"], m["across"])
    x, y = (np.dot(want - m["at"], m[k]) / step for k in ("across", "down"))
    hit = look.ask(out, {"do": "pick", "map": m, "x": x, "y": y})["pos"]
    assert np.hypot(hit[0] - want[0], hit[1] - want[1]) < 0.12, (hit, want)
    big = look.ask(out, {"do": "frame", "frame": 3, "size": 1600, "dest": str(dest)})
    assert big["width"] * big["height"] <= 1.16e6
    with pytest.raises(ValueError, match="there are Wall_1"):
        look.ask(out, {"do": "surface", "name": "Wall_9", "size": 400, "dest": str(dest)})


def test_seeking_gives_the_same_frame_as_decoding_everything(solved, tmp_path):
    from chisel_scan import video
    scan = look.Scan(solved[0])
    clip = scan.root / scan.data["video"]
    full = video.extract(clip, [0, 5, 17, 39], tmp_path, autorotate=False)
    for f, p in full.items():
        look.grab(clip, scan.vt[f], tmp_path / "one.jpg", False)
        a, b = (np.asarray(Image.open(q), float) for q in (p, tmp_path / "one.jpg"))
        assert np.abs(a - b).mean() < 1.0, f


def test_wall_photo_and_ruler(solved, tmp_path):
    out, room, _, R = solved
    doc = json.loads((out / "place.json").read_text())
    dest = tmp_path / "w.png"
    good = 0
    for o in doc["objects"]:
        if o["kind"] != "wall":
            continue
        got = look.ask(out, {"do": "surface", "name": o["name"], "size": 444, "dest": str(dest)})
        im = np.asarray(Image.open(dest).convert("RGB")).astype(int)[18:, 44:]
        i = SURFACE_COLORS[np.abs(SURFACE_COLORS - np.array(o["color"]) * 255).max(1).argmin()]
        lit = im.max(2) > 40
        if got["seen"] > 0.3:
            good += 1
            assert (np.abs(im[lit] - i).max(1) < 60).mean() > 0.6, (o["name"], i)
    assert good >= 2


def test_plane_and_box(solved):
    out, room, _, R = solved
    scan = look.Scan(out)
    found = 0
    for f in range(0, 40, 4):
        c = scan.cam(f)
        for b, (center, size, _) in enumerate(room.boxes):
            top = R @ (np.array(center) + [0, 0, size[2] / 2])
            px, z = look.project(c, top)
            x, y = px[0]
            if not (z[0] > 0 and 90 < x < 550 and 60 < y < 420) or truth(solved, f, x, y)[1] < 6:
                continue
            if np.linalg.norm(truth(solved, f, x, y)[0] - top) > 0.02:
                continue
            got = look.ask(out, {"do": "plane", "frame": f, "pts": [[x - 25, y - 9], [x + 25, y - 9], [x + 25, y + 9], [x - 25, y + 9]]})
            assert np.allclose(got["normal"], [0, 0, 1], atol=0.02) and abs(got["at"][2] - top[2]) < 0.02, got
            box = look.ask(out, {"do": "box", "frame": f, "rect": [x - 20, y - 8, x + 20, y + 8]})
            assert abs(box["hi"][2] - top[2]) < 0.04
            found += 1
    assert found >= 2


def test_paint_puts_the_right_color_on_a_mesh(solved, tmp_path):
    """The floor as a mesh with its UV map mirrored, so a mix-up of axes would show."""
    out, room, _, R = solved
    c = [R @ room.world([x, y, 0]) for x, y in ((-room.w / 2, -room.d / 2), (room.w / 2, -room.d / 2),
                                               (room.w / 2, room.d / 2), (-room.w / 2, room.d / 2))]
    uv = [(1, 0), (0, 0), (0, 1), (1, 1)]
    pick = [[0, 1, 2], [0, 2, 3]]
    np.savez(tmp_path / "m.npz", tri=np.array([[c[i] for i in t] for t in pick]), normal=np.array([[0, 0, 1.0]] * 2),
             uv=np.array([[uv[i] for i in t] for t in pick], float))
    got = look.ask(out, {"do": "paint", "mesh": str(tmp_path / "m.npz"), "dest": str(tmp_path / "m.png"), "res": 128})
    assert got["seen"] > 0.4, got
    im = np.asarray(Image.open(tmp_path / "m.png")).astype(int)
    from collections import Counter
    _, sid = truth(solved, *_floor_pixel(solved))
    want = SURFACE_COLORS[sid]
    near = np.abs(im - want).max(2) < 60
    assert near.mean() > 0.5, Counter(map(tuple, (im // 40).reshape(-1, 3))).most_common(4)


def _floor_pixel(solved):
    for f in range(40):
        for x, y in ((320, 460), (100, 460), (560, 460)):
            p, sid = truth(solved, f, x, y)
            if abs(p[2]) < 1e-6 and sid < 6:
                return f, x, y
    raise AssertionError("no frame shows the floor")


def test_old_places_say_what_to_do(tmp_path, capsys, monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO('{"do":"overview"}'))
    assert main(["ask", str(tmp_path)]) == 1
    line = json.loads(capsys.readouterr().out)
    assert not line["ok"] and "solve the capture or video again" in line["error"]


def test_square_up_turns_everything_together():
    ev = place.evidence("guessed", "x")
    doc = {"objects": [place.obj("W", "wall", [1, 0, 1], [4, .1, 2], 73.0, ev)],
           "cameras": [{"matrix": np.eye(4).tolist()}]}
    R = place.square_up(doc)
    assert doc["objects"][0]["rot_z"] == 90 and doc["turned"] == 17
    assert np.allclose(doc["objects"][0]["center"], R @ [1, 0, 1], atol=1e-3)
    assert np.allclose(np.array(doc["cameras"][0]["matrix"])[:3, :3], R)
    assert place.square_up({"objects": [], "cameras": []}) is None
