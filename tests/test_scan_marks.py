"""Hand-marked points through the bundle solver, on a room with known answers."""
import json
import math
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("PIL")

from chisel_scan.cli import main  # noqa: E402
from scan_eval import evaluate  # noqa: E402
from scan_synth import ROOMS, Room, walk  # noqa: E402

W, H, F = 960, 720, 640.0
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def marks_file(room, poses, rng, noise=1.5):
    """Mark points the way a person would: about 1.5 px of hand error and rough starting guesses."""
    names = ["south", "east", "north", "west"]
    local = [[-room.w / 2, -room.d / 2], [room.w / 2, -room.d / 2], [room.w / 2, room.d / 2], [-room.w / 2, room.d / 2]]
    corners = [room.world([*c, 0]) for c in local]
    truth, points = {}, {}
    for i, n in enumerate(names):
        a, b = corners[i], corners[(i + 1) % 4]
        for level, z, surface in (("low", 0, "floor"), ("top", room.h, "ceiling")):
            truth[f"{n} {level}"] = a + [0, 0, z]
            points[f"{n} {level}"] = {"on": f"{names[i - 1]}+{n}+{surface}"}
        for j in range(16):
            truth[f"{n} {j}"] = a + rng.uniform(0.1, 0.9) * (b - a) + [0, 0, rng.uniform(0.2, room.h - 0.2)]
            points[f"{n} {j}"] = {"on": n}
    c, s, r = room.boxes[0]
    B = np.array([[math.cos(math.radians(r)), -math.sin(math.radians(r))],
                  [math.sin(math.radians(r)), math.cos(math.radians(r))]])
    box = []
    for k, (i, j) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        truth[f"desk {k}"] = np.array([*(c[:2] + B @ [i * s[0] / 2, j * s[1] / 2]), s[2]])
        points[f"desk {k}"] = {}
        box.append(f"desk {k}")
    frames = range(0, len(poses), 4)
    for n, X in truth.items():
        obs = {}
        for f in frames:
            M = poses[f]
            q = (X - M[:3, 3]) @ M[:3, :3]
            if q[2] > -0.3:
                continue
            p = np.array([F * q[0] / -q[2] + W / 2, H / 2 - F * q[1] / -q[2]])
            d = X - M[:3, 3]
            t = room.cast(M[:3, 3], d[None] / np.linalg.norm(d))[0][0]
            if 0 < p[0] < W and 0 < p[1] < H and t > np.linalg.norm(d) - 0.03:
                obs[str(f)] = (p + rng.normal(0, noise, 2)).tolist()
        points[n]["obs"] = obs
    points = {n: p for n, p in points.items() if p["obs"]}
    for n in list(points)[::3]:
        points[n]["init"] = (truth[n] + rng.normal(0, 0.3, 3)).tolist()
    guess = {}
    for f in list(frames)[::4]:
        M = poses[f]
        fw = -M[:3, 2]
        guess[str(f)] = [*(M[:3, 3] + rng.normal(0, 0.3, 3)), math.degrees(math.atan2(fw[1], fw[0])) + rng.normal(0, 8),
                         math.degrees(math.asin(fw[2])) + rng.normal(0, 4)]
    tiles = []
    for f in frames:
        M = poses[f]
        for i in range(-8, 9):
            for j in range(-8, 9):
                X = room.world([0.13 + 0.6 * i, 0.07 + 0.6 * j, 0])
                q = (X - M[:3, 3]) @ M[:3, :3]
                if q[2] > -0.3 or (np.abs(room.local(X)[:2]) > [room.w / 2, room.d / 2]).any():
                    continue
                p = np.array([F * q[0] / -q[2] + W / 2, H / 2 - F * q[1] / -q[2]])
                if 0 < p[0] < W and 0 < p[1] < H and rng.random() < 0.3:
                    tiles.append({"frame": f, "i": i, "j": j, "px": (p + rng.normal(0, noise, 2)).tolist()})
    first = room.world([0.13, 0.07, 0])
    return {"focal_guess": 700, "room": {"names": names, "height": room.h + 0.3,
                                         "corners": [(v[:2] + rng.normal(0, 0.25, 2)).tolist() for v in corners]},
            "points": points, "cameras": guess,
            "grids": [{"surface": "floor", "pitch": 0.6, "origin": (first[:2] + 0.05).tolist(),
                       "angle_deg": room.yaw, "obs": tiles}],
            "boxes": [{"name": "Desk", "points": box}]}


@pytest.mark.parametrize("name,seed", [("plain", 4), ("turned", 5)])
def test_marks(tmp_path, name, seed):
    room = Room(**ROOMS[name])
    poses = walk(room, 90)
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=30:d=3", str(video)],
                   check=True)
    (tmp_path / "marks.json").write_text(json.dumps(marks_file(room, poses, np.random.default_rng(seed))))
    assert main(["solve", str(video), "-o", str(tmp_path / "out"), "--marks", str(tmp_path / "marks.json")]) == 0
    r = evaluate(tmp_path / "out/place.json", room, poses, register=True)
    print("marks", name, json.dumps(r))
    doc = json.loads((tmp_path / "out/place.json").read_text())
    assert doc["source"] == "marks" and doc["scale"]["known"]
    assert max(r["wall_offset_cm"]) < 5 and max(r["wall_length_cm"]) < 5 and abs(r["height_cm"]) < 4
    assert r["cam_pos_cm"][0] < 4 and r["box_center_cm"][0] < 8
