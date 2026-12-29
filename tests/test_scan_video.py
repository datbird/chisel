"""Video paths against rendered rooms with known camera paths. Slow: Blender renders and COLMAP solves."""
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pycolmap")
pytest.importorskip("PIL")

import scan_render  # noqa: E402
from chisel_scan.cli import main  # noqa: E402
from scan_eval import evaluate  # noqa: E402
from scan_package import column_major  # noqa: E402
from scan_synth import ROOMS  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not (scan_render.blender() and shutil.which("ffmpeg")),
                                                   reason="needs Blender and ffmpeg")]
NOISY = {"degrade": "gblur=sigma=0.8,noise=alls=10:allf=t", "crf": 28}
CASES = {
    "plain": {"room": ROOMS["plain"]},
    "noisy": {"room": ROOMS["turned"], **NOISY},
    "cluttered": {"room": ROOMS["cluttered"]},
    "partial": {"room": ROOMS["tall"], "sweep": 0.5, "frames": 60},
    "plain_walls": {"room": ROOMS["plain"], "plain_walls": True},
}


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    """Set CHISEL_SCAN_CACHE to keep renders between runs."""
    keep = os.environ.get("CHISEL_SCAN_CACHE")
    return Path(keep) if keep else tmp_path_factory.mktemp("scan")


def solve(work, name, *extra, source=None):
    video, room, poses, K = scan_render.render(CASES[name], work / name)
    out = work / name / ("out" if source is None else "out-" + source.stem)
    shutil.rmtree(out, ignore_errors=True)
    code = main(["solve", str(source or video), "-o", str(out), *map(str, extra)])
    return code, out, room, poses, K


def report(name, result):
    print(name, json.dumps(result))
    log = os.environ.get("CHISEL_SCAN_REPORT")
    if log:
        with open(log, "a") as fh:
            fh.write(json.dumps({"case": name, **result}) + "\n")


def floor_mark(room, poses, K, frame=0, length=1.2):
    """Pixels of two floor points a known distance apart that the camera really sees."""
    M = poses[frame]
    fx, fy, cx, cy = K

    def pixel(p):
        q = (p - M[:3, 3]) @ M[:3, :3]
        uv = np.array([fx * q[0] / -q[2] + cx, cy - fy * q[1] / -q[2]])
        d = p - M[:3, 3]
        t = room.cast(M[:3, 3], d[None] / np.linalg.norm(d))[0][0]
        ok = q[2] < 0 and 0 < uv[0] < 2 * cx and 0 < uv[1] < 2 * cy and abs(t - np.linalg.norm(d)) < 0.02
        return uv if ok else None

    rng = np.random.default_rng(1)
    for _ in range(3000):
        a = room.world([rng.uniform(-room.w / 2, room.w / 2), rng.uniform(-room.d / 2, room.d / 2), 0])
        turn = rng.uniform(0, 2 * math.pi)
        b = a + length * np.array([math.cos(turn), math.sin(turn), 0])
        pa, pb = pixel(a), pixel(b)
        if pa is not None and pb is not None and np.linalg.norm(pa - pb) > 150:
            return f"floor mark={length}@{pa[0]:.0f},{pa[1]:.0f},{pb[0]:.0f},{pb[1]:.0f},{frame}"
    raise AssertionError("no floor in view")


@pytest.mark.parametrize("name", ["plain", "noisy", "cluttered", "partial"])
def test_video(work, name):
    video, room, poses, K = scan_render.render(CASES[name], work / name)
    code, out, *_ = solve(work, name, "--known", floor_mark(room, poses, K))
    assert code == 0
    r = evaluate(out / "place.json", room, poses, register=True)
    report("video " + name, r)
    assert r["scale"]["known"] and r["source"] == "video"
    assert r["cam_pos_cm"][0] < 5 and r["cam_rot_deg"] < 1
    assert abs(r["height_cm"]) < 8
    seen = [(o, l) for o, l, v in zip(r["wall_offset_cm"], r["wall_length_cm"], r["wall_levels"]) if v == "measured"]
    assert seen and max(o for o, _ in seen) < 6 and max(l for _, l in seen) < 15
    # nothing called measured may be far off
    for size, level in zip(r["box_size_cm"], r["box_levels"]):
        assert level != "measured" or size < 20


def test_video_without_a_known_size(work):
    code, out, *_ = solve(work, "plain")
    assert code == 0
    doc = json.loads((out / "place.json").read_text())
    assert doc["scale"]["known"] is False and any("relative" in w for w in doc["warnings"])


def test_plain_walls_do_not_claim_what_was_not_seen(work):
    video, room, poses, K = scan_render.render(CASES["plain_walls"], work / "plain_walls")
    code, out, *_ = solve(work, "plain_walls", "--known", floor_mark(room, poses, K))
    r = evaluate(out / "place.json", room, poses, register=True) if code == 0 else {"failed": True}
    report("video plain_walls", r)
    # plain walls give video nothing to hold on to: failing with a reason is fine, a confident wrong room is not
    if code == 0:
        for off, level in zip(r["wall_offset_cm"], r["wall_levels"]):
            assert level != "measured" or off < 8
        assert all(level != "measured" or size < 20 for size, level in zip(r["box_size_cm"], r["box_levels"]))


def _package(folder, video, poses, K):
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(video, folder / "video.mov")
    (folder / "manifest.json").write_text(json.dumps({"format": "chisel-capture", "version": 1, "mode": "video"}))
    (folder / "poses.jsonl").write_text("".join(json.dumps({
        "frame": i, "t": i / 30, "transform": column_major(M), "intrinsics": K, "width": 960, "height": 720,
        "tracking": "normal"}) + "\n" for i, M in enumerate(poses)))
    return folder


def test_video_with_arkit_poses(work):
    video, room, poses, K = scan_render.render(CASES["cluttered"], work / "cluttered")
    pkg = _package(work / "cluttered" / "pkg", video, poses, K)
    code, out, *_ = solve(work, "cluttered", source=pkg)
    assert code == 0
    r = evaluate(out / "place.json", room, poses)
    report("arkit-video cluttered", r)
    assert r["source"] == "arkit-video" and r["cam_pos_cm"][1] < 3 and abs(r["height_cm"]) < 4
    seen = [o for o, v in zip(r["wall_offset_cm"], r["wall_levels"]) if v == "measured"]
    assert seen and max(seen) < 4
