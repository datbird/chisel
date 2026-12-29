"""Plane and box fitting against rooms with known sizes."""
import numpy as np
import pytest

from chisel_scan.fit import fit_room
from scan_synth import ROOMS, Room, match_boxes, match_walls


def check(room, res, wall=0.03, length=0.08, height=0.03, box=0.09, size=0.12):
    assert abs(res["height"] - room.h) < height
    for found in match_walls(room, res["objects"]):
        assert found is not None, "a wall is missing"
        assert found[0] < wall and found[1] < length, found[:2]
    got = [o for o in res["objects"] if o["kind"] == "box"]
    assert len(got) == len(room.boxes), [o["size"] for o in got]
    for found in match_boxes(room, res["objects"]):
        assert found[0] < box and found[1] < size, found


@pytest.mark.parametrize("name", list(ROOMS))
def test_rooms(name):
    room = Room(**ROOMS[name])
    res = fit_room(room.cloud())
    check(room, res)
    for o in res["objects"]:
        assert o["evidence"]["level"] != "measured" or "err_cm" in o["evidence"]


@pytest.mark.parametrize("seed", [3, 4])
def test_noise_and_outliers(seed):
    room = Room(**ROOMS["turned"])
    res = fit_room(room.cloud(noise=0.015, outliers=0.02, seed=seed))
    check(room, res, wall=0.05, length=0.15, height=0.05, box=0.12, size=0.16)


def test_missing_wall_is_a_guess():
    room = Room(**ROOMS["plain"])
    res = fit_room(room.cloud(drop_walls=("east",)))
    levels = [o["evidence"]["level"] for o in res["objects"] if o["kind"] == "wall"]
    assert levels.count("guessed") == 1 and len(levels) == 4
    assert any("guess" in w for w in res["warnings"])


def test_no_ceiling():
    room = Room(**ROOMS["plain"])
    res = fit_room(room.cloud(ceiling=False))
    assert next(o for o in res["objects"] if o["kind"] == "ceiling")["evidence"]["level"] == "guessed"
    assert abs(res["height"] - room.h) < 0.05


@pytest.mark.parametrize("up", ["y", "tilted"])
def test_finds_up(up):
    room = Room(**ROOMS["tall"])
    p = room.cloud()
    if up == "y":
        q = p[:, [0, 2, 1]] * [1, 1, -1]
    else:
        a = np.radians(52)
        q = p @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]).T
    res = fit_room(q, up="auto")
    assert abs(res["height"] - room.h) < 0.04
    assert len([o for o in res["objects"] if o["kind"] == "box"]) == len(room.boxes)
    top = sorted(o["size"][2] for o in res["objects"] if o["kind"] == "box")
    assert np.allclose(top, sorted(s[2] for _, s, _ in room.boxes), atol=0.08)


def test_transform_maps_input_to_objects():
    room = Room(**ROOMS["turned"])
    p = room.cloud() + [0, 0, 5]
    res = fit_room(p)
    q = p @ res["transform"][:3, :3].T + res["transform"][:3, 3]
    assert abs(np.percentile(q[:, 2], 8) - 0) < 0.03
    assert np.abs(q[:, :2] - p[:, :2]).max() < 0.15


def test_rejects_junk():
    with pytest.raises(ValueError):
        fit_room(np.zeros((10, 3)))


def test_l_shaped_room_keeps_all_six_walls():
    rng = np.random.default_rng(0)

    def face(o, u, v):
        n = int(600 * np.linalg.norm(u) * np.linalg.norm(v))
        return np.array(o, float) + rng.random((n, 1)) * np.array(u, float) + rng.random((n, 1)) * np.array(v, float)

    poly = [(0, 0), (5, 0), (5, 2.5), (3, 2.5), (3, 4), (0, 4)]
    pts = [face((0, 0, z), (5, 0, 0), (0, 2.5, 0)) for z in (0, 2.5)]
    pts += [face((0, 2.5, z), (3, 0, 0), (0, 1.5, 0)) for z in (0, 2.5)]
    for a, b in zip(poly, poly[1:] + poly[:1]):
        pts.append(face((*a, 0), (b[0] - a[0], b[1] - a[1], 0), (0, 0, 2.5)))
    p = np.vstack(pts)
    res = fit_room(p + rng.normal(0, 0.005, p.shape))
    lengths = sorted(o["size"][0] for o in res["objects"] if o["kind"] == "wall")
    assert np.allclose(lengths, [1.5, 2.0, 2.5, 3.0, 4.0, 5.0], atol=0.03), lengths
    assert not [o for o in res["objects"] if o["kind"] == "box"]


def test_furniture_against_walls_is_not_a_wall():
    room = Room(4.5, 3.5, 2.6, boxes=[(-1.6, 1.45, 1.2, 0.6, 2.0, 0), (1.25, -1.05, 2.0, 1.4, 0.5, 0)])
    check(room, fit_room(room.cloud()))
