"""Generated textures: they repeat, have the right colors, and patterns are copied at real size."""
import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from chisel_scan import texture  # noqa: E402


def load(stem, part):
    return np.asarray(Image.open(f"{stem}_{part}.png").convert("RGB"), float)


def joint(im, ax):
    """How much bigger the step over the edge of the tile is than the usual step inside it."""
    d = np.abs(np.diff(im, axis=ax)).mean()
    first, last = np.take(im, 0, ax), np.take(im, -1, ax)
    return np.abs(first - last).mean() / max(d, 0.3)


@pytest.mark.parametrize("kind", [k for k in texture.KINDS if k != "copy"])
def test_every_kind_repeats_and_keeps_its_color(tmp_path, kind):
    want = np.array([120, 90, 70])
    out = texture.make(None, {"kind": kind, "colors": [want.tolist()], "res": 256, "dest": str(tmp_path / "t")})
    color, orm, normal = (load(tmp_path / "t", p) for p in ("color", "orm", "normal"))
    assert color.shape == (256, 256, 3) and out["size"][0] == texture.KINDS[kind][0]
    assert np.abs(np.median(color, (0, 1)) - want).max() < 14, np.median(color, (0, 1))
    assert color.std() > 0.5
    for im in (color, normal):
        assert joint(im, 0) < 2.5 and joint(im, 1) < 2.5, (joint(im, 0), joint(im, 1))
    assert (orm[..., 2] > 250).all() == (kind == "metal")
    length = np.linalg.norm(normal / 127.5 - 1, axis=2)
    assert np.abs(length - 1).max() < 0.03 and normal[..., 2].min() > 127


def test_same_seed_same_texture(tmp_path):
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        texture.make(None, {"kind": "wood", "colors": [[90, 60, 40]], "res": 256, "dest": str(tmp_path / name), "seed": seed})
    a, b, c = (load(tmp_path / n, "color") for n in "abc")
    assert (a == b).all() and np.abs(a - c).mean() > 1


def test_grain_runs_across(tmp_path):
    texture.make(None, {"kind": "wood", "colors": [[90, 60, 40]], "res": 512, "dest": str(tmp_path / "t")})
    im = load(tmp_path / "t", "color").mean(2)
    assert np.abs(np.diff(im, axis=0)).mean() > 2 * np.abs(np.diff(im, axis=1)).mean()


def test_pattern_keeps_its_period():
    x, y = np.meshgrid(np.arange(230), np.arange(170))
    bands = ((x + np.abs(y % 40 - 20)) // 25) % 3                     # chevron: 75 across, 40 down
    im = np.array([[200, 40, 40], [40, 140, 60], [230, 225, 210]], float)[bands]
    im += np.random.default_rng(0).normal(0, 6, im.shape)
    cut = texture.seamless(im)
    assert min(abs(cut.shape[1] - 75 * k) for k in (1, 2, 3)) <= 1 and min(abs(cut.shape[0] - 40 * k) for k in (1, 2, 3, 4)) <= 1
    twice = np.tile(cut, (2, 2, 1))
    h, w = cut.shape[:2]
    seam = np.abs(np.diff(twice[:, w - 1:w + 1], axis=1)).mean()
    assert seam < 1.6 * np.abs(np.diff(twice, axis=1)).mean()


def test_uneven_light_is_taken_out():
    t = np.linspace(0.4, 1.3, 200)[None, :, None]
    im = np.random.default_rng(0).normal([150, 100, 80], 5, (120, 200, 3)) * t
    out = texture.even_light(im)
    assert abs(out[:, 20:60].mean() / out[:, 140:180].mean() - 1) < 0.12
    flat = out.mean((0, 1))
    assert np.allclose(flat / flat.sum(), np.array([150, 100, 80]) / 330, atol=0.02)


def test_clutter_does_not_change_the_color():
    rng = np.random.default_rng(0)
    table = rng.normal([80, 60, 45], 6, (600, 3))
    things = np.vstack([rng.normal([240, 240, 240], 5, (200, 3)), rng.normal([200, 30, 40], 5, (150, 3))])
    dark, mid, light = texture.palette(np.vstack([table, things]), 0.3)
    assert np.abs(mid - [80, 60, 45]).max() < 5 and light.max() < 110 and dark.sum() < mid.sum() < light.sum()


def test_bad_requests(tmp_path):
    for q, why in (({"kind": "cheese", "colors": [[1, 2, 3]]}, "there are wood"), ({"kind": "copy", "colors": [[1, 2, 3]]}, "area"),
                   ({"kind": "wood", "colors": [[1, 2, 3]], "size": 99}, "size")):
        with pytest.raises(ValueError, match=why):
            texture.make(None, {**q, "dest": str(tmp_path / "t")})
