"""Headless Blender tests for eyelids, necktie and concept art anchors."""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addon"
sys.path.insert(0, str(ADDON_ROOT))

import bpy
from mathutils import Vector

from chisel.engine import Engine
from chisel.prefs import ChiselConfig


def fresh(tmp: Path) -> Engine:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return Engine(tmp / "out", config=ChiselConfig.for_profile("full", approval_gate="off"))


def ok(res: dict) -> dict:
    assert res["ok"], res
    return res


def test_eyelids_fit_the_eye(tmp: Path) -> None:
    for opening in (0.0, 0.3, 0.6, 1.0):
        eng = fresh(tmp)
        ok(eng.eval(f"Eye = sphere(.02) | at(.1, -.2, 1.5)\nLids = eyelids(Eye, open={opening})"))
        row = eng.inspect(names=["Lids"])["objects"][0]
        assert row["manifold"], (opening, row)
        center = Vector((0.1, -0.2, 1.5))
        lids = bpy.data.objects["Lids"]
        dist = [(lids.matrix_world @ v.co - center).length for v in lids.data.vertices]
        assert min(dist) > 0.02 and max(dist) < 0.025, (opening, min(dist), max(dist))
        # the pupil shows when open and is covered when nearly shut
        bpy.context.view_layer.update()
        inv = lids.matrix_world.inverted()
        above = lids.ray_cast(inv @ Vector((0.1, -1.2, 1.5 + 0.019)), Vector((0, 1, 0)))[0]
        pupil = lids.ray_cast(inv @ Vector((0.1, -1.2, 1.5)), Vector((0, 1, 0)))[0]
        assert above and (not pupil or opening < 0.2), (opening, above, pupil)
    assert not eng.eval("Bad = box(1, .1, .1)\nL2 = eyelids(Bad)")["ok"]
    assert not eng.eval("L3 = eyelids(Eye, open=3)")["ok"]
    ok(eng.eval("L4 = eyelids(Eye, look=(1, -1, .2))"))


def test_necktie_hangs_on_the_chest(tmp: Path) -> None:
    eng = fresh(tmp)
    ok(eng.eval(
        "Chest = sphere(.2) | scale(1, .7, 1.3) | at(0, 0, 1.2)\n"
        "Tie = necktie((0, -.12, 1.4), length=.42, width=.08, drape=Chest)\n"
        "Loose = necktie((1, 0, 1), swing=.05)"
    ))
    rows = {r["name"]: r for r in eng.inspect(names=["Tie", "Loose"])["objects"]}
    assert all(r["manifold"] for r in rows.values()), rows
    assert abs(rows["Tie"]["dims"][2] - 0.42) < 0.005 and abs(rows["Tie"]["dims"][0] - 0.08) < 0.005, rows
    chest, tie = bpy.data.objects["Chest"], bpy.data.objects["Tie"]
    inv = chest.matrix_world.inverted()
    inside = 0
    for v in tie.data.vertices:
        p = inv @ (tie.matrix_world @ v.co)
        hit, loc, normal, _ = chest.closest_point_on_mesh(p)
        inside += hit and (p - loc).dot(normal) < -0.004
    assert inside < 0.05 * len(tie.data.vertices), f"{inside} of {len(tie.data.vertices)} sunk in the chest"


def test_concept_art_anchor(tmp: Path) -> None:
    eng = fresh(tmp)
    img = bpy.data.images.new("art", 120, 200)
    img.generated_color = (0, 1, 0, 1)
    art = tmp / "front.png"
    img.filepath_raw, img.file_format = str(art), "PNG"
    img.save()
    ok(eng.eval("Hero = box(1, 1, 2)"))
    try:
        eng.capture("no.png", view="front", mode="compare")
        raise AssertionError("compare without art worked")
    except ValueError:
        pass
    assert not eng.eval(f"workflow_ref('front', '{(tmp / 'nope.png').as_posix()}')")["ok"]
    assert not eng.eval(f"workflow_ref('sideways', '{art.as_posix()}')")["ok"]
    ok(eng.eval(f"workflow_ref('front', '{art.as_posix()}')"))
    out = eng.capture("cmp.png", view="front", mode="compare", size=200)
    assert (out["width"], out["height"]) == (242, 200), out
    got = bpy.data.images.load(str(tmp / "out" / "cmp.png"))
    left = got.pixels[4 * (242 * 100 + 60) :][:3]
    assert left[1] > 0.95 and left[0] < 0.05, left
    # the anchor survives a new run and reaches the critic
    ok(eng.eval("workflow_start('hero', brief=['a goal', 'another goal'], items=[('hero', 'box', 'Hero')])"))
    eng.capture('clay.png', size=64, overlay='clay', target='Hero')
    note = " ".join(ok(eng.eval("workflow_critic('hero')"))["notes"])
    assert "Concept art to match" in note and "front.png" in note, note


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as d:
                try:
                    fn(Path(d))
                    print("PASS", name)
                except Exception:
                    failed += 1
                    traceback.print_exc()
                    print("FAIL", name)
    if failed:
        raise SystemExit(1)
