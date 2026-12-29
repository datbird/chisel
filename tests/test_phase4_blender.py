"""Phase 4 integration test suite: rollback, geometry check, overlap, and summary budget."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = REPO_ROOT / "addon"
SRC_DIR = REPO_ROOT / "src"

for p in (str(ADDON_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import bpy
except ImportError:
    bpy = None


def _clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def _mesh_signature(obj) -> dict:
    verts = [(round(v.co.x, 6), round(v.co.y, 6), round(v.co.z, 6)) for v in obj.data.vertices]
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return {
        "verts": verts,
        "faces": len(obj.data.polygons),
        "bbox": ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))),
    }


def _test_forced_non_manifold_rollback(engine, engine_py) -> None:
    _clear_scene()
    setup_res = engine.eval("base = box(2, 2, 1)")
    assert setup_res["ok"] is True, setup_res

    pre_objects = sorted(bpy.context.scene.objects.keys())
    pre_sig = _mesh_signature(bpy.context.scene.objects["base"])

    # 1a. Explicit non-manifold mesh check failure via python() deleting a face.
    bad_mesh_res = engine_py.eval(
        "\n".join(
            [
                "base = base | at(x=1.5)",
                "extra = box(1, 1, 1)",
                "bad = box(1, 1, 1)",
                (
                    'python("import bmesh\\n'
                    "bm = bmesh.new()\\n"
                    "bm.from_mesh(bpy.data.objects['bad'].data)\\n"
                    "bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES')\\n"
                    "bm.to_mesh(bpy.data.objects['bad'].data)\\n"
                    'bm.free()")'
                ),
            ]
        )
    )
    assert bad_mesh_res["ok"] is False, bad_mesh_res
    assert bad_mesh_res["rolled_back"] is True, bad_mesh_res
    assert "fail" in bad_mesh_res["summary"], bad_mesh_res["summary"]
    assert "rolled back" in bad_mesh_res["summary"], bad_mesh_res["summary"]
    assert "extra" not in bpy.context.scene.objects
    assert "bad" not in bpy.context.scene.objects
    assert sorted(bpy.context.scene.objects.keys()) == pre_objects
    assert _mesh_signature(bpy.context.scene.objects["base"]) == pre_sig
    assert not [m.name for m in bpy.data.meshes if m.users == 0]

    # 1b. Failed boolean destroying operand rolls back cleanly.
    bool_fail = engine.eval(
        "\n".join(
            [
                "base = base | at(x=2.0)",
                "extra = box(1, 1, 1)",
                "gone = base - (box(10, 10, 10) | at(x=2.0))",
            ]
        )
    )
    assert bool_fail["ok"] is False, bool_fail
    assert bool_fail["rolled_back"] is True, bool_fail
    assert "fail" in bool_fail["summary"], bool_fail["summary"]
    assert "rolled back" in bool_fail["summary"], bool_fail["summary"]
    assert "extra" not in bpy.context.scene.objects
    assert "gone" not in bpy.context.scene.objects
    assert sorted(bpy.context.scene.objects.keys()) == pre_objects
    assert _mesh_signature(bpy.context.scene.objects["base"]) == pre_sig
    assert not [m.name for m in bpy.data.meshes if m.users == 0]

    # 1c. Bad selector on line 3 rolls back lines 1-2 cleanly.
    sel_fail = engine.eval(
        "\n".join(
            [
                "base = base | at(z=5.0)",
                "extra = box(1, 1, 1)",
                "broken = cyl(0.5, 1.0) | bevel(edges(z=99.0), 0.05)",
            ]
        )
    )
    assert sel_fail["ok"] is False, sel_fail
    assert sel_fail["rolled_back"] is True, sel_fail
    assert "fail line 3:" in sel_fail["summary"], sel_fail["summary"]
    assert "rolled back 3 lines" in sel_fail["summary"], sel_fail["summary"]
    assert "extra" not in bpy.context.scene.objects
    assert "broken" not in bpy.context.scene.objects
    assert sorted(bpy.context.scene.objects.keys()) == pre_objects
    assert _mesh_signature(bpy.context.scene.objects["base"]) == pre_sig
    assert not [m.name for m in bpy.data.meshes if m.users == 0]

    # 1d. Sheets (plane/profile) are exempt from watertight failure.
    sheet_res = engine.eval(
        "\n".join(
            [
                "p = plane(2, 1)",
                "pr = profile([(0, 0), (1, 0), (1, 1), (0, 1)]) | at(x=3)",
            ]
        )
    )
    assert sheet_res["ok"] is True, sheet_res
    assert "sheet" in sheet_res["summary"], sheet_res["summary"]


def _test_overlap_warnings(engine) -> None:
    _clear_scene()
    res_overlap = engine.eval(
        "\n".join(
            [
                "a = box(1, 1, 1)",
                "b = box(1, 1, 1) | at(x=0.5)",
            ]
        )
    )
    assert res_overlap["ok"] is True, res_overlap
    assert "warn  a overlaps b" in res_overlap["summary"], res_overlap["summary"]
    assert any("overlaps" in w for w in res_overlap["warnings"]), res_overlap["warnings"]

    _clear_scene()
    res_flush = engine.eval(
        "\n".join(
            [
                "a = box(1, 1, 1)",
                "b = box(1, 1, 1) | on(a)",
            ]
        )
    )
    assert res_flush["ok"] is True, res_flush
    assert "overlaps" not in res_flush["summary"], res_flush["summary"]
    assert not any("overlaps" in w for w in res_flush["warnings"]), res_flush["warnings"]


def _test_ten_object_summary_budget(engine) -> str:
    _clear_scene()
    lines = [f"b{i} = box(1, 1, 1) | at(x={i * 2.0})" for i in range(10)]
    res = engine.eval("\n".join(lines))
    assert res["ok"] is True, res
    summary = res["summary"]
    chars_tok = len(summary) / 3.2
    words_tok = len(summary.split()) * 1.35
    assert chars_tok < 150, f"10-object summary chars/3.2={chars_tok:.2f} >= 150:\n{summary}"
    assert words_tok < 150, f"10-object summary words*1.35={words_tok:.2f} >= 150:\n{summary}"
    assert "overlaps" not in summary, summary
    return summary


def _test_spec_examples_run(engine) -> None:
    _clear_scene()
    res = engine.eval(
        "\n".join(
            [
                "p = box(1.6, 1, 0.2) | at(z0=0) | bevel(vertical, 0.05)",
                "legs = box(0.2, 0.2, 0.5) | on(p) | place(p.top.corners, inset=0.2)",
                "mug = cyl(0.4, 0.8) | at(z0=0, x=3) | shell(0.08, open=top) + tube([(3.35,0,0.2),(3.6,0,0.4),(3.35,0,0.6)], 0.04, smooth=2)",
                "rev = revolve([(0,0), (0.4,0), (0.2,0.5), (0,0.5)]) | at(x=-3)",
            ]
        )
    )
    assert res["ok"] is True, res


def _test_mcp_eval_tool() -> None:
    import chisel
    from chisel_mcp.client import Client

    _clear_scene()
    with tempfile.TemporaryDirectory(prefix="chisel-p4-mcp-") as tmp:
        tmp_path = Path(tmp)
        conn_path = tmp_path / "conn.json"
        out_dir = tmp_path / "exports"

        chisel.register()
        srv = chisel.start(
            output_dir=out_dir,
            descriptor=conn_path,
            allow_python=False,
            timer=False,
        )

        errors: list[BaseException] = []
        outputs: dict[str, dict] = {}
        done = threading.Event()
        old_conn = os.environ.get("CHISEL_CONNECTION")
        os.environ["CHISEL_CONNECTION"] = str(conn_path)

        try:
            def worker() -> None:
                try:
                    client = Client(descriptor=conn_path)
                    outputs["ok"] = client.call("eval", {"code": "cube = box(1, 1, 1)"})
                    outputs["fail"] = client.call(
                        "eval",
                        {"code": "bad = box(1, 1, 1)\nimport os"},
                    )
                    try:
                        from chisel_mcp import server as mcp_server

                        spec_text = (REPO_ROOT / "addon" / "chisel" / "spec.md").read_text(encoding="utf-8")
                        assert mcp_server.eval("?") == spec_text
                        plain = mcp_server.eval("cube2 = box(1, 1, 1)")
                        assert plain.startswith("ok 1 lines,"), plain
                    except ModuleNotFoundError:
                        # Blender's bundled Python may not have `mcp` installed (tested in pytest).
                        pass
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    done.set()

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            deadline = time.monotonic() + 30.0
            while not done.is_set():
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for bridge eval test")
                srv.poll()
                time.sleep(0.005)
            thread.join(timeout=5.0)
        finally:
            chisel.unregister()
            if old_conn is None:
                os.environ.pop("CHISEL_CONNECTION", None)
            else:
                os.environ["CHISEL_CONNECTION"] = old_conn

        if errors:
            raise errors[0]

        ok_res = outputs["ok"]
        fail_res = outputs["fail"]
        assert ok_res["ok"] is True, ok_res
        assert ok_res["summary"].startswith("ok 1 lines,"), ok_res["summary"]
        assert "cube dims 1x1x1 bbox [-0.5,-0.5,-0.5]..[0.5,0.5,0.5] tris 12 manifold vol 1" in ok_res["summary"], ok_res["summary"]
        assert fail_res["ok"] is False, fail_res
        assert fail_res["rolled_back"] is True, fail_res
        assert fail_res["summary"].startswith("fail line 2:"), fail_res["summary"]
        assert "rolled back 2 lines" in fail_res["summary"], fail_res["summary"]
        assert "bad" not in bpy.context.scene.objects


def _run_in_blender() -> None:
    from chisel.engine import Engine

    with tempfile.TemporaryDirectory(prefix="chisel-p4-") as tmp:
        engine = Engine(Path(tmp) / "out", allow_python=False)
        engine_py = Engine(Path(tmp) / "out_py", allow_python=True)

        _test_forced_non_manifold_rollback(engine, engine_py)
        _test_overlap_warnings(engine)
        summary_10 = _test_ten_object_summary_budget(engine)
        _test_spec_examples_run(engine)
        _test_mcp_eval_tool()
        _clear_scene()

        print("CHISEL_PHASE4_PASS")
        print(
            json.dumps(
                {
                    "summary_10_chars": len(summary_10),
                    "summary_10_chars_div_3_2": round(len(summary_10) / 3.2, 2),
                    "summary_10_words": len(summary_10.split()),
                    "summary_10_words_mul_1_35": round(len(summary_10.split()) * 1.35, 2),
                    "summary_10": summary_10,
                },
                indent=2,
            )
        )


def test_phase4_blender():
    if bpy is None:
        import pytest

        pytest.skip("Requires running inside Blender (--python)")
    _run_in_blender()


if __name__ == "__main__":
    if bpy is None:
        raise SystemExit("Run this script inside Blender: blender -b --factory-startup --python ...")
    _run_in_blender()
