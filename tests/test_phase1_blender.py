"""Phase 1 integration test running inside headless Blender."""

from __future__ import annotations

import json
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


def _run_in_blender() -> None:
    import chisel
    from chisel_mcp.client import Client

    # Start from a known single cube scene.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))

    with tempfile.TemporaryDirectory(prefix="chisel-test-") as tmp:
        tmp_path = Path(tmp)
        conn_path = tmp_path / "conn.json"
        out_dir = tmp_path / "exports"

        chisel.register()
        server = chisel.start(
            output_dir=out_dir,
            descriptor=conn_path,
            allow_python=False,
            timer=False,
        )

        errors: list[BaseException] = []
        done = threading.Event()

        def worker() -> None:
            try:
                client = Client(descriptor=conn_path)

                ping_res = client.call("ping")
                assert ping_res["ok"] is True
                assert ping_res["allow_python"] is False

                eval_res = client.call(
                    "eval",
                    {"code": "table = box(1.2, 0.8, 0.05) | at(z=0.75)"},
                )
                assert eval_res["ok"] is True
                assert eval_res["lines"] == 1
                assert eval_res["changed"] == ["table"]
                del_res = client.call("eval", {"code": "delete(table, confirm=True)"})
                assert del_res["ok"] is True

                # Invalid code returns ok=False, rolled_back=True, fail line K: ...
                err_res = client.call("eval", {"code": "a = 1\nimport os"})
                assert err_res["ok"] is False, err_res
                assert err_res["rolled_back"] is True, err_res
                assert "fail line 2:" in err_res["error"], err_res
                assert "fail line 2:" in err_res["summary"], err_res
                assert "rolled back" in err_res["summary"], err_res

                insp = client.call("inspect", {"names": ["Cube"], "limit": 10})
                assert insp["total"] == 1
                cube = insp["objects"][0]
                assert cube["name"] == "Cube"
                assert cube["type"] == "MESH"
                assert cube["tris"] == 12
                assert cube["manifold"] is True
                assert cube["dims"] == [2.0, 2.0, 2.0]
                assert cube["center"] == [0.0, 0.0, 1.0]
                assert abs(cube["volume"] - 8.0) < 1e-4

                glb_path = tmp_path / "out" / "cube.glb"
                glb_res = client.call("export", {"path": str(glb_path), "fmt": "glb"})
                assert glb_res["format"] == "glb"
                assert glb_res["bytes"] > 0
                assert glb_path.is_file()

                blend_path = tmp_path / "out" / "cube.blend"
                blend_res = client.call("export", {"path": str(blend_path), "fmt": "blend"})
                assert blend_res["format"] == "blend"
                assert blend_res["bytes"] > 0
                assert blend_path.is_file()

                cap_res = client.call(
                    "capture",
                    {"filename": "iso_128.png", "view": "iso", "size": 128},
                )
                assert cap_res["width"] == 128
                assert cap_res["height"] == 128
                png_path = client.image_path(cap_res["file"])
                assert png_path.is_file()
                assert png_path.read_bytes()[:4] == b"\x89PNG"

                cap_clamped = client.call(
                    "capture",
                    {"filename": "iso_small.png", "view": "top", "size": 16},
                )
                assert cap_clamped["width"] == 64
                assert cap_clamped["height"] == 64
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        deadline = time.monotonic() + 60.0
        while not done.is_set():
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for Phase 1 Blender client test")
            server.poll()
            time.sleep(0.005)
        thread.join(timeout=5.0)

        chisel.unregister()

        if errors:
            raise errors[0]

        assert not conn_path.exists(), "Descriptor was not removed on shutdown"
        remaining_names = [o.name for o in bpy.data.objects]
        assert remaining_names == ["Cube"], f"Unexpected leftover objects: {remaining_names}"
        print(json.dumps({"phase1_blender_test": "PASS", "objects": remaining_names}))


def test_phase1_blender():
    if bpy is None:
        import pytest

        pytest.skip("Requires running inside Blender (--python)")
    _run_in_blender()


if __name__ == "__main__":
    if bpy is None:
        raise SystemExit("Run this script inside Blender: blender -b --factory-startup --python ...")
    _run_in_blender()
