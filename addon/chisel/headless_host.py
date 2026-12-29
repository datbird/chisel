"""Headless Blender host loop for Chisel."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import bpy


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(synchronize, False, int(pid))
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (
        bpy.data.meshes,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.materials,
    ):
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Chisel headless Blender host")
    parser.add_argument("--connection", required=True, help="Descriptor JSON path")
    parser.add_argument(
        "--clear",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clear default scene objects on startup",
    )
    parser.add_argument("--stop", default=None, help="Stop marker file path")
    parser.add_argument("--output-dir", default=None, help="Preview/export output dir")
    parser.add_argument("--timeout", type=float, default=600.0, help="Quit after this many idle seconds when there is no parent to watch")
    parser.add_argument("--parent-pid", type=int, default=None, help="Parent PID to watch")
    parser.add_argument(
        "--profile",
        choices=("lean", "studio", "full"),
        default=os.environ.get("CHISEL_PROFILE", "lean"),
        help="Chisel feature profile",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args(sys.argv)
    addon_root = Path(__file__).resolve().parents[1]
    if str(addon_root) not in sys.path:
        sys.path.insert(0, str(addon_root))

    import chisel  # noqa: E402

    if args.clear:
        _clear_scene()

    conn_path = Path(args.connection).resolve()
    stop_path = Path(args.stop).resolve() if args.stop else None
    out_dir = Path(args.output_dir).resolve() if args.output_dir else conn_path.parent / "exports"
    parent_pid = args.parent_pid if args.parent_pid is not None else os.getppid()

    from chisel.prefs import ChiselConfig  # noqa: E402

    cfg = ChiselConfig.for_profile(args.profile)
    # In background headless mode default approval_gate to off unless explicitly set via env.
    if "CHISEL_OPT_APPROVAL_GATE" not in os.environ:
        cfg.approval_gate = "off"
    cfg.apply_env()

    chisel.register()
    server = chisel.start(
        output_dir=out_dir,
        descriptor=conn_path,
        allow_python=cfg.allow_python,
        config=cfg,
        timer=False,
    )

    idle_limit = max(1.0, float(args.timeout))
    last_active = time.monotonic()
    calls = 0
    try:
        while True:
            if server.engine.presence.total_calls != calls:
                calls = server.engine.presence.total_calls
                last_active = time.monotonic()
            # a live parent owns this process, however long it thinks between calls
            if args.parent_pid is None and time.monotonic() - last_active > idle_limit:
                break
            if stop_path is not None and stop_path.exists():
                break
            if parent_pid and not _pid_alive(parent_pid):
                break
            server.poll()
            time.sleep(0.02)
    finally:
        chisel.unregister()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
