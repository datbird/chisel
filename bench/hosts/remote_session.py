"""Manage a single headless Blender benchmark attempt on the benchmark machine."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HOSTS_DIR = Path(__file__).resolve().parent
BENCH_DIR = HOSTS_DIR.parent
CHISEL_DIR = BENCH_DIR.parent
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
BLMCP_USER_RESOURCES = BENCH_DIR / "vendor" / "blmcp-user-resources"


def resolve_run_dir(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = CHISEL_DIR / path
    return path.resolve()


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_pid(pid: int) -> None:
    if not pid_alive(pid):
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        os.kill(pid, 9)


def read_log_tail(path: Path, max_chars: int = 2000) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


def blmcp_execute(host: str, port: int, code: str, timeout: float = 30.0) -> dict[str, Any]:
    payload = (
        json.dumps(
            {
                "type": "execute",
                "code": code,
                "strict_json": True,
            }
        )
        + "\0"
    ).encode("utf-8")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect((host, port))
        sock.sendall(payload)
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\0" in buf:
                break

    if not buf:
        raise RuntimeError(f"Empty response from blender-lab socket {host}:{port}")
    raw_msg, _sep, _rest = buf.partition(b"\0")
    resp = json.loads(raw_msg.decode("utf-8"))
    if resp.get("status") != "ok":
        raise RuntimeError(f"blender-lab execute failed: {resp}")
    return resp


def wait_for_frugal_ready(
    proc: subprocess.Popen[bytes],
    conn_file: Path,
    stderr_log: Path,
    stdout_log: Path,
    timeout: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(
                f"Frugal Blender exited early (code {rc}).\n"
                f"stdout: {read_log_tail(stdout_log)}\nstderr: {read_log_tail(stderr_log)}"
            )
        if conn_file.is_file():
            try:
                info = json.loads(conn_file.read_text(encoding="utf-8"))
                if isinstance(info, dict) and "port" in info and "token" in info:
                    return info
            except (OSError, json.JSONDecodeError):
                pass
        time.sleep(0.05)
    raise RuntimeError(
        f"Timed out waiting for frugal conn.json at {conn_file}.\n"
        f"stdout: {read_log_tail(stdout_log)}\nstderr: {read_log_tail(stderr_log)}"
    )


def wait_for_tcp_ready(
    proc: subprocess.Popen[bytes],
    host: str,
    port: int,
    stderr_log: Path,
    stdout_log: Path,
    timeout: float = 30.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(
                f"blender-lab exited early (code {rc}).\n"
                f"stdout: {read_log_tail(stdout_log)}\nstderr: {read_log_tail(stderr_log)}"
            )
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(1.0)
                sock.connect((host, port))
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(
        f"Timed out waiting for blender-lab TCP port {host}:{port}.\n"
        f"stdout: {read_log_tail(stdout_log)}\nstderr: {read_log_tail(stderr_log)}"
    )


def cmd_start(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    conn_file = run_dir / "conn.json"
    out_blend = run_dir / "out.blend"
    saved_marker = Path(str(out_blend) + ".saved")
    stop_file = run_dir / "stop.flag"
    session_file = run_dir / "session.json"
    stdout_log = run_dir / "blender.stdout.log"
    stderr_log = run_dir / "blender.stderr.log"

    for stale in (conn_file, out_blend, saved_marker, stop_file, session_file):
        if stale.exists():
            stale.unlink()

    env = os.environ.copy()
    creationflags = 0
    if os.name == "nt":
        CREATE_BREAKAWAY_FROM_JOB = 0x01000000
        creationflags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.DETACHED_PROCESS
            | CREATE_BREAKAWAY_FROM_JOB
        )

    if args.baseline in ("frugal", "chisel"):
        host_script = "frugal_host.py" if args.baseline == "frugal" else "chisel_host.py"
        cmd = [
            BLENDER_EXE,
            "--background",
            "--factory-startup",
            "--python",
            str(HOSTS_DIR / host_script),
            "--",
            "--connection",
            str(conn_file),
            "--out-blend",
            str(out_blend),
            "--stop",
            str(stop_file),
        ]
    else:
        port = pick_free_port()
        env["BLENDER_USER_RESOURCES"] = str(BLMCP_USER_RESOURCES)
        cmd = [
            BLENDER_EXE,
            "--online-mode",
            "--background",
            "--command",
            "blender_mcp",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

    with stdout_log.open("wb") as out_fh, stderr_log.open("wb") as err_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(CHISEL_DIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_fh,
            stderr=err_fh,
            creationflags=creationflags,
            close_fds=True,
        )

    try:
        if args.baseline in ("frugal", "chisel"):
            info = wait_for_frugal_ready(proc, conn_file, stderr_log, stdout_log)
            port = int(info["port"])
            conn_ref = str(conn_file)
        else:
            wait_for_tcp_ready(proc, "127.0.0.1", port, stderr_log, stdout_log)
            clear_code = (
                "import bpy\n"
                "for obj in list(bpy.data.objects):\n"
                "    bpy.data.objects.remove(obj, do_unlink=True)\n"
                "for col in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.materials):\n"
                "    for item in list(col):\n"
                "        if item.users == 0:\n"
                "            col.remove(item)\n"
                "result = {'cleared': True, 'objects': len(bpy.data.objects)}\n"
            )
            blmcp_execute("127.0.0.1", port, clear_code)
            conn_ref = str(port)
    except Exception:
        kill_pid(proc.pid)
        raise

    session: dict[str, Any] = {
        "baseline": args.baseline,
        "pid": proc.pid,
        "port": port,
        "conn": conn_ref,
        "conn_file": str(conn_file) if args.baseline in ("frugal", "chisel") else None,
        "out_blend": str(out_blend),
        "stop_file": str(stop_file) if args.baseline in ("frugal", "chisel") else None,
        "run_dir": str(run_dir),
    }
    if args.task:
        session["task"] = args.task
    session_file.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(session))
    return 0


def cmd_finish(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_dir)
    session_file = run_dir / "session.json"
    if not session_file.is_file():
        raise FileNotFoundError(f"session.json not found in {run_dir}")
    session = json.loads(session_file.read_text(encoding="utf-8"))

    task = args.task or session.get("task")
    if not task:
        raise ValueError("Task ID is required (pass --task or set it in start)")

    baseline = session["baseline"]
    pid = int(session["pid"])
    port = int(session["port"])
    out_blend = Path(session["out_blend"])
    verify_json = run_dir / "verify.json"

    try:
        if baseline in ("frugal", "chisel"):
            stop_file = Path(session["stop_file"])
            saved_marker = Path(str(out_blend) + ".saved")
            stop_file.write_text("stop\n", encoding="utf-8")

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not saved_marker.is_file():
                if not pid_alive(pid):
                    break
                time.sleep(0.05)

            exit_deadline = time.monotonic() + 3.0
            while time.monotonic() < exit_deadline and pid_alive(pid):
                time.sleep(0.05)
            if pid_alive(pid):
                kill_pid(pid)

            if not saved_marker.is_file():
                raise RuntimeError(
                    f"Frugal host did not write {saved_marker} within 15s.\n"
                    f"stderr: {read_log_tail(run_dir / 'blender.stderr.log')}"
                )
        else:
            save_code = (
                "import bpy\n"
                "from pathlib import Path\n"
                f"out_path = Path({str(out_blend)!r})\n"
                "out_path.parent.mkdir(parents=True, exist_ok=True)\n"
                "bpy.ops.wm.save_as_mainfile(filepath=str(out_path))\n"
                "result = {'saved': True, 'path': str(out_path)}\n"
            )
            blmcp_execute("127.0.0.1", port, save_code, timeout=30.0)
            kill_pid(pid)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and pid_alive(pid):
                time.sleep(0.05)
    finally:
        kill_pid(pid)

    if not out_blend.is_file():
        raise RuntimeError(
            f"Expected saved .blend file missing: {out_blend}\n"
            f"stderr: {read_log_tail(run_dir / 'blender.stderr.log')}"
        )

    verify_cmd = [
        BLENDER_EXE,
        "--background",
        "--factory-startup",
        "--python",
        str(BENCH_DIR / "verify.py"),
        "--",
        "--task",
        task,
        "--input",
        str(out_blend),
        "--out",
        str(verify_json),
    ]
    proc = subprocess.run(
        verify_cmd,
        cwd=str(CHISEL_DIR),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0 or not verify_json.is_file():
        raise RuntimeError(
            f"verify.py failed (rc={proc.returncode}).\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
        )

    print(verify_json.read_text(encoding="utf-8").strip())
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_dir)
    session_file = run_dir / "session.json"
    if session_file.is_file():
        session = json.loads(session_file.read_text(encoding="utf-8"))
        pid = int(session.get("pid") or 0)
        if pid > 0:
            kill_pid(pid)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage Chisel benchmark sessions on the benchmark machine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start detached Blender host")
    p_start.add_argument("--baseline", required=True, choices=("frugal", "blender-lab", "chisel"))
    p_start.add_argument("--run-dir", required=True)
    p_start.add_argument("--task", required=False)

    p_finish = sub.add_parser("finish", help="Save .blend, stop Blender, run verify.py")
    p_finish.add_argument("--run-dir", required=True)
    p_finish.add_argument("--task", required=False)

    p_cleanup = sub.add_parser("cleanup", help="Force-kill Blender session PID if running")
    p_cleanup.add_argument("--run-dir", required=True)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "start":
        return cmd_start(args)
    if args.command == "finish":
        return cmd_finish(args)
    if args.command == "cleanup":
        return cmd_cleanup(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
