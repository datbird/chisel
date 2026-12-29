# Adapted from frugal-blender-mcp (MIT License, Copyright (c) 2026 Mohak Malviya).
"""Authenticated local loopback client with dead-PID pruning and headless auto-start."""

from __future__ import annotations

import ctypes
import json
import os
import socket
import uuid
from pathlib import Path

from . import headless


def state_dir() -> Path:
    """Return the per-user state directory for connection descriptors."""
    base = (
        os.environ.get("LOCALAPPDATA")
        or os.environ.get("XDG_STATE_HOME")
        or str(Path.home() / ".local" / "state")
    )
    return Path(base) / "chisel-mcp"


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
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


def _discover_live_descriptors() -> list[Path]:
    sdir = state_dir()
    if not sdir.is_dir():
        return []
    live: list[Path] = []
    for path in sorted(sdir.glob("connection-*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            pid = data.get("pid")
        except (OSError, ValueError):
            pid = None
        if not _pid_alive(pid):
            try:
                path.unlink()
            except OSError:
                pass
            continue
        live.append(path)
    return live


class Client:
    """Authenticated single-shot loopback client for Chisel."""

    def __init__(self, descriptor: str | Path | None = None):
        explicit = descriptor or os.environ.get("CHISEL_CONNECTION")
        if explicit:
            path = Path(explicit)
        else:
            force_headless = os.environ.get("CHISEL_HEADLESS", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            allow_spawn = os.environ.get("CHISEL_OPT_HEADLESS_AUTO_SPAWN", "1").strip().lower() not in (
                "0",
                "false",
                "no",
            )
            managed = headless.active_descriptor()
            if managed is not None:
                path = managed
            elif force_headless:
                path = headless.ensure_running()
            else:
                live = _discover_live_descriptors()
                if len(live) == 1:
                    path = live[0]
                elif len(live) > 1:
                    raise RuntimeError(
                        "Multiple live Blender bridges found. Set CHISEL_CONNECTION."
                    )
                elif allow_spawn:
                    path = headless.ensure_running()
                else:
                    raise RuntimeError(
                        "No live Blender bridge found and headless auto-spawn is disabled."
                    )

        self.info = json.loads(path.read_text(encoding="utf-8"))
        if self.info.get("protocol") != 1 or self.info.get("host") != "127.0.0.1":
            raise ValueError("Only protocol 1 loopback connections are supported")

    def call(
        self,
        method: str,
        params: dict | None = None,
        request_id: str | None = None,
        timeout: int = 180,
    ):
        rid = request_id or str(uuid.uuid4())
        data = (
            json.dumps(
                {
                    "id": rid,
                    "token": self.info["token"],
                    "method": method,
                    "params": params or {},
                },
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            + b"\n"
        )
        if len(data) > 262144:
            raise ValueError("Request exceeds 256 KiB")
        try:
            with socket.create_connection(("127.0.0.1", self.info["port"]), timeout=timeout) as conn:
                conn.sendall(data)
                received = bytearray()
                while b"\n" not in received:
                    chunk = conn.recv(65536)
                    if not chunk:
                        raise ConnectionError("Connection closed before a complete result")
                    received.extend(chunk)
                    if len(received) > 2 * 1024 * 1024:
                        raise ValueError("Response exceeds 2 MiB")
        except (TimeoutError, ConnectionError, OSError) as exc:
            tail = headless.last_log_tail()
            tail_msg = f" Blender log tail: {tail}" if tail else ""
            raise RuntimeError(
                f"Transport failed; outcome may be unknown. Inspect before retrying. "
                f"Request id: {rid}.{tail_msg}"
            ) from exc
        result = json.loads(received.split(b"\n", 1)[0])
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Bridge rejected request"))
        return result["result"]

    def image_path(self, filename: str) -> Path:
        root = Path(self.info["output_dir"]).resolve()
        path = (root / filename).resolve()
        if path.parent != root or path.suffix.lower() != ".png" or path.is_symlink():
            raise ValueError("Invalid image output path")
        return path
