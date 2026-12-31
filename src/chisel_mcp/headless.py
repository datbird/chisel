"""Managed headless Blender lifecycle for chisel-mcp."""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .paths import addon_root

_VERSION_RE = re.compile(r"(\d+)")
_active_session: HeadlessSession | None = None
_atexit_registered = False
_lost_log: str | None = None


class SceneLostError(RuntimeError):
    """Blender stopped on its own, so the unsaved scene is gone."""


def _version_key(path: Path) -> tuple[int, ...]:
    parts = [int(m) for m in _VERSION_RE.findall(path.parent.name)]
    return tuple(parts) if parts else (0,)


def find_blender() -> str:
    """Locate Blender executable via env var, PATH, or standard install directories."""
    env_exe = os.environ.get("CHISEL_BLENDER_EXE")
    if env_exe:
        p = Path(env_exe)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"CHISEL_BLENDER_EXE not found: {env_exe}")

    which_exe = shutil.which("blender")
    if which_exe:
        return which_exe

    win_base = Path(r"C:\Program Files\Blender Foundation")
    if win_base.is_dir():
        candidates = sorted(
            win_base.glob("Blender */blender.exe"),
            key=_version_key,
            reverse=True,
        )
        for cand in candidates:
            if cand.is_file():
                return str(cand)

    mac_exe = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_exe.is_file():
        return str(mac_exe)

    raise FileNotFoundError(
        "Could not locate Blender executable. Set CHISEL_BLENDER_EXE or add blender to PATH."
    )


def _headless_host_path() -> Path:
    env_path = os.environ.get("CHISEL_HEADLESS_HOST")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"CHISEL_HEADLESS_HOST not found: {env_path}")
    repo_host = addon_root() / "chisel" / "headless_host.py"
    if repo_host.is_file():
        return repo_host
    raise FileNotFoundError(f"Could not locate addon/chisel/headless_host.py at {repo_host}")


class HeadlessSession:
    """Owns a background headless Blender process and its temporary state."""

    def __init__(self, timeout: float = 20.0):
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="chisel-headless-"))
        self.conn_path = self._tmp_dir / "conn.json"
        self.stop_path = self._tmp_dir / "stop"
        self.output_dir = self._tmp_dir / "exports"
        self.log_path = self._tmp_dir / "blender.log"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = None
        self.proc: subprocess.Popen | None = None
        self._start(timeout=timeout)

    def _start(self, timeout: float) -> None:
        blender_exe = find_blender()
        host_script = _headless_host_path()
        cmd = [
            blender_exe,
            "--background",
            "--factory-startup",
            # Factory settings are offline. Only the asset providers the user enabled go online.
            "--online-mode",
            "--python",
            str(host_script),
            "--",
            "--connection",
            str(self.conn_path),
            "--clear",
            "--stop",
            str(self.stop_path),
            "--output-dir",
            str(self.output_dir),
            "--parent-pid",
            str(os.getpid()),
            "--profile",
            os.environ.get("CHISEL_PROFILE", "lean"),
        ]
        self._log_file = open(self.log_path, "w", encoding="utf-8", errors="replace")
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"Headless Blender exited early (code {self.proc.returncode}): "
                        f"{self._read_log_tail()}"
                    )
                if self.conn_path.is_file():
                    try:
                        info = json.loads(self.conn_path.read_text(encoding="utf-8"))
                        if isinstance(info, dict) and "port" in info and "token" in info:
                            return
                    except (OSError, ValueError):
                        pass
                time.sleep(0.05)
            raise TimeoutError(
                f"Timed out waiting {timeout}s for headless Blender bridge: "
                f"{self._read_log_tail()}"
            )
        except Exception:
            self.stop()
            raise

    def _read_log_tail(self, limit: int = 1000) -> str:
        try:
            if self._log_file is not None:
                self._log_file.flush()
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            return text[-limit:].strip()
        except OSError:
            return ""

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self.stop_path.write_text("stop\n", encoding="utf-8")
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3.0)
            self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        shutil.rmtree(self._tmp_dir, ignore_errors=True)


def active_descriptor() -> Path | None:
    """Return active headless descriptor path if a managed instance is alive."""
    global _active_session, _lost_log
    if _active_session is not None and _active_session.is_alive():
        return _active_session.conn_path
    if _active_session is not None:
        _lost_log = _active_session._read_log_tail(limit=300)
        _active_session.stop()
        _active_session = None
    return None


def ensure_running(timeout: float = 20.0) -> Path:
    """Start a managed headless Blender instance if none is running and return conn path."""
    global _active_session, _atexit_registered, _lost_log
    existing = active_descriptor()
    if existing is not None:
        return existing
    if not _atexit_registered:
        atexit.register(stop_active)
        _atexit_registered = True
    _active_session = HeadlessSession(timeout=timeout)
    if _lost_log is not None:
        log, _lost_log = _lost_log, None
        # never let the agent carry on as if its objects were still there
        raise SceneLostError(
            "Blender stopped and the unsaved scene is gone. A new empty Blender is ready: "
            f"rebuild, and export a .blend now and then. Last log lines: {log}"
        )
    return _active_session.conn_path


def last_log_tail(limit: int = 600) -> str:
    """Return recent Blender log output from the active headless session, if any."""
    if _active_session is not None:
        return _active_session._read_log_tail(limit=limit)
    return ""


def stop_active() -> None:
    """Stop the managed headless Blender instance if running."""
    global _active_session
    if _active_session is not None:
        session = _active_session
        _active_session = None
        session.stop()
