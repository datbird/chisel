# Adapted from frugal-blender-mcp (MIT License, Copyright (c) 2026 Mohak Malviya).
"""Bounded, loopback-only JSON-lines transport polled on Blender's main thread."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import time
from collections import OrderedDict
from pathlib import Path

MAX_REQUEST = 262144
MAX_CLIENTS = 8


def state_dir() -> Path:
    """Return the per-user state directory for connection descriptors."""
    base = (
        os.environ.get("LOCALAPPDATA")
        or os.environ.get("XDG_STATE_HOME")
        or str(Path.home() / ".local" / "state")
    )
    return Path(base) / "chisel-mcp"


def encode(value: object) -> bytes:
    """Encode a JSON-lines message, rejecting NaN/Infinity."""
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


class Server:
    """Non-blocking loopback TCP JSON-lines server."""

    def __init__(self, engine, descriptor: str | Path | None = None):
        self.engine = engine
        self.token = secrets.token_urlsafe(32)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(MAX_CLIENTS)
        self.socket.setblocking(False)
        self.port = self.socket.getsockname()[1]
        self.clients: dict[socket.socket, dict] = {}
        self.cache: OrderedDict[str, tuple[str, dict]] = OrderedDict()
        self.closed = False
        self.render_busy = False
        self.descriptor = (
            Path(descriptor)
            if descriptor
            else state_dir() / f"connection-{os.getpid()}.json"
        )
        self.descriptor.parent.mkdir(parents=True, exist_ok=True)
        self.engine.output_dir.mkdir(parents=True, exist_ok=True)
        info = {
            "protocol": 1,
            "host": "127.0.0.1",
            "port": self.port,
            "token": self.token,
            "pid": os.getpid(),
            "output_dir": str(self.engine.output_dir.resolve()),
        }
        tmp_path = self.descriptor.with_name(f".{self.descriptor.name}.{os.getpid()}.tmp")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(info, out)
        os.replace(tmp_path, self.descriptor)

    def handle(self, request: object) -> dict:
        """Authenticate, deduplicate by request id, and dispatch one request."""
        if not isinstance(request, dict):
            return {"ok": False, "error": "Request must be an object"}
        token = request.get("token")
        if not isinstance(token, str) or not hmac.compare_digest(token, self.token):
            return {"ok": False, "error": "Unauthorized"}
        request_id = request.get("id")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
            return {"ok": False, "error": "Request needs an id of 1..80 characters"}
        params = request.get("params", {})
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be an object"}
        digest = hashlib.sha256(encode([request.get("method"), params])).hexdigest()
        if request_id in self.cache:
            previous_digest, result = self.cache[request_id]
            if previous_digest != digest:
                return {"ok": False, "error": "Request id reused with different parameters"}
            return result
        try:
            result = {"ok": True, "result": self.engine.dispatch(request.get("method"), params)}
        except Exception as exc:
            result = {"ok": False, "error": str(exc), "type": type(exc).__name__}
        self.cache[request_id] = (digest, result)
        if len(self.cache) > 128:
            self.cache.popitem(last=False)
        return result

    def drop(self, conn: socket.socket) -> None:
        self.clients.pop(conn, None)
        try:
            conn.close()
        except OSError:
            pass

    def poll(self) -> float | None:
        """Accept pending clients and process at most one request per tick."""
        if self.closed:
            return None
        if self.render_busy:
            return 0.1
        for _ in range(MAX_CLIENTS):
            try:
                conn, _ = self.socket.accept()
            except BlockingIOError:
                break
            conn.setblocking(False)
            if len(self.clients) >= MAX_CLIENTS:
                conn.close()
            else:
                self.clients[conn] = {
                    "input": bytearray(),
                    "output": None,
                    "since": time.monotonic(),
                }
        executed = False
        for conn, state in list(self.clients.items()):
            try:
                if state["output"] is None:
                    if time.monotonic() - state["since"] > 10:
                        self.drop(conn)
                        continue
                    try:
                        data = conn.recv(65536)
                    except BlockingIOError:
                        data = None
                    if data == b"":
                        self.drop(conn)
                        continue
                    if data:
                        state["input"].extend(data)
                    if len(state["input"]) > MAX_REQUEST:
                        state["output"] = encode({"ok": False, "error": "Request too large"})
                    elif b"\n" in state["input"] and not executed:
                        try:
                            request = json.loads(
                                state["input"].split(b"\n", 1)[0],
                                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
                            )
                            state["output"] = encode(self.handle(request))
                        except (ValueError, TypeError, UnicodeError):
                            state["output"] = encode({"ok": False, "error": "Invalid JSON request"})
                        state["since"] = time.monotonic()
                        executed = True
                if state["output"] is not None:
                    try:
                        count = conn.send(state["output"])
                        state["output"] = state["output"][count:]
                    except BlockingIOError:
                        pass
                    if not state["output"] or time.monotonic() - state["since"] > 10:
                        self.drop(conn)
            except OSError:
                self.drop(conn)
        return 0.02 if self.clients else 0.1

    def close(self) -> None:
        """Close the listening socket, drop clients, and remove our descriptor."""
        if self.closed:
            return
        self.closed = True
        for conn in list(self.clients):
            self.drop(conn)
        try:
            self.socket.close()
        except OSError:
            pass
        try:
            if json.loads(self.descriptor.read_text(encoding="utf-8")).get("token") == self.token:
                self.descriptor.unlink()
        except (OSError, ValueError, KeyError):
            pass
