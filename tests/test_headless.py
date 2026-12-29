"""Managed background Blender: it outlives its idle limit and never loses a scene in silence."""

import os
import time

import pytest

from chisel_mcp import headless
from chisel_mcp.client import Client

pytestmark = pytest.mark.skipif(
    not os.environ.get("CHISEL_BLENDER_EXE"), reason="needs CHISEL_BLENDER_EXE"
)


@pytest.fixture(autouse=True)
def managed(monkeypatch):
    monkeypatch.setenv("CHISEL_HEADLESS", "1")
    yield
    headless.stop_active()


def test_lost_scene_is_reported_once():
    Client().call("eval", {"code": "a = box(1,1,1)"})
    headless._active_session.proc.kill()
    headless._active_session.proc.wait(10)
    with pytest.raises(headless.SceneLostError, match="scene is gone"):
        Client()
    assert Client().call("inspect", {})["total"] == 0


def _host(monkeypatch, *drop):
    """Start the host with a 3 second limit, minus some of its usual arguments."""
    real = headless.subprocess.Popen

    def popen(cmd, **kw):
        cmd = list(cmd)
        for flag in drop:
            i = cmd.index(flag)
            del cmd[i : i + 2]
        return real([*cmd, "--timeout", "3"], **kw)

    monkeypatch.setattr(headless.subprocess, "Popen", popen)
    headless.ensure_running()
    return headless._active_session.proc


def test_parent_keeps_blender_alive_past_the_limit(monkeypatch):
    proc = _host(monkeypatch)
    time.sleep(5)
    assert proc.poll() is None
    assert Client().call("ping")["ok"]


def test_orphan_host_quits_only_when_idle(monkeypatch):
    proc = _host(monkeypatch, "--parent-pid")
    client = Client()
    for _ in range(5):
        time.sleep(1)
        assert client.call("ping")["ok"]
    assert proc.poll() is None
    proc.wait(12)
