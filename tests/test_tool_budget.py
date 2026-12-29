"""Tests enforcing the <=400 token budget for MCP tool definitions and spec/spec.md."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

from chisel_mcp import server as mcp_server
from chisel_mcp.server import mcp

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "addon" / "chisel" / "spec.md"


def _count_tokens(text: str) -> dict[str, int]:
    chars_est = math.ceil(len(text) / 3.2)
    words_est = math.ceil(len(text.split()) * 1.35)
    counts = {
        "chars": len(text),
        "words": len(text.split()),
        "chars_div_3_2": chars_est,
        "words_mul_1_35": words_est,
    }
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        counts["tiktoken_cl100k"] = len(enc.encode(text))
    except ImportError:
        pass
    return counts


def test_tool_budget_under_400_tokens():
    tools = asyncio.run(mcp.list_tools())
    names = [t.name for t in tools]
    assert names == ["eval", "inspect", "capture", "export"]

    payload = json.dumps(
        {
            "instructions": mcp.instructions,
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": getattr(t, "input_schema", None) or t.inputSchema,
                }
                for t in tools
            ],
        },
        separators=(",", ":"),
    )
    counts = _count_tokens(payload)
    assert counts["chars_div_3_2"] < 400, f"Tool payload too large: {counts}"
    assert counts["words_mul_1_35"] < 400, f"Tool payload too wordy: {counts}"
    if "tiktoken_cl100k" in counts:
        assert counts["tiktoken_cl100k"] < 400, f"Tool tiktoken exceeded: {counts}"


def test_spec_under_400_tokens_and_260_words():
    text = SPEC_PATH.read_text(encoding="utf-8")
    counts = _count_tokens(text)
    assert counts["words"] <= 260, f"spec.md word count exceeded 260: {counts}"
    assert counts["chars_div_3_2"] < 400, f"spec.md chars/3.2 exceeded 400: {counts}"
    assert counts["words_mul_1_35"] < 400, f"spec.md words*1.35 exceeded 400: {counts}"
    if "tiktoken_cl100k" in counts:
        assert counts["tiktoken_cl100k"] < 400, f"spec.md tiktoken exceeded 400: {counts}"


def test_spec_resource_registered():
    resources = asyncio.run(mcp.list_resources())
    uris = [str(r.uri) for r in resources]
    assert "chisel://spec" in uris


def test_eval_question_returns_spec():
    expected = SPEC_PATH.read_text(encoding="utf-8")
    for trigger in ("?", "spec", "help", " ? ", "SPEC"):
        assert mcp_server.eval(trigger) == expected


def test_eval_returns_plain_text_summary(monkeypatch):
    class _FakeClient:
        def call(self, method, params=None):
            assert method == "eval"
            assert params == {"code": "cube = box(1)"}
            return {
                "ok": True,
                "summary": "ok 1 lines, 5 ms\ncube dims 1x1x1 tris 12 manifold vol 1",
                "lines": 1,
                "changed": ["cube"],
                "warnings": [],
            }

    monkeypatch.setattr(mcp_server, "Client", _FakeClient)
    out = mcp_server.eval("cube = box(1)")
    assert out == "ok 1 lines, 5 ms\ncube dims 1x1x1 tris 12 manifold vol 1"
    assert not out.startswith("{")
