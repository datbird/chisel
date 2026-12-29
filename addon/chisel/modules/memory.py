"""Phase 7 persistent macro and critique memory operations."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from ..lang.runtime import BatchContext
from ..transport import state_dir
from . import require_flag

_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")


def _memory_path(ctx: BatchContext) -> Path:
    if ctx.output_dir is not None:
        return Path(ctx.output_dir) / "chisel_memory.json"
    return state_dir() / "memory.json"


def _validate_key(key: str) -> str:
    clean = str(key).strip()
    if not _KEY_PATTERN.fullmatch(clean):
        raise ValueError(
            f"invalid memory key '{key}'; use 1-64 chars matching [A-Za-z0-9_.:-]"
        )
    return clean


def _load_store(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"corrupt memory store at '{path}': expected JSON object")
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}


def _save_store(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def op_memo_save(ctx: BatchContext, key: str, code: str, note: str = "") -> str:
    """Save or update a reusable Chisel macro or critique note under key."""
    require_flag(ctx.config, "module_macro_memory", "memo_save")
    clean_key = _validate_key(key)
    code_str = str(code)
    if not code_str.strip():
        raise ValueError("memo_save code must be non-empty")
    note_str = str(note).strip()

    path = _memory_path(ctx)
    store = _load_store(path)
    store[clean_key] = {
        "code": code_str,
        "note": note_str,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_store(path, store)
    ctx.record_note(f"memo_save '{clean_key}' ({len(code_str)} chars)")
    return clean_key


def op_memo_get(ctx: BatchContext, key: str) -> dict[str, Any]:
    """Retrieve a saved macro entry by key."""
    require_flag(ctx.config, "module_macro_memory", "memo_get")
    clean_key = _validate_key(key)
    path = _memory_path(ctx)
    store = _load_store(path)
    entry = store.get(clean_key)
    if entry is None:
        raise KeyError(f"memory key '{clean_key}' not found")

    note_preview = str(entry.get("note", "")).splitlines()[0][:60] if entry.get("note") else ""
    ctx.record_note(f"memo_get '{clean_key}' note='{note_preview}'")
    return dict(entry)


def op_memo_list(ctx: BatchContext) -> list[str]:
    """List saved macro keys and record a compact summary note."""
    require_flag(ctx.config, "module_macro_memory", "memo_list")
    path = _memory_path(ctx)
    store = _load_store(path)
    keys = sorted(store.keys())
    if keys:
        summary_items = []
        for k in keys:
            raw_note = str(store[k].get("note", "")).strip()
            one_line = raw_note.splitlines()[0][:50] if raw_note else "(no note)"
            summary_items.append(f"{k}: {one_line}")
        ctx.record_note("memo_list: " + "; ".join(summary_items))
    else:
        ctx.record_note("memo_list: (empty)")
    return keys


def op_memo_delete(ctx: BatchContext, key: str) -> str:
    """Delete a saved macro entry after destructive-action approval."""
    require_flag(ctx.config, "module_macro_memory", "memo_delete")
    clean_key = _validate_key(key)
    path = _memory_path(ctx)
    store = _load_store(path)
    if clean_key not in store:
        raise KeyError(f"memory key '{clean_key}' not found")

    ctx.request_approval("memo_delete", clean_key, destructive=True)
    store.pop(clean_key)
    _save_store(path, store)
    ctx.record_note(f"memo_delete '{clean_key}'")
    return clean_key
