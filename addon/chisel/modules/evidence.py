"""Evidence tags: how Chisel knows each object's size and place, and the table written at export."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..lang.runtime import BatchContext, Shape
from ..records import record_hash

LEVELS = ("measured", "estimated", "guessed")
_KEY = "chisel_evidence"
_VAGUE = re.compile(
    r"\b(looks?|seems?|feels?|appears?|probably|roughly|by eye|eyeball\w*|visually|guess\w*)\b", re.I
)


def set_evidence(obj: Any, level: str, reason: str, err_cm: float | None = None) -> None:
    level = str(level).strip().lower()
    if level not in LEVELS:
        raise ValueError(f"evidence level must be one of {', '.join(LEVELS)}, got '{level}'")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("evidence needs a reason, e.g. 'tape measure' or 'LiDAR scan'")
    if err_cm is not None:
        if isinstance(err_cm, bool) or not isinstance(err_cm, (int, float)) or err_cm < 0:
            raise ValueError("err_cm must be a number, 0 or more")
    if level == "measured":
        if err_cm is None:
            raise ValueError("'measured' needs err_cm, the measurement's error in cm")
        if _VAGUE.search(reason):
            raise ValueError(
                "'measured' needs a real measurement or reference as its reason; use 'estimated'"
            )
    obj[_KEY] = level
    obj[f"{_KEY}_reason"] = " ".join(reason.split())
    if err_cm is not None:
        obj[f"{_KEY}_err_cm"] = float(err_cm)
    elif f"{_KEY}_err_cm" in obj:
        del obj[f"{_KEY}_err_cm"]
    # filled in when the batch ends, so later steps of the same batch are covered
    obj[f"{_KEY}_state"] = ""


def op_evidence(
    ctx: BatchContext, shape: Any, level: str, reason: str = "", err_cm: float | None = None
) -> Any:
    if not isinstance(shape, Shape):
        raise TypeError("evidence follows an object: chair | evidence('estimated','one photo')")
    set_evidence(shape.ensure_linked(), level, reason, err_cm)
    return shape


def seal(scene: Any, records: dict[str, Any]) -> None:
    """Remember the shape and place each new tag was given for."""
    for obj in scene.objects:
        if obj.get(f"{_KEY}_state") == "" and obj.name in records:
            obj[f"{_KEY}_state"] = record_hash(records[obj.name])


def evidence_row(obj: Any, record: dict[str, Any] | None = None) -> dict[str, Any] | None:
    level = obj.get(_KEY)
    if level is None:
        return None
    row: dict[str, Any] = {"level": level, "reason": obj.get(f"{_KEY}_reason", "")}
    err = obj.get(f"{_KEY}_err_cm")
    if err is not None:
        row["err_cm"] = round(float(err), 2)
    state = obj.get(f"{_KEY}_state")
    if record is not None and state and state != record_hash(record):
        row["stale"] = True
    return row


def write_table(scene: Any, export_path: Path, records: dict[str, Any]) -> dict[str, Any] | None:
    """Write the evidence table next to an export. Returns counts, or None without any tags."""
    rows, counts, stale, untagged = [], dict.fromkeys(LEVELS, 0), [], []
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.type in ("CAMERA", "LIGHT"):
            continue
        row = evidence_row(obj, records.get(obj.name))
        if row is None:
            untagged.append(obj.name)
            continue
        counts[row["level"]] = counts.get(row["level"], 0) + 1
        reason = row["reason"].replace("|", "/")
        if row.get("stale"):
            stale.append(obj.name)
            reason += " (changed after tagging)"
        err = f"{row['err_cm']:g}" if "err_cm" in row else ""
        rows.append((obj.name.replace("|", "/"), row["level"], err, reason))
    if not rows:
        return None
    out = export_path.with_name(export_path.stem + ".evidence.md")
    lines = [
        f"# Evidence for {export_path.name}",
        "",
        ", ".join(f"{n} {lv}" for lv, n in counts.items())
        + (f", {len(untagged)} not tagged" if untagged else ""),
        "",
        "| Object | Evidence | Error (cm) | Reason |",
        "| --- | --- | --- | --- |",
    ]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    lines += [f"| {n} | not tagged | | |" for n in (u.replace("|", "/") for u in untagged)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    info: dict[str, Any] = {"file": out.name, **counts}
    if untagged:
        info["untagged"] = len(untagged)
    if stale:
        info["changed_after_tagging"] = stale[:12]
    return info
