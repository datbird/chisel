"""Compact plain-text summary and structured repair hint formatting for Chisel eval."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .check import ObjectCheck

_LINE_RE = re.compile(r"fail line (\d+):")


def _fmt_dim(val: float) -> str:
    txt = f"{max(0.0, val):.2f}"
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return txt or "0"


def _fmt_coord(val: float) -> str:
    txt = f"{val:.2f}"
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return "0" if txt in ("", "-0") else txt


def format_ok_summary(
    lines: int,
    elapsed_ms: float,
    checks: list[ObjectCheck],
    warnings: list[str],
    overlaps: list[tuple[str, str]],
    notes: list[str] | None = None,
    dry_run: bool = False,
) -> str:
    """Format a compact plain-text summary for eval."""
    prefix = "dry-run ok" if dry_run else "ok"
    out = [f"{prefix} {lines} lines, {int(round(elapsed_ms))} ms"]
    show_bbox = len(checks) <= 3
    for c in checks:
        if c.btype == "sheet":
            tag = "sheet"
        elif c.manifold:
            tag = "manifold"
        else:
            tag = "non-manifold"
        dx, dy, dz = (_fmt_dim(v) for v in c.dims)
        if show_bbox:
            b0 = ",".join(_fmt_coord(v) for v in c.bbox_min)
            b1 = ",".join(_fmt_coord(v) for v in c.bbox_max)
            out.append(
                f"{c.name} dims {dx}x{dy}x{dz} bbox [{b0}]..[{b1}] tris {c.tris} {tag} vol {c.volume:.3g}"
            )
        else:
            out.append(f"{c.name} dims {dx}x{dy}x{dz} tris {c.tris} {tag} vol {c.volume:.3g}")
    if notes:
        for n in notes:
            out.append(f"note  {n}")
    max_overlaps = 8
    for a, b in overlaps[:max_overlaps]:
        out.append(f"warn  {a} overlaps {b}")
    if len(overlaps) > max_overlaps:
        out.append(f"warn  ... (+{len(overlaps) - max_overlaps} more overlaps)")
    for w in warnings:
        out.append(f"warn  {w}")
    return "\n".join(out)


def structured_error_hint(exc: Exception) -> dict[str, Any]:
    """Build a compact {code, line, fix} repair hint from a Chisel exception."""
    msg = str(exc)
    m = _LINE_RE.search(msg)
    line = int(m.group(1)) if m else getattr(exc, "line", None)
    cls_name = type(exc).__name__

    code = "EVAL_ERROR"
    fix = "Check syntax with eval('?') and retry."
    if cls_name == "ApprovalRequiredError":
        code = "APPROVAL_REQUIRED"
        fix = "Approve the pending action in the Chisel N-panel and retry."
    elif cls_name == "UserEditError" or "user edited this" in msg or "new user edits" in msg:
        code = "USER_EDIT"
        fix = "Respect the user's change, or acknowledge it with ack('name') and then edit."
    elif cls_name == "PermissionError":
        code = "PERMISSION_DENIED"
        fix = "Enable the required toggle in Chisel preferences or --profile."
    elif cls_name == "SelectorError":
        code = "EMPTY_SELECTOR"
        fix = "Inspect mesh bounds or use a broader selector (e.g. vertical, top, sides)."
    elif cls_name == "GeometryError":
        code = "GEOMETRY_ERROR"
        if "non-manifold" in msg.lower():
            fix = "Avoid coplanar boolean faces or run mesh_repair(); disable strict_manifold_gate for open shells."
        else:
            fix = "Verify primitive dimensions and boolean overlap before retrying."
    elif cls_name == "ParseError" or "line " in msg and "syntax" in msg.lower():
        code = "PARSE_ERROR"
        fix = "Use Chisel pipe DSL (not Python); call eval('?') for valid syntax."
    elif cls_name == "NameError":
        code = "UNDEFINED_NAME"
        fix = "Define the variable first, inspect scene names, or check eval('?modules')."

    return {"code": code, "line": line, "fix": fix}


def format_fail_summary(error_msg: str, lines: int, hint: dict[str, Any] | None = None) -> str:
    """Format a compact failure, repair hint, and rollback summary."""
    line1 = error_msg if error_msg.startswith("fail ") else f"fail {error_msg}"
    unit = "line" if lines == 1 else "lines"
    parts = [line1, f"rolled back {lines} {unit}"]
    if hint and hint.get("fix"):
        parts.append(f"fix [{hint['code']}]: {hint['fix']}")
    return "\n".join(parts)
