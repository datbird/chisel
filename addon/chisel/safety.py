"""Safety primitives for Chisel v2: AST sandbox, checkpoints, approval gate, and edit detection."""

from __future__ import annotations

import ast
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .prefs import ChiselConfig

_ALLOWED_IMPORTS = frozenset(
    {"math", "mathutils", "bmesh", "bpy", "collections", "itertools", "functools", "statistics"}
)
_BLOCKED_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
    }
)
_BLOCKED_ATTRS = frozenset(
    {
        "__builtins__",
        "__globals__",
        "__subclasses__",
        "__class__",
        "__bases__",
        "__mro__",
        "__code__",
        "__closure__",
        "__loader__",
        "__spec__",
    }
)


class ApprovalRequiredError(PermissionError):
    """Raised when an operation awaits user approval in the N-panel or bridge."""

    def __init__(self, approval_id: str, action: str, detail: str, cost_usd: float = 0.0):
        self.approval_id = approval_id
        self.action = action
        self.detail = detail
        self.cost_usd = cost_usd
        cost_txt = f" (est ${cost_usd:.2f})" if cost_usd > 0 else ""
        super().__init__(
            f"approval required [{approval_id}] for {action}{cost_txt}: {detail}. "
            "Approve in the Chisel N-panel and retry."
        )


def ast_check_python(code: str) -> None:
    """Validate raw Python code against Chisel's AST sandbox rules."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"python() syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS:
                    raise PermissionError(
                        f"python() sandbox blocked import '{alias.name}'"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod not in _ALLOWED_IMPORTS:
                raise PermissionError(
                    f"python() sandbox blocked import from '{node.module}'"
                )
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            raise PermissionError(f"python() sandbox blocked name '{node.id}'")
        elif isinstance(node, ast.Attribute) and node.attr in _BLOCKED_ATTRS:
            raise PermissionError(f"python() sandbox blocked attribute '{node.attr}'")


@dataclass
class PendingApproval:
    approval_id: str
    action: str
    detail: str
    fingerprint: str
    destructive: bool
    cost_usd: float = 0.0
    created_at: float = field(default_factory=time.time)
    status: str = "pending"  # pending | approved | rejected


class ApprovalQueue:
    """In-memory N-panel approval queue for destructive or paid actions."""

    def __init__(self) -> None:
        self.pending: dict[str, PendingApproval] = {}
        self.approved_fingerprints: set[str] = set()

    @staticmethod
    def _fingerprint(action: str, detail: str, cost_usd: float) -> str:
        raw = json.dumps([action, detail, round(cost_usd, 4)], separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def check(
        self,
        cfg: ChiselConfig,
        action: str,
        detail: str,
        *,
        destructive: bool = False,
        cost_usd: float = 0.0,
    ) -> None:
        """Enforce approval_gate policy; consume a matching pre-approval if present."""
        needs_gate = False
        if cost_usd > 0.0:
            needs_gate = True
        elif cfg.approval_gate == "all":
            needs_gate = True
        elif cfg.approval_gate == "destructive" and destructive:
            needs_gate = True

        if not needs_gate:
            return

        fp = self._fingerprint(action, detail, cost_usd)
        if fp in self.approved_fingerprints:
            self.approved_fingerprints.discard(fp)
            return

        for item in self.pending.values():
            if item.fingerprint == fp and item.status == "pending":
                raise ApprovalRequiredError(item.approval_id, action, detail, cost_usd=cost_usd)

        aid = uuid.uuid4().hex[:8]
        self.pending[aid] = PendingApproval(
            approval_id=aid,
            action=action,
            detail=detail,
            fingerprint=fp,
            destructive=destructive,
            cost_usd=cost_usd,
        )
        raise ApprovalRequiredError(aid, action, detail, cost_usd=cost_usd)

    def approve(self, approval_id: str | None = None) -> list[str]:
        """Approve one pending item or all pending items if approval_id is None."""
        approved: list[str] = []
        targets = (
            [self.pending[approval_id]]
            if approval_id is not None and approval_id in self.pending
            else list(self.pending.values())
        )
        for item in targets:
            if item.status == "pending":
                item.status = "approved"
                self.approved_fingerprints.add(item.fingerprint)
                approved.append(item.approval_id)
                self.pending.pop(item.approval_id, None)
        return approved

    def reject(self, approval_id: str | None = None) -> list[str]:
        rejected: list[str] = []
        targets = (
            [self.pending[approval_id]]
            if approval_id is not None and approval_id in self.pending
            else list(self.pending.values())
        )
        for item in targets:
            if item.status == "pending":
                item.status = "rejected"
                rejected.append(item.approval_id)
                self.pending.pop(item.approval_id, None)
        return rejected

    def list_pending(self) -> list[dict[str, Any]]:
        return [
            {
                "id": p.approval_id,
                "action": p.action,
                "detail": p.detail,
                "destructive": p.destructive,
                "cost_usd": p.cost_usd,
            }
            for p in self.pending.values()
            if p.status == "pending"
        ]


class CheckpointStore:
    """Named non-linear scene checkpoints backed by SceneSnapshot."""

    def __init__(self, max_items: int = 8) -> None:
        self._max_items = max_items
        self._store: dict[str, Any] = {}
        self._order: list[str] = []

    def save(self, name: str, scene: Any) -> str:
        from .rollback import SceneSnapshot

        if not isinstance(name, str) or not name.strip():
            raise ValueError("checkpoint name must be a non-empty string")
        key = name.strip()
        if key in self._store:
            self._store[key].discard()
            self._order.remove(key)
        while len(self._order) >= self._max_items:
            oldest = self._order.pop(0)
            self._store.pop(oldest).discard()
        self._store[key] = SceneSnapshot.capture(scene)
        self._order.append(key)
        return key

    def revert(self, name: str, scene: Any) -> str:
        from .rollback import SceneSnapshot

        key = name.strip()
        snap = self._store.get(key)
        if snap is None:
            avail = ", ".join(self._order) or "(none)"
            raise ValueError(f"checkpoint '{key}' not found; available: {avail}")
        snap.restore(scene)
        # Re-capture so the named checkpoint stays reusable.
        self._store[key] = SceneSnapshot.capture(scene)
        return key

    def names(self) -> list[str]:
        return list(self._order)

    def clear(self) -> None:
        for snap in self._store.values():
            snap.discard()
        self._store.clear()
        self._order.clear()


@dataclass
class PresenceState:
    """Tracks live agent status for the N-panel presence overlay."""

    busy: bool = False
    last_method: str = ""
    last_summary: str = ""
    last_updated: float = 0.0
    total_calls: int = 0

    def begin(self, method: str) -> None:
        self.busy = True
        self.last_method = method
        self.last_updated = time.time()
        self.total_calls += 1

    def end(self, summary: str = "") -> None:
        self.busy = False
        if summary:
            self.last_summary = summary.splitlines()[0][:80]
        self.last_updated = time.time()
