"""User-edit tracking: names what the user changed and guards it until the agent acknowledges it."""

from __future__ import annotations

import json
from typing import Any

import bpy

from .records import RECORD_VERSION, STABLE_CHANNELS, diff_record, record_scene

BASELINE_KEY = "chisel_baseline"
MAX_LISTED = 12


class UserEditError(PermissionError):
    """Raised when a batch would change something the user edited."""


def read_baseline(scene: Any) -> dict[str, Any] | None:
    """The object records Chisel stored in this scene, or None."""
    raw = scene.get(BASELINE_KEY)
    if not isinstance(raw, str):
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if data.get("version") != RECORD_VERSION or not isinstance(data.get("objects"), dict):
        return None
    return data


def comparable(baseline: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Baseline records, minus settings that another Blender version would store differently."""
    base = baseline["objects"]
    if list(baseline.get("blender", [])) == list(bpy.app.version[:2]):
        return base
    out = {}
    for name, rec in base.items():
        if name in cur:
            kept = {k: v for k, v in rec.items() if k in STABLE_CHANNELS}
            rec = {**cur[name], **kept}
        out[name] = rec
    return out


def describe(name: str, base: dict[str, Any] | None, cur: dict[str, Any] | None) -> str:
    """One line on how an object differs from Chisel's version. Empty when it does not."""
    if base is None and cur is None:
        return ""
    if base is None:
        return f"{name}: added"
    if cur is None:
        return f"{name}: deleted"
    parts = diff_record(base, cur)
    return f"{name}: {', '.join(parts.values())}" if parts else ""


class EditTracker:
    """Holds Chisel's last version of each object and the user's changes to it."""

    def __init__(self) -> None:
        self._last: dict[str, dict[str, Any]] | None = None
        # object name -> Chisel's own version (None when the user added the object)
        self.locks: dict[str, dict[str, Any] | None] = {}
        self.reported: set[str] = set()
        self._renamed: dict[str, str] = {}
        self._scene_uid: int | None = None

    def reset(self) -> None:
        self._last = None
        self.locks.clear()
        self.reported.clear()
        self._renamed.clear()

    def begin(self, scene: Any) -> dict[str, dict[str, Any]]:
        """Compare the scene to Chisel's last version and lock what the user changed."""
        cur = record_scene(scene)
        uid = int(getattr(scene, "session_uid", 0))
        if uid != self._scene_uid:
            self.reset()
        self._scene_uid = uid

        base = self._last
        if base is None:
            stored = read_baseline(scene)
            base = comparable(stored, cur) if stored is not None else cur

        # an emptied scene is a fresh start, not a list of deletions
        if base and not cur:
            self.reset()
            self._last = cur
            return cur

        self._renamed.update(self._renames(base, cur))
        for name in set(base) | set(cur):
            old, new = base.get(name), cur.get(name)
            if old is None or new is None or diff_record(old, new):
                self.locks.setdefault(name, old)
                self.reported.discard(name)
        for name in list(self.locks):
            # the user put it back
            if not self._line(name, cur):
                self.release([name])
        self._last = cur
        return cur

    @staticmethod
    def _renames(base: dict[str, Any], cur: dict[str, Any]) -> dict[str, str]:
        gone = {r["uid"]: n for n, r in base.items() if n not in cur and r.get("uid")}
        return {n: gone[r["uid"]] for n, r in cur.items() if n not in base and r.get("uid") in gone}

    def _line(self, name: str, cur: dict[str, Any]) -> str:
        if name in self._renamed:
            return f"{name}: renamed from {self._renamed[name]}"
        return describe(name, self.locks[name], cur.get(name))

    def news(self) -> list[str]:
        """Lines for edits the agent has not been told about yet."""
        cur = self._last or {}
        lines = [
            self._line(n, cur)
            for n in sorted(self.locks)
            if n not in self.reported and n not in self._renamed.values()
        ]
        lines = [ln for ln in lines if ln]
        if len(lines) > MAX_LISTED:
            lines = lines[:MAX_LISTED] + [f"{len(lines) - MAX_LISTED} more objects"]
        return lines

    def mark_reported(self) -> None:
        self.reported |= set(self.locks)

    def check_ack(self, names: list[str] | None) -> list[str]:
        """Names an ack() call covers. Refuses edits the agent has not seen."""
        if names is None:
            wanted = sorted(self.locks)
        else:
            wanted = [n for n in names if n in self.locks]
            missing = [n for n in names if n not in self.locks]
            if missing:
                raise ValueError(f"no user edit to acknowledge on: {', '.join(missing)}")
        unseen = [n for n in wanted if n not in self.reported]
        if unseen:
            cur = self._last or {}
            raise UserEditError(
                "new user edits, read them before ack(): "
                + "; ".join(filter(None, (self._line(n, cur) for n in unseen)))
            )
        return wanted + [self._renamed[n] for n in wanted if n in self._renamed]

    def release(self, names: list[str]) -> None:
        for n in names:
            self.locks.pop(n, None)
            self.reported.discard(n)
            self._renamed.pop(n, None)

    def guard(self, before: dict[str, Any], after: dict[str, Any], acked: set[str]) -> None:
        """Raise when a batch changed a locked object."""
        hits = []
        for name in sorted(self.locks):
            if name in acked:
                continue
            old, new = before.get(name), after.get(name)
            if old is None and new is None:
                continue
            if old is None or new is None or diff_record(old, new):
                hits.append(self._line(name, before) or name)
        if hits:
            names = ", ".join(f"'{h.split(':', 1)[0]}'" for h in hits)
            raise UserEditError(
                f"the user edited this, so it is locked: {'; '.join(hits)}. "
                f"Keep the edit, or call ack({names}) first to change it"
            )

    def commit(self, scene: Any, after: dict[str, Any], acked: set[str]) -> None:
        """Accept a finished batch as Chisel's new version."""
        self.release(sorted(acked))
        self._last = after
        self.store(scene)

    def store(self, scene: Any) -> None:
        """Keep Chisel's version in the file, so edits made in another session are seen too."""
        objects = dict(self._last or {})
        for name, base in self.locks.items():
            if base is None:
                objects.pop(name, None)
            else:
                objects[name] = base
        scene[BASELINE_KEY] = json.dumps(
            {
                "version": RECORD_VERSION,
                "blender": list(bpy.app.version[:2]),
                "objects": objects,
            },
            separators=(",", ":"),
        )

    def adopt(self, scene: Any, base: dict[str, dict[str, Any] | None]) -> None:
        """Lock edits that were carried in from the user's file."""
        if self._last is None:
            self._last = {}
            self._scene_uid = int(getattr(scene, "session_uid", 0))
        self._last = record_scene(scene)
        for name, rec in base.items():
            self.locks[name] = rec
            self.reported.add(name)

    def resync(self, scene: Any) -> None:
        """Re-read after a rollback, which can rebuild objects under new ids."""
        self._last = record_scene(scene)
