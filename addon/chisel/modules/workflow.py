"""Toggleable, harness-agnostic Quality Factory workflow engine for Chisel v2."""

from __future__ import annotations

import fnmatch
import json
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..prefs import VALID_WORKFLOW_MODES, VALID_WORKFLOW_STYLES

try:
    import bpy
except ImportError:  # pragma: no cover - pure-Python unit tests run without bpy
    bpy = None

STYLE_RUBRICS: dict[str, list[str]] = {
    "stylized-realism": [
        "Silhouette reads clearly in solid black with dynamic posture and weight",
        "Anatomy and joints blend organically with zero disconnected capsule or ball-joint seams",
        "Face and eyes sit inside sculpted sockets and brows with readable expression, never pasted-on spheres",
        "Clothing and props show drape, thickness, and contact tension rather than stiff primitives",
        "Materials show tactile micro-detail and roughness breakup under directional light",
        "Hero camera frames the character's sculpted front 3/4 face and expression cleanly (never shot from behind) with readable depth",
    ],
    "photoreal": [
        "Proportions, edge bevels, and micro-imperfections match real physical objects",
        "PBR materials show realistic roughness variation, wear, and contact grounding",
        "Assembly joints, fasteners, and light falloff hold up at close-up range",
    ],
    "stylized-toon": [
        "Bold graphic silhouette with clear, appealing exaggeration",
        "Clear big, medium, and small shape hierarchy with expressive focal features",
        "Cohesive color palette and intentional shading planes",
    ],
    "game-prop": [
        "Hero silhouette reads cleanly at gameplay distance and close-up",
        "Functional structural attachments with clean edge bevels and wear logic",
        "Zero floating parts, inverted normals, or non-manifold geometry",
    ],
    "architectural": [
        "Consistent human-scale clearances, proportions, and structural load paths",
        "Trim, molding, and recessed openings create real physical depth",
        "Grounded contact at floors and walls with clear light and shadow hierarchy",
    ],
    "custom": [],
}

REF_VIEWS = ("iso", "front", "right", "back", "left", "top", "camera")
_HERO_KEYWORDS = ("hero", "character", "subject", "creature", "figure", "protagonist", "mascot", "avatar")


def _pattern_matches(name: str, pattern: str) -> bool:
    pat = (pattern or "*").strip()
    if not pat or pat == "*":
        return True
    for part in pat.split(","):
        p = part.strip()
        if not p:
            continue
        if p == "*" or fnmatch.fnmatch(name, p) or name == p:
            return True
    return False


def _targets_overlap(cap_target: str | None, item_target: str) -> bool:
    it = (item_target or "*").strip()
    ct = (cap_target or "").strip()
    if it == "*":
        return True
    # Non-wildcard items MUST have an isolated target capture (not a wide full-scene shot).
    if not ct:
        return False
    if ct == it:
        return True
    it_parts = [p.strip() for p in it.split(",") if p.strip()]
    ct_parts = [p.strip() for p in ct.split(",") if p.strip()]
    for cp in ct_parts:
        for ip in it_parts:
            if cp == ip or fnmatch.fnmatch(cp.rstrip("*"), ip) or fnmatch.fnmatch(ip.rstrip("*"), cp):
                return True
    return False


@dataclass
class CaptureRecord:
    path: str
    view: str
    mode: str
    overlay: str
    engine: str
    target: str | None
    seq: int


@dataclass
class ScoreEntry:
    criterion: str
    score: int
    evidence: str = ""


@dataclass
class ChecklistItem:
    id: str
    desc: str
    target: str = "*"
    is_hero: bool = False
    status: str = "pending"  # pending | building | rework | passed
    round: int = 1
    last_build_seq: int = 0
    last_critic_seq: int = 0
    scores: list[ScoreEntry] = field(default_factory=list)
    flaws: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class QualityFactory:
    """Session-scoped Quality Factory state machine and Creative Brief gate."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active: bool = False
        self.goal: str = ""
        self.style: str = "stylized-realism"
        self.brief: list[str] = []
        self.rubric: list[str] = []
        self.items: dict[str, ChecklistItem] = {}
        self.final_item: ChecklistItem = ChecklistItem(
            id="final", desc="Final hero scene composition and look-dev", target="*", is_hero=False
        )
        self.min_score: int = 4
        self.max_rounds: int = 3
        self.require_hero_refinement: bool = True
        self.captures: list[CaptureRecord] = []
        self.refs: dict[str, str] = {}
        self._seq: int = 0

    def set_ref(self, view: str, path: str) -> str:
        """Anchor a view to concept art, so later passes cannot drift from it."""
        key = str(view).strip().lower()
        if key not in REF_VIEWS:
            raise ValueError(f"reference view must be one of {', '.join(REF_VIEWS)}")
        img = Path(str(path)).expanduser().resolve()
        if not img.is_file() or img.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise ValueError(f"reference must be an existing png, jpg or webp file: {path}")
        self.refs[key] = str(img)
        return f"concept art set for {key}. Check with capture(view='{key}', mode='compare')"

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def record_capture(
        self,
        path: str,
        view: str,
        mode: str,
        overlay: str,
        engine: str,
        target: str | None,
    ) -> None:
        ov = str(overlay or "none").strip().lower()
        if ov == "sil":
            ov = "silhouette"
        self.captures.append(
            CaptureRecord(
                path=str(path),
                view=str(view),
                mode=str(mode),
                overlay=ov,
                engine=str(engine),
                target=str(target) if target else None,
                seq=self._next_seq(),
            )
        )
        if len(self.captures) > 64:
            self.captures = self.captures[-64:]

    def mark_build_changed(self, changed_names: list[str]) -> None:
        if not self.active or not changed_names:
            return
        seq = self._next_seq()
        self.final_item.last_build_seq = seq
        if self.final_item.status == "passed":
            self.final_item.status = "pending"
        for item in self.items.values():
            if any(_pattern_matches(n, item.target) for n in changed_names):
                item.last_build_seq = seq
                if item.status == "pending":
                    item.status = "building"

    def start(
        self,
        goal: str,
        style: str = "stylized-realism",
        brief: list[str] | None = None,
        items: list[Any] | None = None,
        min_score: int = 4,
        max_rounds: int = 3,
        require_hero_refinement: bool = True,
    ) -> str:
        goal_s = str(goal or "").strip()
        if not goal_s:
            raise ValueError("workflow_start requires a non-empty goal string")
        style_k = str(style or "stylized-realism").strip().lower()
        if style_k not in STYLE_RUBRICS:
            raise ValueError(f"unknown style '{style}'; expected {VALID_WORKFLOW_STYLES}")
        if isinstance(min_score, bool) or not isinstance(min_score, int) or not 1 <= min_score <= 5:
            raise ValueError(f"min_score must be an integer 1..5, got {min_score}")
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or not 1 <= max_rounds <= 10:
            raise ValueError(f"max_rounds must be an integer 1..10, got {max_rounds}")

        if not isinstance(brief, (list, tuple)):
            raise ValueError("workflow_start requires brief=[...] with at least 2 subjective artistic goals")
        parsed_brief = [str(g).strip() for g in brief if str(g).strip()]
        if len(parsed_brief) < 2:
            raise ValueError("workflow_start requires at least 2 non-empty artistic goals in brief=[...]")

        if not isinstance(items, (list, tuple)) or len(items) < 1:
            raise ValueError("workflow_start requires items=[...] with at least 1 checklist item")

        parsed_items: dict[str, ChecklistItem] = {}
        for idx, raw in enumerate(items):
            if isinstance(raw, str):
                iid = raw.strip()
                desc = iid
                target = "*"
                is_hero = idx == 0 or any(k in iid.lower() for k in _HERO_KEYWORDS)
            elif isinstance(raw, (list, tuple)) and len(raw) in (2, 3, 4):
                iid = str(raw[0]).strip()
                desc = str(raw[1]).strip()
                target = str(raw[2]).strip() if len(raw) >= 3 and raw[2] is not None else "*"
                if len(raw) == 4:
                    is_hero = bool(raw[3])
                else:
                    text_l = f"{iid} {desc}".lower()
                    is_hero = idx == 0 or any(k in text_l for k in _HERO_KEYWORDS)
            else:
                raise ValueError(
                    f"checklist item must be 'id' or (id, desc[, target[, is_hero]]), got {raw!r}"
                )
            if not iid or iid.lower() == "final":
                raise ValueError(f"invalid checklist item id {iid!r} ('final' is reserved)")
            if iid in parsed_items:
                raise ValueError(f"duplicate checklist item id '{iid}'")
            parsed_items[iid] = ChecklistItem(
                id=iid, desc=desc, target=target or "*", is_hero=is_hero
            )

        refs = self.refs
        self.reset()
        self.refs = refs
        self.active = True
        self.goal = goal_s
        self.style = style_k
        self.brief = parsed_brief
        combined = list(parsed_brief)
        for rule in STYLE_RUBRICS[style_k]:
            if rule not in combined:
                combined.append(rule)
        self.rubric = combined
        self.items = parsed_items
        self.min_score = min_score
        self.max_rounds = max_rounds
        self.require_hero_refinement = bool(require_hero_refinement)

        lines = [
            f"FACTORY STARTED [{self.style}] goal='{self.goal}' min_score={self.min_score}/5 max_rounds={self.max_rounds}",
            f"brief: {len(self.brief)} scene goals + {len(self.rubric) - len(self.brief)} style rules ({len(self.rubric)} total)",
            "checklist:",
        ]
        for it in self.items.values():
            tag = "HERO" if it.is_hero else "item"
            lines.append(f"  - {it.id} ({tag}, target='{it.target}'): {it.desc}")
        lines.append("next: build first item, capture clay+silhouette close-ups for HERO items, then run workflow_critic + workflow_review.")
        return "\n".join(lines)

    def _get_item(self, item_id: str) -> ChecklistItem:
        if not self.active:
            raise ValueError("no active Quality Factory session; call workflow_start(...) first")
        key = str(item_id or "").strip()
        if key == "final":
            return self.final_item
        if key not in self.items:
            known = ", ".join(list(self.items.keys()) + ["final"])
            raise ValueError(f"unknown checklist item '{key}'; valid items: {known}")
        return self.items[key]

    def update_item(self, item_id: str, status: str, note: str = "") -> str:
        item = self._get_item(item_id)
        st = str(status or "").strip().lower()
        if st not in ("pending", "building", "ready"):
            raise ValueError("workflow_item status must be 'pending', 'building', or 'ready'")
        if st == "building":
            item.status = "building"
        elif st == "pending":
            item.status = "pending"
        else:
            if item.status == "pending":
                item.status = "building"
        if note and str(note).strip():
            item.notes.append(str(note).strip())
        return f"item '{item.id}' status={item.status} round={item.round}" + (f" ({note})" if note else "")

    def _recent_captures_for(self, item: ChecklistItem) -> list[CaptureRecord]:
        return [
            c
            for c in self.captures
            if c.seq >= item.last_build_seq and _targets_overlap(c.target, item.target)
        ]

    def missing_captures(self, item: ChecklistItem) -> list[str]:
        recent = self._recent_captures_for(item)
        overlays = {c.overlay for c in recent}
        missing: list[str] = []
        if item.id == "final":
            if "none" not in overlays:
                missing.append("capture(view='camera', engine='cycles', overlay='none')")
            return missing
        if item.is_hero:
            if "clay" not in overlays:
                missing.append(f"capture(mode='sheet4', overlay='clay', target='{item.target}')")
            if "silhouette" not in overlays:
                missing.append(f"capture(view='right', overlay='silhouette', target='{item.target}')")
        else:
            if not overlays:
                missing.append(f"capture(mode='sheet4', overlay='clay', target='{item.target}')")
        return missing

    def _parse_scores(self, scores: Any) -> list[ScoreEntry]:
        if not isinstance(scores, (list, tuple)) or len(scores) < 1:
            raise ValueError("workflow_review requires non-empty scores=[...]")
        out: list[ScoreEntry] = []
        for idx, raw in enumerate(scores):
            if isinstance(raw, int) and not isinstance(raw, bool):
                crit = self.rubric[idx] if idx < len(self.rubric) else f"criterion_{idx + 1}"
                sc = raw
                ev = ""
            elif isinstance(raw, (list, tuple)) and len(raw) in (2, 3):
                c_raw = raw[0]
                if isinstance(c_raw, int) and not isinstance(c_raw, bool) and 0 <= c_raw < len(self.rubric):
                    crit = self.rubric[c_raw]
                else:
                    crit = str(c_raw).strip()
                if isinstance(raw[1], bool) or not isinstance(raw[1], (int, float)):
                    raise ValueError(f"score must be an integer 1..5, got {raw[1]!r}")
                sc = int(round(float(raw[1])))
                ev = str(raw[2]).strip() if len(raw) == 3 else ""
            else:
                raise ValueError(
                    f"score entry must be int or (criterion, score[, evidence]), got {raw!r}"
                )
            if not 1 <= sc <= 5:
                raise ValueError(f"score must be 1..5, got {sc} for '{crit}'")
            out.append(ScoreEntry(criterion=crit, score=sc, evidence=ev))
        return out

    def review(
        self,
        item_id: str,
        scores: Any,
        flaws: list[str] | None = None,
        verdict: str = "auto",
        note: str = "",
        mesh_issues: list[str] | None = None,
        from_critic: bool = False,
    ) -> str:
        item = self._get_item(item_id)
        if item.id == "final":
            open_items = [it.id for it in self.items.values() if it.status != "passed"]
            if open_items:
                return (
                    f"BLOCKED [final]: checklist items not passed yet: {', '.join(open_items)}. "
                    "Pass every checklist item before final review."
                )

        missing_caps = self.missing_captures(item)
        if missing_caps:
            item.status = "rework"
            return (
                f"BLOCKED [{item.id} r{item.round}]: missing fresh visual inspection captures after latest edit. "
                "Run: " + " ; ".join(missing_caps)
            )

        if mesh_issues:
            item.status = "rework"
            item.flaws = list(mesh_issues)
            return (
                f"REWORK [{item.id} r{item.round}]: objective geometry defects found: "
                + "; ".join(mesh_issues[:6])
            )

        parsed_scores = self._parse_scores(scores)
        parsed_flaws = [str(f).strip() for f in (flaws or []) if str(f).strip()]
        v_mode = str(verdict or "auto").strip().lower()
        if v_mode not in ("auto", "pass", "rework", "fail", "reject"):
            raise ValueError("verdict must be 'auto', 'pass', or 'rework'")

        item.scores = parsed_scores
        item.flaws = parsed_flaws
        if note and str(note).strip():
            item.notes.append(str(note).strip())

        low = [s for s in parsed_scores if s.score < self.min_score]
        avg = sum(s.score for s in parsed_scores) / len(parsed_scores)

        # Prevent forged from_critic=True without calling workflow_critic(id) after the latest build.
        if from_critic and (item.last_critic_seq == 0 or item.last_critic_seq < item.last_build_seq):
            item.status = "rework"
            return (
                f"BLOCKED [{item.id} r{item.round}]: from_critic=True requires calling workflow_critic('{item.id}') "
                "after the latest edit and inspecting the rendered close-ups before submitting scores."
            )

        # Anti-rubber-stamp gate: passing scores must include concrete visual evidence (not bare uniform [4,4,4,...]).
        would_pass = (not low) and (not parsed_flaws) and (v_mode not in ("rework", "fail", "reject"))
        has_evidence = any(len(s.evidence) >= 6 for s in parsed_scores) or len(str(note or "").strip()) >= 12
        all_identical = len(parsed_scores) >= 3 and len({s.score for s in parsed_scores}) == 1
        if would_pass and not has_evidence and all_identical:
            item.status = "rework"
            return (
                f"BLOCKED [{item.id} r{item.round}]: bare uniform score array {[s.score for s in parsed_scores]} "
                "without visual evidence is rejected (anti-rubber-stamp gate). "
                "Provide per-criterion evidence tuples (idx, score, 'what you observed') or a concrete visual note=."
            )

        # Anti-mimicry gate: on round 1 of a hero asset, block self-rubber-stamping
        # so the agent does at least one targeted sculpt/refinement pass.
        if (
            item.is_hero
            and self.require_hero_refinement
            and item.round <= 1
            and not from_critic
            and not low
            and not parsed_flaws
            and v_mode != "rework"
            and self.max_rounds > 1
        ):
            item.status = "rework"
            item.round += 1
            return (
                f"REWORK [{item.id} r1->r{item.round}]: hero pass-1 self-approval blocked (anti-mimicry gate). "
                "Inspect your clay and silhouette close-ups for toy/blocky proportions, eye socket depth, joint seams, or stiff drapery; "
                "refine with sculpt_push/sculpt_inflate/sculpt_smooth/organic_join, re-capture clay+silhouette, and re-review (or pass via blind critic)."
            )

        needs_rework = bool(low or parsed_flaws or v_mode in ("rework", "fail", "reject"))
        if needs_rework:
            if item.round >= self.max_rounds and v_mode == "pass":
                item.status = "passed"
                return (
                    f"PASSED [{item.id} r{item.round}/{self.max_rounds} CAP] avg={avg:.1f}/5 "
                    f"(revision cap reached; {len(low)} low scores, {len(parsed_flaws)} open notes)."
                )
            item.status = "rework"
            if item.round < self.max_rounds:
                item.round += 1
            reasons: list[str] = []
            for s in low:
                reasons.append(f"{s.score}/5 '{s.criterion}'" + (f" ({s.evidence})" if s.evidence else ""))
            for fl in parsed_flaws:
                reasons.append(f"flaw: {fl}")
            return (
                f"REWORK [{item.id} -> round {item.round}/{self.max_rounds}] avg={avg:.1f}/5. "
                "Fix: " + " | ".join(reasons)
            )

        item.status = "passed"
        remaining = [it.id for it in self.items.values() if it.status != "passed"]
        if item.id == "final":
            next_hint = "ALL GATES PASSED. Scene is ready for export()."
        elif remaining:
            next_hint = f"next open item: '{remaining[0]}'"
        else:
            next_hint = "all checklist items passed; run final Cycles capture + workflow_review('final', ...)."
        return f"PASSED [{item.id} r{item.round}] avg={avg:.1f}/5. {next_hint}"

    def critic(
        self,
        item_id: str = "final",
        images: list[str] | None = None,
        critic_cmd: str = "",
    ) -> str:
        item = self._get_item(item_id)
        if images:
            img_paths = [str(p) for p in images if str(p).strip()]
        else:
            recent = self._recent_captures_for(item)
            if not recent:
                recent = self.captures[-4:]
            img_paths = [c.path for c in recent[-6:]]

        if not img_paths:
            missing = self.missing_captures(item)
            hint = " ; ".join(missing) if missing else "capture(mode='sheet4', overlay='clay')"
            return f"CRITIC_NEEDS_CAPTURES [{item.id}]: no rendered images recorded yet. Run: {hint}"

        item.last_critic_seq = self._next_seq()

        payload = {
            "goal": self.goal,
            "style": self.style,
            "item_id": item.id,
            "item_desc": item.desc,
            "target": item.target,
            "round": item.round,
            "min_score": self.min_score,
            "rubric": self.rubric,
            "images": img_paths,
            "concept_art": self.refs,
        }

        cmd_tpl = str(critic_cmd or "").strip()
        if cmd_tpl:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", prefix="chisel_critic_", delete=False, encoding="utf-8"
            ) as fh:
                json.dump(payload, fh, indent=2)
                brief_path = fh.name
            try:
                images_arg = " ".join(shlex.quote(p) for p in img_paths)
                cmd_str = cmd_tpl.replace("{brief_json}", shlex.quote(brief_path)).replace(
                    "{images}", images_arg
                )
                proc = subprocess.run(
                    shlex.split(cmd_str),
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                out = (proc.stdout or "").strip()
                err = (proc.stderr or "").strip()
                if proc.returncode != 0:
                    raise RuntimeError(f"critic command failed (rc={proc.returncode}): {err[:300]}")
                return f"BLIND_CRITIC_RESULT [{item.id}]:\n{out}"
            finally:
                try:
                    Path(brief_path).unlink(missing_ok=True)
                except OSError:
                    pass

        # Harness-agnostic blind critic handoff packet (for Agent / invoke_subagent / external reviewer).
        rubric_lines = "\n".join(f"  {i}. {r}" for i, r in enumerate(self.rubric))
        img_lines = "\n".join(f"  - {p}" for p in img_paths)
        ref_lines = "".join(f"  - {v}: {p}\n" for v, p in self.refs.items())
        if ref_lines:
            ref_lines = f"Concept art to match (proportions, silhouette, colors):\n{ref_lines}"
        return (
            f"BLIND_CRITIC_PACKET [{item.id} r{item.round}]:\n"
            "Dispatch a fresh-context visual critic with ONLY this packet (never pass modeling code):\n"
            f"Goal: {self.goal} | Style: {self.style} | Item: {item.id} ({item.desc}) | Target: {item.target}\n"
            f"Images to inspect (or call chisel capture() directly on target='{item.target}'):\n{img_lines}\n{ref_lines}"
            f"Score each criterion 1-5 (pass >= {self.min_score}) with brief visual evidence and list concrete visual flaws "
            "(blocky/toy forms, disconnected joints, pasted-on eyes, stiff silhouette, flat materials, rear hero camera):\n"
            f"{rubric_lines}\n"
            f"Then log the critic's verdict via: workflow_review('{item.id}', scores=[(0,4,'evidence'),...], flaws=[...], from_critic=True)"
        )

    def status(self) -> str:
        if not self.active:
            return "FACTORY IDLE: call workflow_start(goal=..., style=..., brief=[...], items=[...]) to begin."
        lines = [
            f"FACTORY [{self.style}] goal='{self.goal}' min_score={self.min_score}/5 max_rounds={self.max_rounds}",
            "items:",
        ]
        for it in list(self.items.values()) + [self.final_item]:
            recent = self._recent_captures_for(it)
            ovs = sorted({c.overlay for c in recent})
            ov_s = ",".join(ovs) if ovs else "none"
            sc_s = (
                f"min={min(s.score for s in it.scores)}/5"
                if it.scores
                else "unscored"
            )
            tag = "HERO" if it.is_hero else ("FINAL" if it.id == "final" else "item")
            lines.append(f"  {it.id} [{tag}] {it.status} r{it.round}/{self.max_rounds} caps=[{ov_s}] {sc_s}")
        ok, msg = self.check_export_ready()
        lines.append(f"export_gate: {'READY' if ok else 'BLOCKED - ' + msg}")
        return "\n".join(lines)

    def check_export_ready(self) -> tuple[bool, str]:
        if not self.active:
            return (False, "Factory Mode is ON but workflow_start(...) was not called")
        unpassed = [it.id for it in self.items.values() if it.status != "passed"]
        if unpassed:
            return (False, f"checklist items not passed: {', '.join(unpassed)}")
        if self.final_item.status != "passed":
            return (False, "final visual review not passed (run workflow_review('final', ...))")
        return (True, "ok")


# ---------------------------------------------------------------------------
# Chisel DSL operations (?workflow)
# ---------------------------------------------------------------------------


def _require_factory_state(ctx: Any) -> QualityFactory:
    wf = getattr(ctx, "workflow", None)
    if wf is None:
        wf = QualityFactory()
        ctx.workflow = wf
    return wf


def _collect_mesh_issues(target: str) -> list[str]:
    if bpy is None:
        return []
    scene = bpy.context.scene
    matched = [
        o
        for o in scene.objects
        if o.type == "MESH" and o.visible_get() and _pattern_matches(o.name, target)
    ]
    if not matched:
        return [f"no visible MESH objects match target '{target}'"]
    issues: list[str] = []
    for obj in matched:
        if obj.data is None or len(obj.data.polygons) == 0:
            issues.append(f"'{obj.name}' has 0 polygons")
    return issues


def op_workflow_mode(ctx: Any, mode: str = "factory", style: str | None = None) -> None:
    """Toggle Quality Factory mode ('factory' or 'off') and optional default style."""
    m = str(mode or "factory").strip().lower()
    if m not in VALID_WORKFLOW_MODES:
        raise ValueError(f"workflow_mode must be one of {VALID_WORKFLOW_MODES}, got {mode!r}")
    ctx.config.workflow_mode = m
    if style is not None:
        st = str(style).strip().lower()
        if st not in VALID_WORKFLOW_STYLES:
            raise ValueError(f"workflow style must be one of {VALID_WORKFLOW_STYLES}, got {style!r}")
        ctx.config.workflow_style = st
    ctx.record_note(f"workflow_mode='{ctx.config.workflow_mode}' style='{ctx.config.workflow_style}'")


def op_workflow_start(
    ctx: Any,
    goal: str,
    style: str | None = None,
    brief: list[str] | None = None,
    items: list[Any] | None = None,
    min_score: int | None = None,
    max_rounds: int | None = None,
    require_hero_refinement: bool = True,
) -> None:
    """Start a Quality Factory run with a required Creative Brief of subjective artistic goals."""
    wf = _require_factory_state(ctx)
    st = style if style is not None else getattr(ctx.config, "workflow_style", "stylized-realism")
    ms = min_score if min_score is not None else int(getattr(ctx.config, "workflow_min_score", 4))
    mr = max_rounds if max_rounds is not None else int(getattr(ctx.config, "workflow_max_rounds", 3))
    summary = wf.start(
        goal=goal,
        style=st,
        brief=brief,
        items=items,
        min_score=ms,
        max_rounds=mr,
        require_hero_refinement=require_hero_refinement,
    )
    ctx.record_note(summary)


def op_workflow_item(ctx: Any, id: str, status: str = "building", note: str = "") -> None:
    """Update a checklist item's working state ('pending', 'building', 'ready') and notes."""
    wf = _require_factory_state(ctx)
    ctx.record_note(wf.update_item(id, status, note=note))


def op_workflow_review(
    ctx: Any,
    id: str,
    scores: Any,
    flaws: list[str] | None = None,
    verdict: str = "auto",
    note: str = "",
    from_critic: bool = False,
) -> None:
    """Score a checklist item (or 'final') against the Creative Brief and enforce visual gates."""
    wf = _require_factory_state(ctx)
    seen_reviews: set[str] = getattr(ctx, "_workflow_reviewed_ids", set())
    key = str(id or "").strip()
    if len(seen_reviews) >= 1 and key not in seen_reviews:
        raise ValueError(
            "batching multiple workflow_review() calls in one eval() is blocked; "
            "review and critique one checklist item per turn."
        )
    item = wf._get_item(id)
    mesh_issues = _collect_mesh_issues(item.target)
    msg = wf.review(
        item_id=id,
        scores=scores,
        flaws=flaws,
        verdict=verdict,
        note=note,
        mesh_issues=mesh_issues,
        from_critic=bool(from_critic),
    )
    seen_reviews.add(key)
    ctx._workflow_reviewed_ids = seen_reviews
    ctx.record_note(msg)


def op_workflow_critic(
    ctx: Any,
    id: str = "final",
    images: list[str] | None = None,
) -> None:
    """Run configured CHISEL_CRITIC_CMD or return a blind Art Director critic handoff packet."""
    wf = _require_factory_state(ctx)
    cmd = getattr(ctx.config, "workflow_critic_cmd", "")
    ctx.record_note(wf.critic(item_id=id, images=images, critic_cmd=cmd))


def op_workflow_ref(ctx: Any, view: str, path: str) -> None:
    """Set concept art for one view of the hero."""
    ctx.record_note(_require_factory_state(ctx).set_ref(view, path))


def op_workflow_status(ctx: Any) -> None:
    """Print the current Quality Factory checklist, capture coverage, scores, and export gate."""
    wf = _require_factory_state(ctx)
    ctx.record_note(wf.status())
