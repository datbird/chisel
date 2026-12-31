"""Pure-Python unit tests for Chisel v2 preferences, safety gates, sub-specs, and GBNF."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_ROOT = REPO_ROOT / "addon"
if str(ADDON_ROOT) not in sys.path:
    sys.path.insert(0, str(ADDON_ROOT))

from chisel.lang.gbnf import CHISEL_GBNF
from chisel.modules import MODULE_SPECS, require_flag, subspec_text
from chisel.prefs import ChiselConfig
from chisel.safety import ApprovalQueue, ApprovalRequiredError, ast_check_python
from chisel.summary import format_fail_summary, structured_error_hint
from chisel_mcp import server as mcp_server


def test_profiles_and_defaults():
    lean = ChiselConfig.for_profile("lean")
    assert lean.profile == "lean"
    assert lean.strict_manifold_gate is True
    assert lean.prefer_modifiers is False
    assert lean.module_mesh_uv is False
    assert lean.module_nodes is False
    assert lean.module_lighting_render is False
    assert lean.module_rig_anim is False
    assert lean.module_assets is False
    assert lean.module_gen3d is False
    assert lean.module_macro_memory is False

    studio = ChiselConfig.for_profile("studio")
    assert studio.prefer_modifiers is True
    assert studio.module_mesh_uv is True
    assert studio.module_nodes is True
    assert studio.module_lighting_render is True
    assert studio.module_rig_anim is False
    assert studio.module_assets is False
    assert studio.allow_compositor_edits is False

    full = ChiselConfig.for_profile("full")
    assert full.module_rig_anim is True
    assert full.module_macro_memory is True
    # External and paid bridges MUST remain OFF even in full profile
    assert full.module_assets is False
    assert full.module_gen3d is False
    assert full.gen3d_allow_paid_apis is False


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("CHISEL_PROFILE", "studio")
    monkeypatch.setenv("CHISEL_OPT_STRICT_MANIFOLD_GATE", "0")
    monkeypatch.setenv("CHISEL_OPT_APPROVAL_GATE", "all")
    monkeypatch.setenv("CHISEL_OPT_MODULE_ASSETS", "1")
    cfg = ChiselConfig.from_env()
    assert cfg.profile == "studio"
    assert cfg.strict_manifold_gate is False
    assert cfg.approval_gate == "all"
    assert cfg.module_assets is True
    assert "polyhaven" in cfg.active_asset_providers()
    assert "sketchfab" not in cfg.active_asset_providers()


def test_require_flag_enforces_toggle():
    lean = ChiselConfig.for_profile("lean")
    with pytest.raises(PermissionError, match="module_nodes=False"):
        require_flag(lean, "module_nodes", "nodes_dump")
    studio = ChiselConfig.for_profile("studio")
    require_flag(studio, "module_nodes", "nodes_dump")


def test_subspecs_on_demand():
    lean = ChiselConfig.for_profile("lean")
    listing = subspec_text("modules", lean)
    assert "enabled modules: scene" in listing
    for topic in MODULE_SPECS:
        txt = subspec_text(topic, lean)
        # the scan tools are a whole trade of their own; one page read once beats five short ones
        assert len(txt) < (3200 if topic == "scan" else 700 if topic == "parts" else 600), topic
    with pytest.raises(ValueError, match="unknown spec topic"):
        subspec_text("nonexistent", lean)


def test_eval_question_module_fallback(monkeypatch):
    def _boom(*_a, **_kw):
        raise RuntimeError("no bridge")

    monkeypatch.setattr(mcp_server, "Client", _boom)
    out = mcp_server.eval("?nodes")
    assert "nodes_dump" in out
    assert "pbr_folder" in out


def test_ast_sandbox_blocks_unsafe_and_allows_bpy():
    ast_check_python("import math\nfrom mathutils import Vector\nx = math.sqrt(4) + Vector((1,2,3)).x\n")
    for bad in (
        "import os\nos.system('id')",
        "from subprocess import Popen",
        "__import__('os')",
        "open('/etc/passwd')",
        "x = ().__class__.__subclasses__()",
        "eval('1+1')",
    ):
        with pytest.raises(PermissionError):
            ast_check_python(bad)


def test_approval_queue_lifecycle():
    q = ApprovalQueue()
    cfg = ChiselConfig(approval_gate="destructive")
    # Non-destructive free op passes immediately
    q.check(cfg, "eval", "box(1)", destructive=False, cost_usd=0.0)
    # Destructive op raises ApprovalRequiredError
    with pytest.raises(ApprovalRequiredError) as ei:
        q.check(cfg, "delete", "delete box", destructive=True)
    aid = ei.value.approval_id
    assert len(q.list_pending()) == 1
    # Approving unlocks exactly one matching retry
    assert q.approve(aid) == [aid]
    q.check(cfg, "delete", "delete box", destructive=True)
    # Second unapproved destructive op requires approval again
    with pytest.raises(ApprovalRequiredError):
        q.check(cfg, "delete", "delete box", destructive=True)
    # Paid op always requires approval even if approval_gate == "off"
    cfg_off = ChiselConfig(approval_gate="off")
    with pytest.raises(ApprovalRequiredError, match=r"est \$0\.25"):
        q.check(cfg_off, "gen3d_paid_submit", "meshy: mug", destructive=False, cost_usd=0.25)


def test_gbnf_grammar_present():
    assert "pipe_chain" in CHISEL_GBNF
    assert "assign" in CHISEL_GBNF


def test_structured_error_hint_and_summary():
    hint = structured_error_hint(PermissionError("nodes_dump is disabled"))
    assert hint["code"] == "PERMISSION_DENIED"
    summary = format_fail_summary("fail line 1: nodes_dump is disabled", 1, hint=hint)
    assert "rolled back 1 line" in summary
    assert "fix [PERMISSION_DENIED]:" in summary


def test_overlap_summary_cap():
    from chisel.summary import format_ok_summary

    pairs = [(f"A{i}", f"B{i}") for i in range(15)]
    summary = format_ok_summary(1, 5.0, [], [], pairs)
    warn_lines = [ln for ln in summary.splitlines() if ln.startswith("warn ")]
    assert len(warn_lines) == 9
    assert "(+7 more overlaps)" in warn_lines[-1]


def test_workflow_toggle_env_and_instructions(monkeypatch):
    # Default is OFF with zero extra MCP instruction tokens
    cfg_default = ChiselConfig.for_profile("studio")
    assert cfg_default.workflow_mode == "off"
    assert "workflow" not in cfg_default.enabled_modules()
    monkeypatch.delenv("CHISEL_WORKFLOW", raising=False)
    monkeypatch.delenv("CHISEL_OPT_WORKFLOW_MODE", raising=False)
    assert "FACTORY ON" not in mcp_server._default_instructions()

    # Env shorthand turns Quality Factory ON cleanly
    monkeypatch.setenv("CHISEL_WORKFLOW", "factory")
    monkeypatch.setenv("CHISEL_STYLE", "photoreal")
    monkeypatch.setenv("CHISEL_OPT_WORKFLOW_MIN_SCORE", "5")
    cfg_on = ChiselConfig.from_env()
    assert cfg_on.workflow_mode == "factory"
    assert cfg_on.workflow_style == "photoreal"
    assert cfg_on.workflow_min_score == 5
    assert "workflow" in cfg_on.enabled_modules()
    expected_inst = mcp_server._default_instructions()
    assert "FACTORY ON: eval('?workflow') first." in expected_inst
    orig_inst = mcp_server.mcp.instructions
    try:
        mcp_server.mcp.set_instructions(expected_inst)
        assert mcp_server.mcp.instructions == expected_inst
    finally:
        mcp_server.mcp.set_instructions(orig_inst or "")


def test_quality_factory_lifecycle_and_gates():
    from chisel.modules.workflow import QualityFactory

    wf = QualityFactory()
    ok, reason = wf.check_export_ready()
    assert not ok
    assert "workflow_start" in reason

    # Enforces Creative Brief with >= 2 subjective artistic goals
    with pytest.raises(ValueError, match="at least 2"):
        wf.start(goal="Gator", brief=["only one"], items=["hero"])

    start_msg = wf.start(
        goal="Alligator rushing for train",
        style="stylized-realism",
        brief=[
            "Snout tapers organically with recessed eyes under expressive brow",
            "Trench coat flares with running momentum and sculpted folds",
        ],
        items=[("hero", "Alligator hero character", "Gator*", True), ("env", "Train hall", "Hall*", False)],
        min_score=4,
        max_rounds=3,
    )
    assert "FACTORY STARTED [stylized-realism]" in start_msg
    assert len(wf.rubric) >= 5

    # Review blocked until fresh clay + silhouette captures exist for hero
    wf.mark_build_changed(["GatorHead", "GatorBody"])
    blocked = wf.review("hero", scores=[4, 4, 4, 4, 4])
    assert "BLOCKED" in blocked
    assert "overlay='clay'" in blocked
    assert "overlay='silhouette'" in blocked

    # Record clay + silhouette captures
    wf.record_capture("/tmp/clay1.png", "iso", "sheet4", "clay", "eevee", "Gator*")
    wf.record_capture("/tmp/sil1.png", "right", "single", "silhouette", "eevee", "Gator*")

    # Pass-1 self-approval on hero blocked by anti-mimicry gate
    r1 = wf.review("hero", scores=[(0, 5, "clean snout"), (1, 5, "draped coat")], flaws=[])
    assert "REWORK" in r1
    assert "anti-mimicry" in r1
    assert wf.items["hero"].round == 2

    # Forged from_critic=True without calling workflow_critic('hero') is blocked
    forged = wf.review("hero", scores=[(0, 4, "good"), (1, 4, "good")], flaws=[], from_critic=True)
    assert "BLOCKED" in forged and "workflow_critic('hero')" in forged

    # Blind critic packet contains images + rubric and zero code
    pkt = wf.critic("hero")
    assert "BLIND_CRITIC_PACKET" in pkt
    assert "/tmp/clay1.png" in pkt
    assert "/tmp/sil1.png" in pkt
    assert "never pass modeling code" in pkt

    # Editing hero invalidates old captures so fresh captures are required
    wf.mark_build_changed(["GatorHead"])
    stale = wf.review("hero", scores=[(0, 5, "fixed")], from_critic=True)
    assert "BLOCKED" in stale

    # Fresh captures + critic call + low score sends to rework
    wf.record_capture("/tmp/clay2.png", "iso", "sheet4", "clay", "eevee", "Gator*")
    wf.record_capture("/tmp/sil2.png", "right", "single", "silhouette", "eevee", "Gator*")
    wf.critic("hero")
    low = wf.review("hero", scores=[4, 3, 5, 4, 4], flaws=["snout still boxy"], from_critic=True)
    assert "REWORK" in low
    assert "snout still boxy" in low

    # Bare uniform rubber-stamp array [4,4,4,4,4] without visual evidence is blocked
    wf.mark_build_changed(["GatorHead"])
    wf.record_capture("/tmp/clay3.png", "iso", "sheet4", "clay", "eevee", "Gator*")
    wf.record_capture("/tmp/sil3.png", "right", "single", "silhouette", "eevee", "Gator*")
    wf.critic("hero")
    stamp = wf.review("hero", scores=[4, 4, 4, 4, 4], flaws=[], from_critic=True)
    assert "BLOCKED" in stamp and "anti-rubber-stamp" in stamp

    # With concrete visual evidence, hero passes
    p_hero = wf.review(
        "hero",
        scores=[(0, 4, "tapered snout with recessed eyes"), (1, 5, "crisp sprint silhouette")],
        flaws=[],
        from_critic=True,
    )
    assert "PASSED [hero" in p_hero

    # Final review blocked until env also passes
    b_final = wf.review("final", scores=[(0, 5, "looks good")])
    assert "BLOCKED [final]" in b_final

    # Non-hero item CANNOT pass on a full-scene target=None capture; needs isolated target='Hall*'
    wf.mark_build_changed(["HallArch"])
    wf.record_capture("/tmp/wide.png", "iso", "single", "none", "cycles", None)
    b_env = wf.review("env", scores=[(0, 4, "arched hall")])
    assert "BLOCKED [env" in b_env
    wf.record_capture("/tmp/env.png", "iso", "sheet4", "clay", "eevee", "Hall*")
    p_env = wf.review("env", scores=[(0, 4, "vaulted arches and columns clean")], flaws=[])
    assert "PASSED [env" in p_env

    # Final review requires shaded render + critic call
    wf.record_capture("/tmp/final.png", "camera", "single", "none", "cycles", None)
    wf.critic("final")
    p_final = wf.review(
        "final",
        scores=[(0, 5, "hero front 3/4 face well lit"), (1, 4, "balanced golden-hour contrast")],
        from_critic=True,
    )
    assert "ALL GATES PASSED" in p_final
    assert wf.check_export_ready() == (True, "ok")


def test_quality_factory_critic_cmd_hook(tmp_path):
    from chisel.modules.workflow import QualityFactory

    wf = QualityFactory()
    wf.start(
        goal="Mug",
        style="game-prop",
        brief=["Handle curvature feels ergonomic", "Ceramic glaze has subtle rim wear"],
        items=[("hero", "Hero mug", "Mug*")],
    )
    img = tmp_path / "clay.png"
    img.write_bytes(b"fake")
    wf.record_capture(str(img), "iso", "sheet4", "clay", "eevee", "Mug*")
    out = wf.critic("hero", critic_cmd=f"{sys.executable} -c \"import sys,json; d=json.load(open(sys.argv[1])); print('VERDICT', d['style'], len(d['images']))\" {{brief_json}}")
    assert "BLIND_CRITIC_RESULT [hero]" in out
    assert "VERDICT game-prop 1" in out
