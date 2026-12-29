"""Chisel v2 configuration, profile presets, and Blender AddonPreferences."""

import os
from dataclasses import asdict, dataclass, fields
from typing import Any

try:
    import bpy
except ImportError:
    bpy = None

VALID_PROFILES = ("lean", "studio", "full")
VALID_APPROVAL_GATES = ("off", "destructive", "all")
VALID_WORKFLOW_MODES = ("off", "factory")
VALID_WORKFLOW_STYLES = (
    "stylized-realism",
    "photoreal",
    "stylized-toon",
    "game-prop",
    "architectural",
    "custom",
)

PROFILE_OVERRIDES: dict[str, dict[str, Any]] = {
    "lean": {},
    "studio": {
        "prefer_modifiers": True,
        "module_mesh_uv": True,
        "module_nodes": True,
        "module_lighting_render": True,
        "module_real_place": True,
    },
    "full": {
        "prefer_modifiers": True,
        "module_mesh_uv": True,
        "module_nodes": True,
        "module_lighting_render": True,
        "module_real_place": True,
        "module_rig_anim": True,
        "module_macro_memory": True,
    },
}


def _parse_bool(raw: str) -> bool:
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


@dataclass
class ChiselConfig:
    """Runtime feature flags and workflow toggles for Chisel."""

    profile: str = "lean"

    # Phase 1: Speed, efficiency, and perception
    capture_fast_preview: bool = True
    capture_temp_light: bool = True
    inspect_compact_default: bool = True
    strict_manifold_gate: bool = True
    headless_auto_spawn: bool = False

    # Phase 2: Reliability, safety, and human-in-the-loop
    single_turn_undo: bool = True
    scratch_collection_mode: bool = False
    approval_gate: str = "destructive"
    presence_overlay: bool = True
    interrupt_on_user_edit: bool = True
    lock_user_edits: bool = True
    allow_python: bool = False
    python_ast_sandbox: bool = True

    # Phase 3: Scene organization and modifiers
    auto_overlap_warnings: bool = True
    prefer_modifiers: bool = False

    # Phase 4: Mesh repair, retopo, UVs, and export
    module_mesh_uv: bool = False
    export_preflight_checks: bool = True
    export_bake_materials: bool = True
    export_bake_size: int = 2048

    # Phase 5: Nodes, PBR, lighting, and rendering
    module_nodes: bool = False
    allow_compositor_edits: bool = False
    module_lighting_render: bool = False

    # Phase 6: Rigging, skinning, shape keys, and animation
    module_rig_anim: bool = False

    # Phase 7: External assets, generative 3D, and macro memory (OFF by default)
    module_assets: bool = False
    asset_provider_polyhaven: bool = True
    asset_provider_ambientcg: bool = True
    asset_provider_sketchfab: bool = False
    asset_provider_blenderkit: bool = False
    asset_provider_local_dirs: bool = True
    asset_local_dirs: str = ""
    normalize_imported_assets: bool = True

    module_gen3d: bool = False
    gen3d_local_worker_url: str = ""
    gen3d_allow_paid_apis: bool = False

    module_macro_memory: bool = False

    # Real places from scans and video
    module_real_place: bool = False
    scan_command: str = ""

    # Quality Factory workflow (OFF by default; zero token overhead when off)
    workflow_mode: str = "off"
    workflow_style: str = "stylized-realism"
    workflow_min_score: int = 4
    workflow_max_rounds: int = 3
    workflow_critic_cmd: str = ""

    def __post_init__(self) -> None:
        if self.profile not in VALID_PROFILES:
            raise ValueError(f"invalid profile '{self.profile}'; expected {VALID_PROFILES}")
        if self.approval_gate not in VALID_APPROVAL_GATES:
            raise ValueError(
                f"invalid approval_gate '{self.approval_gate}'; expected {VALID_APPROVAL_GATES}"
            )
        if self.workflow_mode not in VALID_WORKFLOW_MODES:
            raise ValueError(
                f"invalid workflow_mode '{self.workflow_mode}'; expected {VALID_WORKFLOW_MODES}"
            )
        if self.workflow_style not in VALID_WORKFLOW_STYLES:
            raise ValueError(
                f"invalid workflow_style '{self.workflow_style}'; expected {VALID_WORKFLOW_STYLES}"
            )
        if isinstance(self.workflow_min_score, bool) or not 1 <= int(self.workflow_min_score) <= 5:
            raise ValueError(f"workflow_min_score must be 1..5, got {self.workflow_min_score}")
        if isinstance(self.workflow_max_rounds, bool) or not 1 <= int(self.workflow_max_rounds) <= 10:
            raise ValueError(f"workflow_max_rounds must be 1..10, got {self.workflow_max_rounds}")
        self.workflow_min_score = int(self.workflow_min_score)
        self.workflow_max_rounds = int(self.workflow_max_rounds)

    @classmethod
    def for_profile(cls, profile: str = "lean", **overrides: Any) -> "ChiselConfig":
        if profile not in VALID_PROFILES:
            raise ValueError(f"invalid profile '{profile}'; expected {VALID_PROFILES}")
        data: dict[str, Any] = {"profile": profile}
        data.update(PROFILE_OVERRIDES[profile])
        data.update(overrides)
        return cls(**data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChiselConfig":
        valid_names = {f.name for f in fields(cls)}
        profile = str(data.get("profile", "lean"))
        base = asdict(cls.for_profile(profile))
        for k, v in data.items():
            if k in valid_names and k != "profile":
                base[k] = v
        return cls(**base)

    @classmethod
    def from_env(cls, default_profile: str = "lean") -> "ChiselConfig":
        profile = os.environ.get("CHISEL_PROFILE", default_profile).strip().lower() or default_profile
        cfg = cls.for_profile(profile)
        cfg.apply_env()
        return cfg

    def apply_env(self) -> "ChiselConfig":
        """Override toggles from CHISEL_OPT_<FIELD_NAME> and workflow shorthand env vars."""
        shorthands = {
            "CHISEL_WORKFLOW": "workflow_mode",
            "CHISEL_STYLE": "workflow_style",
            "CHISEL_CRITIC_CMD": "workflow_critic_cmd",
        }
        for env_key, attr in shorthands.items():
            raw = os.environ.get(env_key)
            if raw is not None and raw.strip():
                setattr(self, attr, raw.strip().lower() if attr != "workflow_critic_cmd" else raw.strip())
        for f in fields(self):
            env_key = f"CHISEL_OPT_{f.name.upper()}"
            raw = os.environ.get(env_key)
            if raw is None:
                continue
            cur = getattr(self, f.name)
            if isinstance(cur, bool):
                setattr(self, f.name, _parse_bool(raw))
            elif isinstance(cur, int):
                setattr(self, f.name, int(raw.strip()))
            else:
                setattr(self, f.name, raw.strip())
        self.__post_init__()
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def copy(self) -> "ChiselConfig":
        return ChiselConfig(**asdict(self))

    def enabled_modules(self) -> list[str]:
        """Return names of active optional sub-spec modules."""
        mods: list[str] = ["scene"]
        if self.module_mesh_uv:
            mods.extend(["mesh", "uv"])
        if self.module_nodes:
            mods.append("nodes")
        if self.module_lighting_render:
            mods.append("render")
        if self.module_rig_anim:
            mods.append("rig")
        if self.module_assets:
            mods.append("assets")
        if self.module_gen3d:
            mods.append("gen3d")
        if self.module_macro_memory:
            mods.append("memory")
        if self.module_real_place:
            mods.append("real")
        if self.workflow_mode == "factory":
            mods.append("workflow")
        return mods

    def active_asset_providers(self) -> list[str]:
        if not self.module_assets:
            return []
        providers: list[str] = []
        if self.asset_provider_polyhaven:
            providers.append("polyhaven")
        if self.asset_provider_ambientcg:
            providers.append("ambientcg")
        if self.asset_provider_sketchfab:
            providers.append("sketchfab")
        if self.asset_provider_blenderkit:
            providers.append("blenderkit")
        if self.asset_provider_local_dirs:
            providers.append("local")
        return providers


def config_from_blender_prefs(addon_prefs: Any) -> ChiselConfig:
    """Read a ChiselConfig snapshot from a Blender AddonPreferences instance."""
    if addon_prefs is None:
        return ChiselConfig()
    data: dict[str, Any] = {}
    for f in fields(ChiselConfig):
        if hasattr(addon_prefs, f.name):
            data[f.name] = getattr(addon_prefs, f.name)
    return ChiselConfig(**data)


def apply_config_to_blender_prefs(addon_prefs: Any, cfg: ChiselConfig) -> None:
    """Copy a ChiselConfig onto a Blender AddonPreferences instance."""
    if addon_prefs is None:
        return
    for f in fields(ChiselConfig):
        if hasattr(addon_prefs, f.name):
            setattr(addon_prefs, f.name, getattr(cfg, f.name))


def register_preferences_class(addon_id: str) -> Any:
    """Construct the Blender AddonPreferences subclass bound to addon_id."""
    if bpy is None:
        raise RuntimeError("Blender bpy module is required")

    def _on_profile_change(self, _context):
        if getattr(self, "_applying_profile", False):
            return
        self._applying_profile = True
        try:
            preset = ChiselConfig.for_profile(self.profile)
            for f in fields(ChiselConfig):
                if f.name != "profile" and hasattr(self, f.name):
                    setattr(self, f.name, getattr(preset, f.name))
        finally:
            self._applying_profile = False

    class CHISEL_AddonPreferences(bpy.types.AddonPreferences):
        bl_idname = addon_id

        profile: bpy.props.EnumProperty(
            name="Profile",
            description="Preset bundle for Chisel feature toggles",
            items=[
                ("lean", "Lean", "Minimal CAD/modeling engine with lowest token cost"),
                ("studio", "Studio", "Daily artist workflow: modifiers, mesh/UV, nodes, lighting"),
                ("full", "Full", "Studio plus rigging/animation and local macro memory"),
            ],
            default="lean",
            update=_on_profile_change,
        )

        # Phase 1
        capture_fast_preview: bpy.props.BoolProperty(
            name="Fast Preview Capture",
            description="Override scene render settings for fast preview captures",
            default=True,
        )
        capture_temp_light: bpy.props.BoolProperty(
            name="Auto Fallback Sun Light",
            description="Add a temporary sun light when capturing unlit scenes",
            default=True,
        )
        inspect_compact_default: bpy.props.BoolProperty(
            name="Compact Inspect Default",
            description="Return terse 1-line inspect rows unless extra fields are requested",
            default=True,
        )
        strict_manifold_gate: bpy.props.BoolProperty(
            name="Strict Manifold Gate",
            description="Roll back eval batches that produce non-manifold solids",
            default=True,
        )
        headless_auto_spawn: bpy.props.BoolProperty(
            name="Headless Auto-Spawn",
            description="Allow chisel-mcp to spawn a headless Blender when no GUI bridge is open",
            default=False,
        )

        # Phase 2
        single_turn_undo: bpy.props.BoolProperty(
            name="Single Ctrl+Z Per Turn",
            description="Push one undo step per AI eval batch",
            default=True,
        )
        scratch_collection_mode: bpy.props.BoolProperty(
            name="Scratch Collection Sandbox",
            description="Route new AI objects into _Chisel_Draft until promoted",
            default=False,
        )
        approval_gate: bpy.props.EnumProperty(
            name="Approval Gate",
            description="Require N-panel confirmation before sensitive operations",
            items=[
                ("off", "Off", "Run all allowed operations immediately"),
                ("destructive", "Destructive", "Confirm deletes, modifier applies, overwrites, and paid APIs"),
                ("all", "All", "Confirm every write operation"),
            ],
            default="destructive",
        )
        presence_overlay: bpy.props.BoolProperty(
            name="Presence Overlay",
            description="Show agent activity indicator in the Chisel panel",
            default=True,
        )
        interrupt_on_user_edit: bpy.props.BoolProperty(
            name="Detect User Edits",
            description="Warn the AI when the scene changed manually between turns",
            default=True,
        )
        lock_user_edits: bpy.props.BoolProperty(
            name="Lock Your Edits",
            description="Stop agents from changing objects you edited until they acknowledge the edit",
            default=True,
        )
        allow_python: bpy.props.BoolProperty(
            name="Allow python()",
            description="Allow raw bpy access inside Chisel python() calls",
            default=False,
        )
        python_ast_sandbox: bpy.props.BoolProperty(
            name="Python AST Sandbox",
            description="Block unsafe imports and OS/network calls inside python()",
            default=True,
        )

        # Phase 3
        auto_overlap_warnings: bpy.props.BoolProperty(
            name="Overlap Warnings",
            description="Report unintended bounding-box overlaps after eval",
            default=True,
        )
        prefer_modifiers: bpy.props.BoolProperty(
            name="Prefer Live Modifiers",
            description="Keep Blender modifiers non-destructive instead of baking immediately",
            default=False,
        )

        # Phase 4
        module_mesh_uv: bpy.props.BoolProperty(
            name="Mesh Repair & UV Module",
            description="Enable mesh repair, retopology, and UV unwrap operations",
            default=False,
        )
        export_preflight_checks: bpy.props.BoolProperty(
            name="Export Preflight Checks",
            description="Validate transforms, normals, UVs, and manifold state on preset exports",
            default=True,
        )

        export_bake_materials: bpy.props.BoolProperty(
            name="Bake Materials for Games",
            description="Turn procedural materials into textures in GLB exports for Unity, Unreal and Godot",
            default=True,
        )
        export_bake_size: bpy.props.IntProperty(
            name="Largest Baked Texture",
            description="Pixels per side. Smaller bakes faster and makes a smaller file",
            default=2048,
            min=128,
            max=8192,
        )

        # Phase 5
        module_nodes: bpy.props.BoolProperty(
            name="Nodes & PBR Module",
            description="Enable Shader/Geometry Node serialization, patching, and PBR wiring",
            default=False,
        )
        allow_compositor_edits: bpy.props.BoolProperty(
            name="Allow Compositor Edits",
            description="Allow the AI to edit the scene Compositor node tree",
            default=False,
        )
        module_lighting_render: bpy.props.BoolProperty(
            name="Lighting & Render Module",
            description="Enable lighting rig presets, HDRI wiring, and render preset controls",
            default=False,
        )

        # Phase 6
        module_rig_anim: bpy.props.BoolProperty(
            name="Rigging & Animation Module",
            description="Enable rigging, weight tools, shape keys, keyframes, and camera rigs",
            default=False,
        )

        # Phase 7
        module_assets: bpy.props.BoolProperty(
            name="Asset Library Module",
            description="Enable external and local asset library search and import",
            default=False,
        )
        asset_provider_polyhaven: bpy.props.BoolProperty(name="PolyHaven", default=True)
        asset_provider_ambientcg: bpy.props.BoolProperty(name="ambientCG", default=True)
        asset_provider_sketchfab: bpy.props.BoolProperty(name="Sketchfab", default=False)
        asset_provider_blenderkit: bpy.props.BoolProperty(name="BlenderKit", default=False)
        asset_provider_local_dirs: bpy.props.BoolProperty(name="Local Folders", default=True)
        asset_local_dirs: bpy.props.StringProperty(
            name="Local Asset Dirs",
            description="Path-separated local folders for offline asset search",
            default="",
        )
        normalize_imported_assets: bpy.props.BoolProperty(
            name="Normalize Imported Assets",
            description="Auto-fix scale, origin-to-bottom, and up-axis on asset import",
            default=True,
        )

        module_gen3d: bpy.props.BoolProperty(
            name="Generative 3D Bridge",
            description="Enable async local/cloud generative 3D job submission",
            default=False,
        )
        gen3d_local_worker_url: bpy.props.StringProperty(
            name="Local ML Worker URL",
            description="Isolated local HTTP worker for TRELLIS/Hunyuan/ComfyUI",
            default="",
        )
        gen3d_allow_paid_apis: bpy.props.BoolProperty(
            name="Allow Paid Cloud 3D APIs",
            description="Allow paid cloud generation providers (requires confirmation)",
            default=False,
        )

        module_real_place: bpy.props.BoolProperty(
            name="Real Places",
            description="Rebuild rooms from scans and phone videos (runs chisel-scan)",
            default=False,
        )
        scan_command: bpy.props.StringProperty(
            name="Scan Command",
            description="Path of the chisel-scan program, empty to find it automatically",
            default="",
            subtype="FILE_PATH",
        )
        module_macro_memory: bpy.props.BoolProperty(
            name="Local Macro Memory",
            description="Save reusable Chisel recipes and critique lessons locally",
            default=False,
        )

        # Quality Factory workflow
        workflow_mode: bpy.props.EnumProperty(
            name="Quality Factory Mode",
            description="Require Creative Brief artistic rubrics, clay/silhouette checks, and review loops",
            items=[
                ("off", "Off", "Direct modeling with zero workflow gate overhead"),
                ("factory", "Factory", "Enforced Director/Builder/Critic loop with artistic rubric gates"),
            ],
            default="off",
        )
        workflow_style: bpy.props.EnumProperty(
            name="Default Style Rubric",
            description="Baseline subjective artistic rubric for Quality Factory mode",
            items=[
                ("stylized-realism", "Stylized Realism", "Expressive stylized realism anti-mimicry rubric"),
                ("photoreal", "Photoreal", "Real-world physical proportions and PBR rubric"),
                ("stylized-toon", "Stylized Toon", "Graphic silhouette and bold shape hierarchy"),
                ("game-prop", "Game Prop", "Clean silhouette, bevels, and export readiness"),
                ("architectural", "Architectural", "Human-scale clearances, depth, and grounding"),
                ("custom", "Custom", "Use only scene-specific Creative Brief goals"),
            ],
            default="stylized-realism",
        )
        workflow_min_score: bpy.props.IntProperty(
            name="Min Artistic Score",
            description="Minimum 1-5 visual score required to pass a checklist item",
            default=4,
            min=1,
            max=5,
        )
        workflow_max_rounds: bpy.props.IntProperty(
            name="Max Revision Rounds",
            description="Maximum critique/rework loops per checklist item",
            default=3,
            min=1,
            max=10,
        )
        workflow_critic_cmd: bpy.props.StringProperty(
            name="Blind Critic Command",
            description="Optional external command template ({brief_json}, {images}) for blind visual critique",
            default="",
        )

        def draw(self, _context):
            layout = self.layout
            layout.prop(self, "profile")

            box = layout.box()
            box.label(text="Efficiency & Perception")
            box.prop(self, "capture_fast_preview")
            box.prop(self, "capture_temp_light")
            box.prop(self, "inspect_compact_default")
            box.prop(self, "strict_manifold_gate")
            box.prop(self, "headless_auto_spawn")

            box = layout.box()
            box.label(text="Safety & Artist Workflow")
            box.prop(self, "single_turn_undo")
            box.prop(self, "scratch_collection_mode")
            box.prop(self, "approval_gate")
            box.prop(self, "presence_overlay")
            box.prop(self, "interrupt_on_user_edit")
            box.prop(self, "lock_user_edits")
            box.prop(self, "allow_python")
            if self.allow_python:
                box.prop(self, "python_ast_sandbox")

            box = layout.box()
            box.label(text="Modeling & Optional Modules")
            box.prop(self, "auto_overlap_warnings")
            box.prop(self, "prefer_modifiers")
            box.prop(self, "module_mesh_uv")
            box.prop(self, "export_preflight_checks")
            box.prop(self, "export_bake_materials")
            box.prop(self, "export_bake_size")
            box.prop(self, "module_nodes")
            if self.module_nodes:
                box.prop(self, "allow_compositor_edits")
            box.prop(self, "module_lighting_render")
            box.prop(self, "module_rig_anim")
            box.prop(self, "module_macro_memory")
            box.prop(self, "module_real_place")
            box.prop(self, "scan_command")

            box = layout.box()
            box.label(text="Quality Factory Workflow")
            box.prop(self, "workflow_mode")
            if self.workflow_mode == "factory":
                box.prop(self, "workflow_style")
                box.prop(self, "workflow_min_score")
                box.prop(self, "workflow_max_rounds")
                box.prop(self, "workflow_critic_cmd")

            box = layout.box()
            box.label(text="External Bridges (Off by Default)")
            box.prop(self, "module_assets")
            if self.module_assets:
                row = box.row(align=True)
                row.prop(self, "asset_provider_polyhaven")
                row.prop(self, "asset_provider_ambientcg")
                row.prop(self, "asset_provider_sketchfab")
                row.prop(self, "asset_provider_blenderkit")
                row.prop(self, "asset_provider_local_dirs")
                box.prop(self, "asset_local_dirs")
                box.prop(self, "normalize_imported_assets")
            box.prop(self, "module_gen3d")
            if self.module_gen3d:
                box.prop(self, "gen3d_local_worker_url")
                box.prop(self, "gen3d_allow_paid_apis")

    return CHISEL_AddonPreferences
