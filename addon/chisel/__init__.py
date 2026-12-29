"""Chisel Blender add-on entry point, preferences, timer loop, and 3D Viewport sidebar."""

from pathlib import Path
from typing import Any

from .prefs import (
    ChiselConfig,
    config_from_blender_prefs,
    register_preferences_class,
)
from .transport import Server, state_dir

try:
    import bpy
    from bpy.app.handlers import persistent
except ImportError:  # Allow importing chisel.lang outside Blender (unit tests).
    bpy = None
    persistent = None

_server: Server | None = None
_timer = None
_prefs_cls: Any = None


def _get_addon_prefs() -> Any:
    if bpy is None:
        return None
    prefs = getattr(bpy.context, "preferences", None)
    if prefs is None:
        return None
    addons = getattr(prefs, "addons", None)
    if addons is None:
        return None
    for key in (__package__ or "chisel", "chisel"):
        entry = addons.get(key)
        if entry is not None:
            return getattr(entry, "preferences", None)
    return None


def active_config() -> ChiselConfig:
    """Return active ChiselConfig from Blender preferences or environment defaults."""
    import os

    addon_prefs = _get_addon_prefs()
    if addon_prefs is not None:
        cfg = config_from_blender_prefs(addon_prefs)
    else:
        cfg = ChiselConfig.from_env()
    if bpy is not None and bpy.app.background and "CHISEL_OPT_APPROVAL_GATE" not in os.environ:
        cfg.approval_gate = "off"
    return cfg


def stop() -> None:
    """Stop the Chisel loopback bridge and unregister its timer if active."""
    global _server, _timer
    if _server is not None:
        if bpy is not None and _timer is not None and bpy.app.timers.is_registered(_timer):
            bpy.app.timers.unregister(_timer)
        _server.close()
        _server = None
        _timer = None


def start(
    output_dir: str | Path | None = None,
    descriptor: str | Path | None = None,
    allow_python: bool | None = None,
    config: ChiselConfig | None = None,
    timer: bool = True,
) -> Server:
    """Start the Chisel loopback bridge on Blender's main thread."""
    global _server, _timer
    if bpy is None:
        raise RuntimeError("Blender bpy module is required to start the Chisel bridge")
    if _server is not None:
        raise RuntimeError("Chisel bridge already running")
    from .engine import Engine

    cfg = config.copy() if config is not None else active_config()
    if allow_python is not None:
        cfg.allow_python = bool(allow_python)

    target_dir = Path(output_dir) if output_dir else state_dir() / "exports"
    _server = Server(Engine(target_dir, config=cfg), descriptor=descriptor)
    if timer:
        _timer = _server.poll
        bpy.app.timers.register(_timer, first_interval=0.05)
    return _server


if bpy is not None:

    @persistent
    def on_load(_scene) -> None:
        """Stop the bridge when loading a new .blend file."""
        stop()

    @persistent
    def on_render_init(_scene) -> None:
        if _server is not None:
            _server.render_busy = True

    @persistent
    def on_render_done(_scene) -> None:
        if _server is not None:
            _server.render_busy = False

    class CHISEL_OT_start(bpy.types.Operator):
        bl_idname = "chisel.start_bridge"
        bl_label = "Start Bridge"
        bl_description = "Start the Chisel loopback MCP bridge"

        def execute(self, context):
            cfg = active_config()
            if getattr(context.scene, "chisel_allow_python", False):
                cfg.allow_python = True
            srv = start(config=cfg)
            self.report(
                {"INFO"},
                f"Chisel ({cfg.profile}) listening on 127.0.0.1:{srv.port}",
            )
            return {"FINISHED"}

    class CHISEL_OT_stop(bpy.types.Operator):
        bl_idname = "chisel.stop_bridge"
        bl_label = "Stop Bridge"
        bl_description = "Stop the Chisel loopback MCP bridge"

        def execute(self, _context):
            stop()
            self.report({"INFO"}, "Chisel bridge stopped")
            return {"FINISHED"}

    class CHISEL_OT_sync_prefs(bpy.types.Operator):
        bl_idname = "chisel.sync_prefs"
        bl_label = "Apply Preferences"
        bl_description = "Apply current Chisel preference toggles to the running bridge"

        def execute(self, _context):
            if _server is not None:
                _server.engine.update_config(active_config())
                self.report({"INFO"}, "Updated running Chisel bridge config")
            return {"FINISHED"}

    class CHISEL_OT_approve_pending(bpy.types.Operator):
        bl_idname = "chisel.approve_pending"
        bl_label = "Approve"
        bl_description = "Approve a pending AI action"

        approval_id: bpy.props.StringProperty(default="")

        def execute(self, _context):
            if _server is not None:
                ids = _server.engine.approval.approve(self.approval_id or None)
                self.report({"INFO"}, f"Approved: {', '.join(ids) or 'none'}")
            return {"FINISHED"}

    class CHISEL_OT_reject_pending(bpy.types.Operator):
        bl_idname = "chisel.reject_pending"
        bl_label = "Reject"
        bl_description = "Reject a pending AI action"

        approval_id: bpy.props.StringProperty(default="")

        def execute(self, _context):
            if _server is not None:
                ids = _server.engine.approval.reject(self.approval_id or None)
                self.report({"INFO"}, f"Rejected: {', '.join(ids) or 'none'}")
            return {"FINISHED"}

    class CHISEL_OT_promote_scratch(bpy.types.Operator):
        bl_idname = "chisel.promote_scratch"
        bl_label = "Promote Draft Objects"
        bl_description = "Move objects from _Chisel_Draft into the main Scene Collection"

        def execute(self, context):
            col = bpy.data.collections.get("_Chisel_Draft")
            if col is None:
                self.report({"INFO"}, "No _Chisel_Draft collection found")
                return {"FINISHED"}
            moved = 0
            for obj in list(col.objects):
                if obj.name not in context.scene.collection.objects:
                    context.scene.collection.objects.link(obj)
                col.objects.unlink(obj)
                moved += 1
            self.report({"INFO"}, f"Promoted {moved} object(s) from _Chisel_Draft")
            return {"FINISHED"}

    class CHISEL_PT_panel(bpy.types.Panel):
        bl_label = "Chisel"
        bl_idname = "CHISEL_PT_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Chisel"

        def draw(self, context):
            layout = self.layout
            prefs = _get_addon_prefs()

            if _server is not None:
                eng = _server.engine
                layout.label(text=f"Listening: 127.0.0.1:{_server.port}")
                layout.label(text=f"Profile: {eng.config.profile} | Gate: {eng.config.approval_gate}")
                if eng.config.presence_overlay:
                    state = "BUSY" if eng.presence.busy else "IDLE"
                    layout.label(text=f"Agent: {state} ({eng.presence.total_calls} calls)")
                    if eng.presence.last_summary:
                        layout.label(text=eng.presence.last_summary[:44])

                pending = eng.approval.list_pending()
                if pending:
                    box = layout.box()
                    box.label(text=f"Pending Approvals ({len(pending)})")
                    for item in pending[:4]:
                        cost_txt = f" (${item['cost_usd']:.2f})" if item["cost_usd"] > 0 else ""
                        box.label(text=f"[{item['id']}] {item['action']}{cost_txt}")
                        row = box.row(align=True)
                        op_ok = row.operator("chisel.approve_pending", text="Approve")
                        op_ok.approval_id = item["id"]
                        op_no = row.operator("chisel.reject_pending", text="Reject")
                        op_no.approval_id = item["id"]

                if eng.config.scratch_collection_mode:
                    layout.operator("chisel.promote_scratch")

                row = layout.row(align=True)
                row.operator("chisel.sync_prefs")
                row.operator("chisel.stop_bridge")
            else:
                if prefs is not None:
                    layout.prop(prefs, "profile")
                    layout.prop(prefs, "approval_gate")
                    layout.prop(prefs, "scratch_collection_mode")
                    layout.prop(prefs, "strict_manifold_gate")
                layout.prop(context.scene, "chisel_allow_python")
                layout.operator("chisel.start_bridge")

    CLASSES = (
        CHISEL_OT_start,
        CHISEL_OT_stop,
        CHISEL_OT_sync_prefs,
        CHISEL_OT_approve_pending,
        CHISEL_OT_reject_pending,
        CHISEL_OT_promote_scratch,
        CHISEL_PT_panel,
    )
else:
    CLASSES = ()


def register() -> None:
    global _prefs_cls
    if bpy is None:
        raise RuntimeError("Blender bpy module is required to register the Chisel add-on")
    _prefs_cls = register_preferences_class(__package__ or "chisel")
    bpy.utils.register_class(_prefs_cls)
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.chisel_allow_python = bpy.props.BoolProperty(
        name="Allow python()",
        description="Allow raw bpy access inside Chisel python() calls",
        default=False,
    )
    if on_load not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(on_load)
    if on_render_init not in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.append(on_render_init)
    if on_render_done not in bpy.app.handlers.render_complete:
        bpy.app.handlers.render_complete.append(on_render_done)
    if on_render_done not in bpy.app.handlers.render_cancel:
        bpy.app.handlers.render_cancel.append(on_render_done)


def unregister() -> None:
    global _prefs_cls
    stop()
    if bpy is None:
        return
    from .merge import remove_handlers

    remove_handlers()
    for handler_list, fn in (
        (bpy.app.handlers.load_pre, on_load),
        (bpy.app.handlers.render_init, on_render_init),
        (bpy.app.handlers.render_complete, on_render_done),
        (bpy.app.handlers.render_cancel, on_render_done),
    ):
        if fn in handler_list:
            handler_list.remove(fn)
    if hasattr(bpy.types.Scene, "chisel_allow_python"):
        delattr(bpy.types.Scene, "chisel_allow_python")
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    if _prefs_cls is not None:
        bpy.utils.unregister_class(_prefs_cls)
        _prefs_cls = None
