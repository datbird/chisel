"""Studio lighting, World environment, and Render settings operations for Chisel v2."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

from ..compat import eevee_engine_id
from ..lang.runtime import BatchContext, Shape
from . import require_flag


def _available_render_engines() -> set[str]:
    prop = bpy.types.RenderSettings.bl_rna.properties.get("engine")
    engines = {item.identifier for item in prop.enum_items} if prop is not None else set()
    for sub in bpy.types.RenderEngine.__subclasses__():
        bl_id = getattr(sub, "bl_idname", None)
        if bl_id:
            engines.add(bl_id)
    return engines


def _ensure_cycles() -> None:
    if "CYCLES" not in _available_render_engines():
        try:
            import addon_utils

            addon_utils.enable("cycles", default_set=False, persistent=False)
        except Exception:
            pass
    if "CYCLES" not in _available_render_engines():
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
        except Exception:
            pass
    if "CYCLES" not in _available_render_engines():
        raise RuntimeError("CYCLES render engine is unavailable")


def _kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    k = max(1000.0, min(40000.0, float(kelvin))) / 100.0
    if k <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(k) - 161.1195681661
        if k <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(k - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((k - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((k - 60.0) ** -0.0755148492)
        b = 255.0
    return (
        max(0.0, min(1.0, r / 255.0)),
        max(0.0, min(1.0, g / 255.0)),
        max(0.0, min(1.0, b / 255.0)),
    )


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _parse_rgb(color: Any) -> tuple[float, float, float]:
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) in (6, 8):
            return (
                _srgb_to_linear(int(s[0:2], 16) / 255.0),
                _srgb_to_linear(int(s[2:4], 16) / 255.0),
                _srgb_to_linear(int(s[4:6], 16) / 255.0),
            )
        raise ValueError(f"invalid hex color '{color}'")
    if isinstance(color, (tuple, list)) and len(color) in (3, 4):
        return (float(color[0]), float(color[1]), float(color[2]))
    raise ValueError(f"invalid color {color!r}")


def _obj_world_bbox(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    if corners:
        bmin = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
        bmax = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
        return bmin, bmax
    loc = obj.matrix_world.translation.copy()
    return loc, loc


def _resolve_target_center_and_radius(target: Any) -> tuple[Vector, float]:
    if target is None:
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        if not meshes:
            return Vector((0.0, 0.0, 0.0)), 2.0
        mins = [math.inf, math.inf, math.inf]
        maxs = [-math.inf, -math.inf, -math.inf]
        for obj in meshes:
            bmin, bmax = _obj_world_bbox(obj)
            for i in range(3):
                mins[i] = min(mins[i], bmin[i])
                maxs[i] = max(maxs[i], bmax[i])
        center = Vector(((mins[i] + maxs[i]) * 0.5 for i in range(3)))
        diag = Vector((maxs[i] - mins[i] for i in range(3))).length
        return center, max(1.0, diag * 0.5)

    if isinstance(target, Shape):
        cx, cy, cz = target.center
        dx, dy, dz = target.dims
        diag = math.sqrt(dx * dx + dy * dy + dz * dz)
        return Vector((cx, cy, cz)), max(1.0, diag * 0.5)

    if isinstance(target, str):
        obj = bpy.context.scene.objects.get(target)
        if obj is None:
            raise ValueError(f"target object '{target}' not found")
        bmin, bmax = _obj_world_bbox(obj)
        center = (bmin + bmax) * 0.5
        return center, max(1.0, (bmax - bmin).length * 0.5)

    if isinstance(target, (tuple, list)) and len(target) == 3:
        return Vector((float(target[0]), float(target[1]), float(target[2]))), 2.0

    raise TypeError(f"target must be None, Shape, object name, or 3-tuple, got {type(target).__name__}")


def _aim_object_at(obj: bpy.types.Object, target_pt: Vector) -> None:
    direction = target_pt - obj.location
    if direction.length > 1e-6:
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _create_light(
    ctx: BatchContext,
    name: str,
    light_type: str,
    pos: Vector | tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float],
    size: float,
    target_pt: Vector | None,
) -> str:
    ldata = bpy.data.lights.new(name=name, type=light_type)
    ldata.energy = float(energy)
    ldata.color = color
    if light_type == "AREA":
        ldata.size = max(0.01, float(size))
    elif light_type in ("POINT", "SPOT"):
        ldata.shadow_soft_size = max(0.0, float(size))
    obj = bpy.data.objects.new(name, ldata)
    obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
    if target_pt is not None:
        _aim_object_at(obj, target_pt)
    ctx.target_collection().objects.link(obj)
    return obj.name


def op_light_rig(
    ctx: BatchContext,
    preset: str = "3point",
    energy: float = 1.0,
    target: Any = None,
) -> list[str]:
    """Create a studio AREA lighting rig ('3point', 'rim', 'studio_soft') aimed at target."""
    require_flag(ctx.config, "module_lighting_render", "light_rig")
    if isinstance(energy, bool) or not isinstance(energy, (int, float)) or float(energy) < 0.0:
        raise ValueError(f"energy must be >= 0, got {energy!r}")

    key = str(preset).strip().lower()
    center, radius = _resolve_target_center_and_radius(target)
    dist = max(2.5, radius * 2.5)
    base = 100.0 * ((dist / 3.0) ** 2) * float(energy)

    if key == "3point":
        specs = [
            ("Rig_Key", (dist, -dist, dist * 0.9), 1.0 * base, (1.0, 0.97, 0.92), dist * 0.5),
            ("Rig_Fill", (-dist * 1.1, -dist * 0.7, dist * 0.5), 0.45 * base, (0.90, 0.95, 1.0), dist * 0.8),
            ("Rig_Rim", (-dist * 0.4, dist * 1.1, dist * 1.0), 0.75 * base, (1.0, 1.0, 1.0), dist * 0.4),
        ]
    elif key == "rim":
        specs = [
            ("Rig_Rim_L", (-dist * 0.8, dist * 1.0, dist * 0.8), 0.9 * base, (1.0, 1.0, 1.0), dist * 0.4),
            ("Rig_Rim_R", (dist * 0.8, dist * 1.0, dist * 0.8), 0.9 * base, (1.0, 1.0, 1.0), dist * 0.4),
            ("Rig_Key_Soft", (0.0, -dist * 1.2, dist * 0.6), 0.35 * base, (0.95, 0.97, 1.0), dist * 1.0),
        ]
    elif key == "studio_soft":
        specs = [
            ("Rig_Studio_Top", (0.0, 0.0, dist * 1.3), 0.8 * base, (1.0, 1.0, 1.0), dist * 1.4),
            ("Rig_Studio_Left", (-dist * 1.2, -dist * 0.5, dist * 0.5), 0.6 * base, (0.96, 0.98, 1.0), dist * 1.2),
            ("Rig_Studio_Right", (dist * 1.2, -dist * 0.5, dist * 0.5), 0.6 * base, (1.0, 0.98, 0.96), dist * 1.2),
        ]
    else:
        raise ValueError(f"unknown light rig preset '{preset}'; expected '3point', 'rim', or 'studio_soft'")

    created: list[str] = []
    for lname, offset, lenergy, lcolor, lsize in specs:
        pos = center + Vector(offset)
        created.append(_create_light(ctx, lname, "AREA", pos, lenergy, lcolor, lsize, center))

    ctx.record_note(f"light_rig {key}: {', '.join(created)}")
    return created


def op_light_add(
    ctx: BatchContext,
    light_type: str = "AREA",
    pos: tuple[float, float, float] = (2.0, -2.0, 3.0),
    energy: float = 200.0,
    color: Any = (1.0, 1.0, 1.0),
    temp: float | None = None,
    target: Any = None,
    size: float = 1.0,
    name: str | None = None,
) -> str:
    """Create a POINT, SUN, SPOT, or AREA light, optionally colored by Kelvin temperature."""
    require_flag(ctx.config, "module_lighting_render", "light_add")
    ltype = str(light_type).strip().upper()
    if ltype not in ("POINT", "SUN", "SPOT", "AREA"):
        raise ValueError(f"unsupported light_type '{light_type}'; expected POINT, SUN, SPOT, or AREA")
    if not isinstance(pos, (tuple, list)) or len(pos) != 3:
        raise ValueError(f"pos must be a 3-tuple, got {pos!r}")
    if isinstance(energy, bool) or not isinstance(energy, (int, float)) or float(energy) < 0.0:
        raise ValueError(f"energy must be >= 0, got {energy!r}")

    rgb = _kelvin_to_rgb(temp) if temp is not None else _parse_rgb(color)
    if target is not None:
        target_pt = _resolve_target_center_and_radius(target)[0]
    elif ltype in ("SUN", "SPOT", "AREA") and Vector((float(pos[0]), float(pos[1]), float(pos[2]))).length > 1e-4:
        # Auto-aim directional lights from pos toward world origin unless explicitly aimed.
        target_pt = Vector((0.0, 0.0, 0.0))
    else:
        target_pt = None
    lname = str(name) if name else f"Light_{ltype}"
    created = _create_light(ctx, lname, ltype, pos, float(energy), rgb, float(size), target_pt)
    ctx.record_note(f"light_add {ltype} '{created}' energy={energy}")
    return created


def _ensure_world() -> bpy.types.World:
    scene = bpy.context.scene
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("ChiselWorld")
        scene.world = world
    world.use_nodes = True
    return world


def op_world_hdri(
    ctx: BatchContext,
    path: str,
    rot_z: float = 0.0,
    strength: float = 1.0,
) -> str:
    """Configure scene.world with an HDRI environment texture and Z rotation."""
    require_flag(ctx.config, "module_lighting_render", "world_hdri")
    hdri_path = Path(path).expanduser()
    if not hdri_path.is_file():
        raise FileNotFoundError(f"HDRI file not found: '{path}'")

    world = _ensure_world()
    nt = world.node_tree
    nt.nodes.clear()

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-600.0, 0.0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-400.0, 0.0)
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(rot_z)))

    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.location = (-180.0, 0.0)
    env.image = bpy.data.images.load(str(hdri_path), check_existing=True)

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (100.0, 0.0)
    bg.inputs["Strength"].default_value = float(strength)

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (320.0, 0.0)

    nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    ctx.record_note(f"world_hdri '{hdri_path.name}' rot_z={rot_z} strength={strength}")
    return world.name


def op_world_sky(
    ctx: BatchContext,
    elevation: float = 35.0,
    rot_z: float = 0.0,
    strength: float = 0.08,
    sun_disc: bool = True,
) -> str:
    """Configure scene.world with a calibrated physical Sky Texture (AgX exposure=0)."""
    require_flag(ctx.config, "module_lighting_render", "world_sky")
    world = _ensure_world()
    nt = world.node_tree
    nt.nodes.clear()

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.location = (-180.0, 0.0)
    sky_prop = sky.bl_rna.properties.get("sky_type")
    if sky_prop is not None:
        items = [item.identifier for item in sky_prop.enum_items]
        for preferred in ("NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "HOSEK_WILKIE", "PREETHAM"):
            if preferred in items:
                sky.sky_type = preferred
                break
        else:
            if items:
                sky.sky_type = items[0]

    if hasattr(sky, "sun_disc"):
        sky.sun_disc = bool(sun_disc)
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(float(elevation))
    if hasattr(sky, "sun_rotation"):
        sky.sun_rotation = math.radians(float(rot_z))

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (100.0, 0.0)
    bg.inputs["Strength"].default_value = float(strength)

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (320.0, 0.0)

    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    ctx.record_note(
        f"world_sky type={getattr(sky, 'sky_type', 'SKY')} elev={elevation} rot_z={rot_z} "
        f"strength={strength} sun_disc={bool(sun_disc)}"
    )
    return world.name


def op_render_setup(
    ctx: BatchContext,
    engine: str = "eevee",
    samples: int = 32,
    denoise: bool = True,
    transparent: bool = False,
    res: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Configure render engine, sample count, denoising, film transparency, and resolution."""
    require_flag(ctx.config, "module_lighting_render", "render_setup")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError(f"samples must be a positive integer, got {samples!r}")

    scene = bpy.context.scene
    key = str(engine).strip().lower()
    available = _available_render_engines()

    if key == "cycles":
        _ensure_cycles()
        scene.render.engine = "CYCLES"
        if hasattr(scene, "cycles"):
            scene.cycles.samples = int(samples)
            scene.cycles.use_denoising = bool(denoise)
    elif key in ("eevee", "eevee_next", "blender_eevee", "blender_eevee_next"):
        scene.render.engine = eevee_engine_id(available)
        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = int(samples)
            if hasattr(scene.eevee, "samples"):
                scene.eevee.samples = int(samples)
            if hasattr(scene.eevee, "use_denoising"):
                scene.eevee.use_denoising = bool(denoise)
    elif key in ("workbench", "blender_workbench"):
        scene.render.engine = "BLENDER_WORKBENCH"
    else:
        raise ValueError(f"unknown render engine '{engine}'; expected 'eevee', 'cycles', or 'workbench'")

    scene.render.film_transparent = bool(transparent)
    if res is not None:
        if not isinstance(res, (tuple, list)) or len(res) != 2:
            raise ValueError(f"res must be a (width, height) 2-tuple, got {res!r}")
        w, h = int(res[0]), int(res[1])
        if w < 1 or h < 1:
            raise ValueError(f"resolution must be positive, got {res!r}")
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100

    result: dict[str, Any] = {
        "engine": scene.render.engine,
        "samples": int(samples),
        "denoise": bool(denoise),
        "transparent": bool(scene.render.film_transparent),
        "resolution": (int(scene.render.resolution_x), int(scene.render.resolution_y)),
    }
    ctx.record_note(
        f"render_setup {result['engine']} samples={samples} denoise={denoise} "
        f"transparent={result['transparent']} res={result['resolution'][0]}x{result['resolution'][1]}"
    )
    return result


def op_look_dev(
    ctx: BatchContext,
    exposure: float = 0.0,
    look: str = "AgX - Medium High Contrast",
    bloom: float = 0.0,
    fog: float = 0.0,
    fog_color: Any = "#c8d8e8",
    dof_dist: float = 0.0,
    fstop: float = 2.8,
) -> dict[str, Any]:
    """Configure AgX color grading, optional compositor bloom, world volume haze, and camera DoF."""
    require_flag(ctx.config, "module_lighting_render", "look_dev")
    scene = bpy.context.scene
    vs = scene.view_settings
    try:
        vs.view_transform = "AgX"
    except TypeError:
        pass
    vs.exposure = float(exposure)

    applied_look = str(vs.look)
    if look:
        candidates = [str(look)]
        if "AgX" not in str(look):
            candidates.append(f"AgX - {look}")
        for cand in candidates:
            try:
                vs.look = cand
                applied_look = cand
                break
            except TypeError:
                continue

    bloom_on = False
    if float(bloom) > 0.0:
        from ..compat import get_compositor_tree

        ct = get_compositor_tree(scene, create=True)
        if ct is not None:
            ct.nodes.clear()
            rl = ct.nodes.new("CompositorNodeRLayers")
            rl.location = (-300.0, 0.0)
            glare = ct.nodes.new("CompositorNodeGlare")
            glare.location = (0.0, 0.0)
            if hasattr(glare, "glare_type"):
                try:
                    glare.glare_type = "FOG_GLOW"
                except TypeError:
                    pass
            if hasattr(glare, "mix"):
                glare.mix = max(-1.0, min(1.0, float(bloom) * 2.0 - 1.0))
            if hasattr(glare, "threshold"):
                glare.threshold = 1.0
            if hasattr(glare, "size"):
                glare.size = 7
            # Blender 5.x compositor uses NodeGroupOutput; 4.x uses CompositorNodeComposite.
            out_node = None
            for ntype in ("CompositorNodeComposite", "NodeGroupOutput"):
                try:
                    out_node = ct.nodes.new(ntype)
                    break
                except RuntimeError:
                    continue
            if out_node is not None:
                out_node.location = (300.0, 0.0)
                if "Image" in rl.outputs and "Image" in glare.inputs:
                    ct.links.new(rl.outputs["Image"], glare.inputs["Image"])
                if "Image" in glare.outputs and len(out_node.inputs) > 0:
                    ct.links.new(glare.outputs["Image"], out_node.inputs[0])
                bloom_on = True

    fog_val = max(0.0, float(fog))
    if fog_val > 0.0:
        world = _ensure_world()
        nt = world.node_tree
        w_out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None)
        if w_out is None:
            w_out = nt.nodes.new("ShaderNodeOutputWorld")
            w_out.location = (320.0, 0.0)
        vol = next((n for n in nt.nodes if n.type == "VOLUME_SCATTER"), None)
        if vol is None:
            vol = nt.nodes.new("ShaderNodeVolumeScatter")
            vol.name = "Chisel_Fog"
            vol.location = (80.0, -220.0)
        rgb = _parse_rgb(fog_color)
        vol.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        vol.inputs["Density"].default_value = fog_val
        if "Anisotropy" in vol.inputs:
            vol.inputs["Anisotropy"].default_value = 0.6
        nt.links.new(vol.outputs["Volume"], w_out.inputs["Volume"])

    dof_on = False
    if float(dof_dist) > 0.0 and scene.camera is not None and scene.camera.data is not None:
        dof = scene.camera.data.dof
        dof.use_dof = True
        dof.focus_distance = float(dof_dist)
        dof.aperture_fstop = max(0.1, float(fstop))
        dof_on = True

    ctx.record_note(
        f"look_dev look={applied_look!r} exp={exposure} bloom={bloom_on} fog={fog_val} dof={dof_on}"
    )
    return {
        "look": applied_look,
        "exposure": float(exposure),
        "bloom": bloom_on,
        "fog": fog_val,
        "dof": dof_on,
    }
