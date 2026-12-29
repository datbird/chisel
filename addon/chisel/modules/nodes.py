"""Shader, Geometry Nodes, PBR texture folder, and Compositor operations for Chisel v2."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import bpy

from ..compat import bsdf_socket, get_compositor_tree, set_image_colorspace
from ..lang.runtime import BatchContext, GeometryError, Shape
from . import require_flag

_IMAGE_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".tga", ".tif", ".tiff", ".exr", ".hdr", ".bmp", ".webp"}
)

_BSDF_SOCKET_ALIASES: dict[str, tuple[str, ...]] = {
    "base color": ("Base Color", "Color"),
    "color": ("Base Color", "Color"),
    "subsurface": ("Subsurface Weight", "Subsurface"),
    "subsurface weight": ("Subsurface Weight", "Subsurface"),
    "specular": ("Specular IOR Level", "Specular"),
    "specular ior level": ("Specular IOR Level", "Specular"),
    "transmission": ("Transmission Weight", "Transmission"),
    "transmission weight": ("Transmission Weight", "Transmission"),
    "coat": ("Coat Weight", "Clearcoat"),
    "coat weight": ("Coat Weight", "Clearcoat"),
    "clearcoat": ("Coat Weight", "Clearcoat"),
    "coat roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "clearcoat roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "sheen": ("Sheen Weight", "Sheen"),
    "sheen weight": ("Sheen Weight", "Sheen"),
    "emission": ("Emission Color", "Emission"),
    "emission color": ("Emission Color", "Emission"),
}

# Known Principled BSDF defaults that differ from generic socket RNA defaults.
_BSDF_KNOWN_DEFAULTS: dict[str, Any] = {
    "Base Color": (0.8, 0.8, 0.8, 1.0),
    "Metallic": 0.0,
    "Roughness": 0.5,
    "IOR": 1.5,
    "Alpha": 1.0,
    "Subsurface Weight": 0.0,
    "Subsurface Radius": (1.0, 0.2, 0.1),
    "Subsurface Scale": 0.05,
    "Subsurface Anisotropy": 0.0,
    "Specular IOR Level": 0.5,
    "Specular Tint": (1.0, 1.0, 1.0, 1.0),
    "Anisotropic": 0.0,
    "Anisotropic Rotation": 0.0,
    "Transmission Weight": 0.0,
    "Coat Weight": 0.0,
    "Coat Roughness": 0.03,
    "Coat IOR": 1.5,
    "Coat Tint": (1.0, 1.0, 1.0, 1.0),
    "Sheen Weight": 0.0,
    "Sheen Roughness": 0.5,
    "Sheen Tint": (1.0, 1.0, 1.0, 1.0),
    "Emission Color": (1.0, 1.0, 1.0, 1.0),
    "Emission Strength": 0.0,
    "Thin Film Thickness": 0.0,
    "Thin Film IOR": 1.33,
}

_BSDF_ALWAYS_SHOW = frozenset({"Base Color", "Roughness", "Metallic"})

_NODE_SKIP_RNA_PROPS = frozenset(
    {
        "name",
        "label",
        "select",
        "hide",
        "mute",
        "show_options",
        "show_preview",
        "show_texture",
        "use_custom_color",
        "width",
        "height",
    }
)


def _fmt_num(val: float) -> str:
    txt = f"{float(val):.4f}"
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return "0" if txt in ("", "-0") else txt


def _fmt_val(val: Any) -> str:
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return _fmt_num(val)
    if isinstance(val, str):
        return repr(val)
    try:
        items = list(val)
        if items and all(isinstance(x, (int, float)) for x in items):
            return "(" + ", ".join(_fmt_num(x) for x in items) + ")"
    except TypeError:
        pass
    return repr(val)


def _approx_equal(a: Any, b: Any, tol: float = 1e-4) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    try:
        la = list(a)
        lb = list(b)
        if len(la) == len(lb) and all(isinstance(x, (int, float)) for x in la):
            return all(abs(float(x) - float(y)) <= tol for x, y in zip(la, lb))
    except TypeError:
        pass
    return a == b


def _is_default_input(node: Any, sock: Any) -> bool:
    name = getattr(sock, "name", "")
    val = sock.default_value
    if getattr(node, "bl_idname", "") == "ShaderNodeBsdfPrincipled":
        if name in _BSDF_ALWAYS_SHOW:
            return False
        if name in _BSDF_KNOWN_DEFAULTS:
            return _approx_equal(val, _BSDF_KNOWN_DEFAULTS[name])
    sock_type = getattr(sock, "type", "")
    if sock_type == "VECTOR" and _approx_equal(val, (0.0, 0.0, 0.0)):
        return True
    prop = sock.bl_rna.properties.get("default_value") if hasattr(sock, "bl_rna") else None
    if prop is not None:
        if getattr(prop, "is_array", False):
            d_arr = getattr(prop, "default_array", None)
            if d_arr is not None and _approx_equal(val, d_arr):
                return True
        elif hasattr(prop, "default"):
            if _approx_equal(val, prop.default):
                return True
    return False


def _node_header_extras(node: Any) -> str:
    extras: list[str] = []
    if hasattr(node, "image"):
        img = getattr(node, "image", None)
        extras.append(f"image={img.name!r}" if img is not None else "image=None")
    for attr in ("operation", "blend_type", "data_type", "interpolation"):
        if hasattr(node, attr):
            val = getattr(node, attr)
            if isinstance(val, str) and val:
                extras.append(f"{attr}={val!r}")
    return (" " + " ".join(extras)) if extras else ""


def serialize_node_tree(nt: Any) -> str:
    """Serialize a Blender node tree into compact, deterministic LLM-readable text."""
    if nt is None:
        return "(no node tree)"

    lines: list[str] = ["nodes:"]
    nodes = sorted(nt.nodes, key=lambda n: n.name)
    if not nodes:
        lines.append("  (none)")
    for node in nodes:
        ntype = getattr(node, "bl_idname", None) or getattr(node, "type", "NODE")
        header = f"  [{node.name}:{ntype}{_node_header_extras(node)}]"
        inp_parts: list[str] = []
        for sock in node.inputs:
            if not getattr(sock, "enabled", True) or getattr(sock, "hide", False):
                continue
            if getattr(sock, "is_linked", False):
                continue
            if not hasattr(sock, "default_value"):
                continue
            if _is_default_input(node, sock):
                continue
            inp_parts.append(f"{sock.name}={_fmt_val(sock.default_value)}")
        if inp_parts:
            lines.append(f"{header} inputs({', '.join(inp_parts)})")
        else:
            lines.append(header)

    lines.append("links:")
    links = sorted(
        nt.links,
        key=lambda lk: (
            lk.from_node.name,
            lk.from_socket.name,
            lk.to_node.name,
            lk.to_socket.name,
        ),
    )
    if not links:
        lines.append("  (none)")
    else:
        for lk in links:
            lines.append(
                f"  {lk.from_node.name}.{lk.from_socket.name} -> {lk.to_node.name}.{lk.to_socket.name}"
            )
    return "\n".join(lines)


def _find_geonodes_modifier(obj: bpy.types.Object) -> bpy.types.Modifier | None:
    for mod in obj.modifiers:
        if mod.type == "NODES":
            return mod
    return None


def _ensure_geonodes_group(name: str) -> Any:
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    if hasattr(ng, "interface"):
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    inp = ng.nodes.new("NodeGroupInput")
    inp.location = (-200.0, 0.0)
    out = ng.nodes.new("NodeGroupOutput")
    out.location = (200.0, 0.0)
    if "Geometry" in inp.outputs and "Geometry" in out.inputs:
        ng.links.new(inp.outputs["Geometry"], out.inputs["Geometry"])
    return ng


def _resolve_target_tree(
    target: Any,
    kind: str,
    *,
    create: bool,
) -> tuple[Any, str]:
    k = str(kind).strip().lower()
    if k not in ("shader", "geometry", "world"):
        raise ValueError(
            f"unknown node tree kind '{kind}'; expected 'shader', 'geometry', or 'world'"
        )

    if k == "world":
        world = None
        if target is None or (isinstance(target, str) and target.strip().lower() in ("", "world", "scene")):
            world = bpy.context.scene.world
        elif isinstance(target, str):
            world = bpy.data.worlds.get(target.strip()) or bpy.context.scene.world
        elif hasattr(target, "node_tree") and hasattr(target, "use_nodes"):
            world = target
        else:
            world = bpy.context.scene.world
        if world is None:
            if not create:
                raise ValueError("scene has no world")
            wname = target.strip() if isinstance(target, str) and target.strip() else "World"
            world = bpy.data.worlds.new(wname)
            bpy.context.scene.world = world
        if create and not getattr(world, "use_nodes", False):
            world.use_nodes = True
        nt = getattr(world, "node_tree", None) if getattr(world, "use_nodes", False) else None
        if nt is None and not create:
            raise ValueError(f"world '{world.name}' does not use nodes")
        return nt, world.name

    if k == "shader":
        mat = None
        if isinstance(target, Shape):
            obj = target.ensure_linked()
            if obj.type != "MESH" or obj.data is None:
                raise GeometryError(f"object '{obj.name}' cannot hold materials")
            mat = obj.active_material
            if mat is None and len(obj.data.materials) > 0:
                mat = obj.data.materials[0]
            if mat is None:
                if not create:
                    raise ValueError(f"object '{obj.name}' has no material")
                mat = bpy.data.materials.new(f"{obj.name}_Mat")
                mat.use_nodes = True
                obj.data.materials.append(mat)
        elif isinstance(target, str):
            mat = bpy.data.materials.get(target)
            if mat is None:
                obj = bpy.context.scene.objects.get(target)
                if obj is not None and obj.type == "MESH" and obj.data is not None:
                    mat = obj.active_material or (
                        obj.data.materials[0] if len(obj.data.materials) > 0 else None
                    )
                    if mat is None and create:
                        mat = bpy.data.materials.new(f"{obj.name}_Mat")
                        mat.use_nodes = True
                        obj.data.materials.append(mat)
                elif create:
                    mat = bpy.data.materials.new(target)
                    mat.use_nodes = True
                else:
                    raise ValueError(f"material '{target}' not found")
        elif hasattr(target, "node_tree") and hasattr(target, "use_nodes"):
            mat = target
        else:
            raise TypeError(f"expected Shape or material name, got {type(target).__name__}")

        if create and not getattr(mat, "use_nodes", False):
            mat.use_nodes = True
        nt = getattr(mat, "node_tree", None) if getattr(mat, "use_nodes", False) else None
        if nt is None and not create:
            raise ValueError(f"material '{mat.name}' does not use nodes")
        return nt, mat.name

    # kind == "geometry"
    if isinstance(target, Shape):
        obj = target.ensure_linked()
        mod = _find_geonodes_modifier(obj)
        if mod is None:
            if not create:
                raise ValueError(f"object '{obj.name}' has no Geometry Nodes modifier")
            mod = obj.modifiers.new(name="GeometryNodes", type="NODES")
        if mod.node_group is None:
            if not create:
                raise ValueError(f"Geometry Nodes modifier on '{obj.name}' has no node_group")
            mod.node_group = _ensure_geonodes_group(f"{obj.name}_GeoNodes")
        return mod.node_group, mod.node_group.name

    if isinstance(target, str):
        ng = bpy.data.node_groups.get(target)
        if ng is not None:
            return ng, ng.name
        obj = bpy.context.scene.objects.get(target)
        if obj is not None:
            mod = _find_geonodes_modifier(obj)
            if mod is None:
                if not create:
                    raise ValueError(f"object '{obj.name}' has no Geometry Nodes modifier")
                mod = obj.modifiers.new(name="GeometryNodes", type="NODES")
            if mod.node_group is None:
                if not create:
                    raise ValueError(f"Geometry Nodes modifier on '{obj.name}' has no node_group")
                mod.node_group = _ensure_geonodes_group(f"{obj.name}_GeoNodes")
            return mod.node_group, mod.node_group.name
        if create:
            ng = _ensure_geonodes_group(target)
            return ng, ng.name
        raise ValueError(f"geometry node group '{target}' not found")

    raise TypeError(f"expected Shape or node group name, got {type(target).__name__}")


def _resolve_socket(sockets: Any, spec: Any, *, use_bsdf_alias: bool = False) -> Any:
    if isinstance(spec, int) and not isinstance(spec, bool):
        if 0 <= spec < len(sockets):
            return sockets[spec]
        raise ValueError(f"socket index {spec} out of range (0..{len(sockets) - 1})")
    if not isinstance(spec, str):
        raise TypeError(f"socket specifier must be str or int, got {type(spec).__name__}")

    def _pick(matches: list[Any]) -> Any:
        for s in matches:
            if getattr(s, "enabled", True):
                return s
        return matches[0]

    exact = [s for s in sockets if s.name == spec]
    if exact:
        return _pick(exact)

    by_id = [s for s in sockets if getattr(s, "identifier", None) == spec]
    if by_id:
        return _pick(by_id)

    key = spec.strip().lower()
    if use_bsdf_alias and key in _BSDF_SOCKET_ALIASES:
        for cand in _BSDF_SOCKET_ALIASES[key]:
            cand_matches = [s for s in sockets if s.name == cand]
            if cand_matches:
                return _pick(cand_matches)

    ci = [s for s in sockets if s.name.lower() == key]
    if ci:
        return _pick(ci)
    return None


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _parse_hex_rgba(raw: str) -> tuple[float, float, float, float]:
    s = raw.strip().lstrip("#")
    if len(s) == 6:
        return (
            _srgb_to_linear(int(s[0:2], 16) / 255.0),
            _srgb_to_linear(int(s[2:4], 16) / 255.0),
            _srgb_to_linear(int(s[4:6], 16) / 255.0),
            1.0,
        )
    if len(s) == 8:
        return (
            _srgb_to_linear(int(s[0:2], 16) / 255.0),
            _srgb_to_linear(int(s[2:4], 16) / 255.0),
            _srgb_to_linear(int(s[4:6], 16) / 255.0),
            int(s[6:8], 16) / 255.0,
        )
    raise ValueError(f"invalid hex color '{raw}'")


def _coerce_socket_value(sock: Any, value: Any) -> Any:
    stype = getattr(sock, "type", "")
    if stype == "RGBA":
        if isinstance(value, str):
            return _parse_hex_rgba(value)
        if isinstance(value, (tuple, list)):
            if len(value) == 3:
                return (float(value[0]), float(value[1]), float(value[2]), 1.0)
            if len(value) == 4:
                return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
    elif stype == "VECTOR":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            f = float(value)
            return (f, f, f)
        if isinstance(value, (tuple, list)) and len(value) == 3:
            return (float(value[0]), float(value[1]), float(value[2]))
    elif stype in ("VALUE", "FLOAT"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif stype == "INT":
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
    elif stype == "BOOLEAN":
        return bool(value)
    return value


def _snapshot_tree(nt: Any) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]]]:
    nodes_snap: list[dict[str, Any]] = []
    for node in nt.nodes:
        props: dict[str, Any] = {}
        for prop in node.bl_rna.properties:
            pid = prop.identifier
            if pid in _NODE_SKIP_RNA_PROPS or prop.is_readonly:
                continue
            if prop.type in ("BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"):
                try:
                    props[pid] = getattr(node, pid)
                except Exception:
                    pass
        img = getattr(node, "image", None) if hasattr(node, "image") else None
        inputs_snap: list[tuple[int, Any]] = []
        for idx, sock in enumerate(node.inputs):
            if hasattr(sock, "default_value"):
                val = sock.default_value
                try:
                    val = tuple(val)
                except TypeError:
                    pass
                inputs_snap.append((idx, val))
        nodes_snap.append(
            {
                "name": node.name,
                "bl_idname": node.bl_idname,
                "location": (float(node.location[0]), float(node.location[1])),
                "props": props,
                "image": img,
                "inputs": inputs_snap,
            }
        )
    links_snap = [
        (lk.from_node.name, lk.from_socket.identifier, lk.to_node.name, lk.to_socket.identifier)
        for lk in nt.links
    ]
    return nodes_snap, links_snap


def _restore_tree(
    nt: Any,
    nodes_snap: list[dict[str, Any]],
    links_snap: list[tuple[str, str, str, str]],
) -> None:
    nt.links.clear()
    nt.nodes.clear()
    for info in nodes_snap:
        node = nt.nodes.new(type=info["bl_idname"])
        node.name = info["name"]
        node.location = info["location"]
        for pid, pval in info["props"].items():
            try:
                setattr(node, pid, pval)
            except Exception:
                pass
        if info["image"] is not None and hasattr(node, "image"):
            try:
                node.image = info["image"]
            except Exception:
                pass
        for idx, val in info["inputs"]:
            if idx < len(node.inputs) and hasattr(node.inputs[idx], "default_value"):
                try:
                    node.inputs[idx].default_value = val
                except Exception:
                    pass
    for fn, fs_id, tn, ts_id in links_snap:
        src = nt.nodes.get(fn)
        dst = nt.nodes.get(tn)
        if src is None or dst is None:
            continue
        out_s = _resolve_socket(src.outputs, fs_id)
        in_s = _resolve_socket(dst.inputs, ts_id)
        if out_s is not None and in_s is not None:
            nt.links.new(out_s, in_s)


def _apply_node_patch(nt: Any, ops: list[Any]) -> None:
    if not isinstance(ops, (list, tuple)):
        raise TypeError("ops must be a list or tuple of patch operations")
    nodes_snap, links_snap = _snapshot_tree(nt)
    try:
        for raw_op in ops:
            if not isinstance(raw_op, (list, tuple)) or not raw_op:
                raise ValueError(f"invalid patch op {raw_op!r}")
            action = str(raw_op[0]).strip().lower()

            if action == "add":
                if len(raw_op) not in (3, 4):
                    raise ValueError(f"'add' requires 3 or 4 items, got {raw_op!r}")
                bl_idname = str(raw_op[1])
                node_name = str(raw_op[2])
                if node_name in nt.nodes:
                    raise ValueError(f"node '{node_name}' already exists")
                try:
                    node = nt.nodes.new(type=bl_idname)
                except RuntimeError as exc:
                    raise ValueError(f"invalid node type '{bl_idname}': {exc}") from exc
                node.name = node_name
                if len(raw_op) == 4:
                    loc = raw_op[3]
                    if not isinstance(loc, (list, tuple)) or len(loc) != 2:
                        raise ValueError(f"node location must be (x, y), got {loc!r}")
                    node.location = (float(loc[0]), float(loc[1]))

            elif action == "remove":
                if len(raw_op) != 2:
                    raise ValueError(f"'remove' requires 2 items, got {raw_op!r}")
                node_name = str(raw_op[1])
                node = nt.nodes.get(node_name)
                if node is None:
                    raise ValueError(f"node '{node_name}' not found")
                nt.nodes.remove(node)

            elif action == "set":
                if len(raw_op) != 4:
                    raise ValueError(f"'set' requires 4 items, got {raw_op!r}")
                node_name = str(raw_op[1])
                key = str(raw_op[2])
                val = raw_op[3]
                node = nt.nodes.get(node_name)
                if node is None:
                    raise ValueError(f"node '{node_name}' not found")
                sock = _resolve_socket(node.inputs, key, use_bsdf_alias=True)
                if sock is not None:
                    if not hasattr(sock, "default_value"):
                        raise ValueError(f"socket '{sock.name}' on '{node_name}' has no default_value")
                    sock.default_value = _coerce_socket_value(sock, val)
                elif key == "image" and hasattr(node, "image"):
                    if val is None:
                        node.image = None
                    elif isinstance(val, str):
                        img = bpy.data.images.get(val)
                        if img is None:
                            p = Path(val).expanduser()
                            if not p.is_file():
                                raise FileNotFoundError(f"image '{val}' not found")
                            img = bpy.data.images.load(str(p), check_existing=True)
                        node.image = img
                    else:
                        node.image = val
                elif hasattr(node, key):
                    setattr(node, key, val)
                else:
                    raise ValueError(
                        f"socket or property '{key}' not found on node '{node_name}' ({node.bl_idname})"
                    )

            elif action == "link":
                if len(raw_op) != 5:
                    raise ValueError(f"'link' requires 5 items, got {raw_op!r}")
                from_name, from_sock_spec, to_name, to_sock_spec = (
                    str(raw_op[1]),
                    raw_op[2],
                    str(raw_op[3]),
                    raw_op[4],
                )
                src = nt.nodes.get(from_name)
                if src is None:
                    raise ValueError(f"source node '{from_name}' not found")
                dst = nt.nodes.get(to_name)
                if dst is None:
                    raise ValueError(f"target node '{to_name}' not found")
                out_sock = _resolve_socket(src.outputs, from_sock_spec)
                if out_sock is None:
                    raise ValueError(
                        f"output socket '{from_sock_spec}' not found on '{from_name}'"
                    )
                in_sock = _resolve_socket(dst.inputs, to_sock_spec, use_bsdf_alias=True)
                if in_sock is None:
                    raise ValueError(
                        f"input socket '{to_sock_spec}' not found on '{to_name}'"
                    )
                nt.links.new(out_sock, in_sock)

            elif action == "unlink":
                if len(raw_op) != 3:
                    raise ValueError(f"'unlink' requires 3 items, got {raw_op!r}")
                to_name, to_sock_spec = str(raw_op[1]), raw_op[2]
                dst = nt.nodes.get(to_name)
                if dst is None:
                    raise ValueError(f"node '{to_name}' not found")
                in_sock = _resolve_socket(dst.inputs, to_sock_spec, use_bsdf_alias=True)
                if in_sock is None:
                    raise ValueError(f"input socket '{to_sock_spec}' not found on '{to_name}'")
                for lk in list(nt.links):
                    if lk.to_node == dst and lk.to_socket == in_sock:
                        nt.links.remove(lk)

            else:
                raise ValueError(f"unknown node patch operation '{action}'")
    except Exception:
        _restore_tree(nt, nodes_snap, links_snap)
        raise


def op_nodes_dump(ctx: BatchContext, target: Any = None, kind: str = "shader") -> str:
    """Dump a shader, geometry, or world node tree into compact LLM-readable text."""
    require_flag(ctx.config, "module_nodes", "nodes_dump")
    nt, label = _resolve_target_tree(target, kind, create=False)
    ctx.record_note(f"nodes_dump {kind}: {label}")
    return serialize_node_tree(nt)


def op_node_patch(
    ctx: BatchContext,
    target: Any,
    ops: list[Any],
    kind: str = "shader",
) -> str:
    """Apply transactional patch operations to a shader or geometry node tree."""
    require_flag(ctx.config, "module_nodes", "node_patch")
    nt, label = _resolve_target_tree(target, kind, create=True)
    _apply_node_patch(nt, ops)
    ctx.record_note(f"node_patch {kind}: {len(ops)} ops on {label}")
    return serialize_node_tree(nt)


def _classify_pbr_map(stem: str) -> str | None:
    lower = stem.lower()
    tokens = set(re.split(r"[_\-\s.]+", lower))
    if any(k in lower for k in ("albedo", "basecolor", "base_color", "diffuse")) or bool(
        tokens & {"color", "col", "diff", "bc"}
    ):
        return "albedo"
    if "rough" in lower:
        return "roughness"
    if "metal" in lower:
        return "metallic"
    if "normal" in lower or bool(tokens & {"nrm", "nor", "norm", "nrml"}):
        return "normal"
    if "ambient" in lower or "occlusion" in lower or "ao" in tokens:
        return "ao"
    if "disp" in lower or "height" in lower or "bump" in lower:
        return "displacement"
    if "emiss" in lower:
        return "emission"
    return None


def op_pbr_folder(
    ctx: BatchContext,
    shape_or_mat: Any,
    name: str,
    folder: str,
) -> Shape | str:
    """Load PBR texture maps from a local folder and wire them into Principled BSDF."""
    require_flag(ctx.config, "module_nodes", "pbr_folder")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("material name must be a non-empty string")
    folder_path = Path(folder).expanduser()
    if not folder_path.is_dir():
        raise FileNotFoundError(f"PBR folder not found: '{folder}'")

    found_maps: dict[str, Path] = {}
    for entry in sorted(folder_path.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file() or entry.suffix.lower() not in _IMAGE_EXTS:
            continue
        channel = _classify_pbr_map(entry.stem)
        if channel is not None and channel not in found_maps:
            found_maps[channel] = entry

    if not found_maps:
        raise ValueError(f"no PBR texture maps found in '{folder}'")

    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "Material Output"
    out.location = (400.0, 0.0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    bsdf.location = (100.0, 0.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def _add_tex(channel: str, path: Path, colorspace: str, y: float) -> Any:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = f"Tex_{channel}"
        tex.location = (-500.0, y)
        img = bpy.data.images.load(str(path), check_existing=True)
        set_image_colorspace(img, colorspace)
        tex.image = img
        return tex

    wired: list[str] = []
    tex_y = 300.0

    albedo_tex = None
    if "albedo" in found_maps:
        albedo_tex = _add_tex("albedo", found_maps["albedo"], "sRGB", tex_y)
        tex_y -= 260.0
        wired.append("albedo")

    ao_tex = None
    if "ao" in found_maps:
        ao_tex = _add_tex("ao", found_maps["ao"], "Non-Color", tex_y)
        tex_y -= 260.0
        wired.append("ao")

    base_sock = bsdf_socket(bsdf, "Base Color", "Color")
    if base_sock is not None:
        if albedo_tex is not None and ao_tex is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.name = "AO_Multiply"
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.location = (-180.0, 260.0)
            fac_sock = _resolve_socket(mix.inputs, "Factor")
            if fac_sock is not None:
                fac_sock.default_value = 1.0
            a_sock = _resolve_socket(mix.inputs, "A")
            b_sock = _resolve_socket(mix.inputs, "B")
            res_sock = _resolve_socket(mix.outputs, "Result")
            if a_sock is not None and b_sock is not None and res_sock is not None:
                nt.links.new(albedo_tex.outputs["Color"], a_sock)
                nt.links.new(ao_tex.outputs["Color"], b_sock)
                nt.links.new(res_sock, base_sock)
        elif albedo_tex is not None:
            nt.links.new(albedo_tex.outputs["Color"], base_sock)
        elif ao_tex is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.name = "AO_Multiply"
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.location = (-180.0, 260.0)
            fac_sock = _resolve_socket(mix.inputs, "Factor")
            if fac_sock is not None:
                fac_sock.default_value = 1.0
            a_sock = _resolve_socket(mix.inputs, "A")
            b_sock = _resolve_socket(mix.inputs, "B")
            res_sock = _resolve_socket(mix.outputs, "Result")
            if a_sock is not None:
                a_sock.default_value = (0.8, 0.8, 0.8, 1.0)
            if b_sock is not None and res_sock is not None:
                nt.links.new(ao_tex.outputs["Color"], b_sock)
                nt.links.new(res_sock, base_sock)

    if "roughness" in found_maps:
        tex = _add_tex("roughness", found_maps["roughness"], "Non-Color", tex_y)
        tex_y -= 260.0
        rsock = bsdf_socket(bsdf, "Roughness")
        if rsock is not None:
            nt.links.new(tex.outputs["Color"], rsock)
            wired.append("roughness")

    if "metallic" in found_maps:
        tex = _add_tex("metallic", found_maps["metallic"], "Non-Color", tex_y)
        tex_y -= 260.0
        msock = bsdf_socket(bsdf, "Metallic")
        if msock is not None:
            nt.links.new(tex.outputs["Color"], msock)
            wired.append("metallic")

    normal_out_sock = None
    if "normal" in found_maps:
        tex = _add_tex("normal", found_maps["normal"], "Non-Color", tex_y)
        tex_y -= 260.0
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.name = "Normal Map"
        nrm_node.location = (-180.0, tex_y + 180.0)
        nt.links.new(tex.outputs["Color"], nrm_node.inputs["Color"])
        normal_out_sock = nrm_node.outputs["Normal"]
        nsock = bsdf_socket(bsdf, "Normal")
        if nsock is not None:
            nt.links.new(normal_out_sock, nsock)
        wired.append("normal")

    if "displacement" in found_maps:
        disp_path = found_maps["displacement"]
        tex = _add_tex("displacement", disp_path, "Non-Color", tex_y)
        tex_y -= 260.0
        stem_l = disp_path.stem.lower()
        if "bump" in stem_l and "disp" not in stem_l and "height" not in stem_l:
            bump = nt.nodes.new("ShaderNodeBump")
            bump.name = "Bump"
            bump.location = (-80.0, tex_y + 180.0)
            bump.inputs["Distance"].default_value = 0.02
            nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
            if normal_out_sock is not None:
                nt.links.new(normal_out_sock, bump.inputs["Normal"])
            nsock = bsdf_socket(bsdf, "Normal")
            if nsock is not None:
                nt.links.new(bump.outputs["Normal"], nsock)
            wired.append("bump")
        else:
            disp = nt.nodes.new("ShaderNodeDisplacement")
            disp.name = "Displacement"
            disp.location = (180.0, -260.0)
            disp.inputs["Scale"].default_value = 0.05
            nt.links.new(tex.outputs["Color"], disp.inputs["Height"])
            nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
            wired.append("displacement")

    if "emission" in found_maps:
        tex = _add_tex("emission", found_maps["emission"], "sRGB", tex_y)
        esock = bsdf_socket(bsdf, "Emission Color", "Emission")
        if esock is not None:
            nt.links.new(tex.outputs["Color"], esock)
            estr = bsdf_socket(bsdf, "Emission Strength")
            if estr is not None:
                estr.default_value = 1.0
            wired.append("emission")

    if isinstance(shape_or_mat, Shape):
        obj = shape_or_mat.ensure_linked()
        if obj.type != "MESH" or obj.data is None:
            raise GeometryError(f"pbr_folder requires a MESH object, got '{obj.name}'")
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        ctx.record_note(f"pbr_folder '{mat.name}' on '{obj.name}': {', '.join(wired)}")
        return shape_or_mat

    ctx.record_note(f"pbr_folder '{mat.name}': {', '.join(wired)}")
    return mat.name


def _coerce_rgba_color(val: Any) -> tuple[float, float, float, float]:
    if isinstance(val, str):
        return _parse_hex_rgba(val)
    if isinstance(val, (tuple, list)):
        if len(val) == 3:
            return (float(val[0]), float(val[1]), float(val[2]), 1.0)
        if len(val) == 4:
            return (float(val[0]), float(val[1]), float(val[2]), float(val[3]))
    raise ValueError(f"invalid color {val!r}")


def _scale_rgba(c: tuple[float, float, float, float], mult: float) -> tuple[float, float, float, float]:
    return (
        max(0.0, min(1.0, c[0] * mult)),
        max(0.0, min(1.0, c[1] * mult)),
        max(0.0, min(1.0, c[2] * mult)),
        c[3],
    )


def op_mat_proc(
    ctx: BatchContext,
    shape: Any,
    name: str | None = None,
    kind: str | None = None,
    color: Any = "#808080",
    color2: Any = None,
    scale: float = 12.0,
    bump: float = 0.2,
    rough: float = 0.5,
    metal: float = 0.0,
    sss: float = 0.0,
    coat: float = 0.0,
    emission: float = 0.0,
) -> Shape | str:
    """Build a multi-node procedural Cycles/EEVEE PBR material (piped `obj | mat_proc(name, kind, ...)` or standalone `mat_proc(name, kind, ...)`)."""
    require_flag(ctx.config, "module_nodes", "mat_proc")
    if isinstance(shape, str) and not isinstance(shape, Shape):
        # Standalone call: mat_proc(name, kind='noise', color=...)
        if kind is not None and color == "#808080":
            color = kind
        kind = name if name is not None else "noise"
        name = shape
        shape = None
    else:
        if kind is None:
            kind = "noise"
    if not isinstance(name, str) or not name.strip():
        raise ValueError("material name must be a non-empty string")
    k = str(kind).strip().lower()
    valid_kinds = ("scales", "leather", "fabric", "metal", "concrete", "tile", "wood", "glass", "emissive", "noise")
    if k not in valid_kinds:
        raise ValueError(f"unknown mat_proc kind '{kind}'; expected one of: {', '.join(valid_kinds)}")

    c1 = _coerce_rgba_color(color)
    c2 = _coerce_rgba_color(color2) if color2 is not None else _scale_rgba(c1, 0.58 if k in ("scales", "leather", "wood", "tile") else 0.78)
    sc = max(0.01, float(scale))
    bp = max(0.0, min(1.0, float(bump)))
    rg = max(0.0, min(1.0, float(rough)))
    mt = max(0.0, min(1.0, float(metal)))

    mat = bpy.data.materials.get(name.strip())
    if mat is None:
        mat = bpy.data.materials.new(name.strip())
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "Material Output"
    out.location = (520.0, 0.0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    bsdf.location = (220.0, 0.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Defaults per preset
    if k == "metal" and metal == 0.0:
        mt = 0.88
    if k == "glass":
        tr_sock = bsdf_socket(bsdf, "Transmission Weight", "Transmission")
        if tr_sock is not None:
            tr_sock.default_value = 0.92
        ior_sock = bsdf_socket(bsdf, "IOR")
        if ior_sock is not None:
            ior_sock.default_value = 1.48
        if rough == 0.5:
            rg = 0.06
        if coat == 0.0:
            coat = 0.4
    if k == "fabric":
        sh_sock = bsdf_socket(bsdf, "Sheen Weight", "Sheen")
        if sh_sock is not None:
            sh_sock.default_value = 0.55
    if k == "scales" and sss == 0.0:
        sss = 0.08
    if k == "leather" and coat == 0.0:
        coat = 0.18
    if k == "wood" and coat == 0.0:
        coat = 0.25

    for names, val in (
        (("Base Color", "Color"), c1),
        (("Roughness",), rg),
        (("Metallic",), mt),
        (("Subsurface Weight", "Subsurface"), max(0.0, min(1.0, float(sss)))),
        (("Coat Weight", "Clearcoat"), max(0.0, min(1.0, float(coat)))),
    ):
        sock = bsdf_socket(bsdf, *names)
        if sock is not None:
            sock.default_value = val

    em_strength = float(emission)
    if k == "emissive" and em_strength <= 0.0:
        em_strength = 6.0
    if em_strength > 0.0:
        esock = bsdf_socket(bsdf, "Emission Color", "Emission")
        if esock is not None:
            esock.default_value = c1
        estr = bsdf_socket(bsdf, "Emission Strength")
        if estr is not None:
            estr.default_value = em_strength

    if k != "emissive":
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.name = "TexCoord"
        tc.location = (-840.0, 0.0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.name = "Mapping"
        mp.location = (-640.0, 0.0)
        if k == "metal":
            mp.inputs["Scale"].default_value = (1.0, 14.0, 1.0)
        elif k == "wood":
            mp.inputs["Scale"].default_value = (1.0, 8.0, 1.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        height_out = None
        color_fac = None

        if k == "scales":
            vor = nt.nodes.new("ShaderNodeTexVoronoi")
            vor.name = "Scales_Voronoi"
            vor.feature = "DISTANCE_TO_EDGE"
            vor.inputs["Scale"].default_value = sc * 2.2
            vor.location = (-400.0, 120.0)
            nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])
            height_out = vor.outputs["Distance"]
            color_fac = vor.outputs["Distance"]
        elif k == "leather":
            vor = nt.nodes.new("ShaderNodeTexVoronoi")
            vor.name = "Leather_Grain"
            vor.feature = "F1"
            vor.inputs["Scale"].default_value = sc * 3.5
            vor.location = (-400.0, 120.0)
            nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])
            height_out = vor.outputs["Distance"]
            color_fac = vor.outputs["Distance"]
        elif k == "fabric":
            # Fine isotropic woven grain avoids 3D wave-band moire on curved garments.
            ns = nt.nodes.new("ShaderNodeTexNoise")
            ns.name = "Fabric_Weave"
            ns.inputs["Scale"].default_value = max(6.0, min(80.0, sc * 1.4))
            ns.inputs["Detail"].default_value = 8.0
            ns.inputs["Roughness"].default_value = 0.72
            ns.inputs["Distortion"].default_value = 0.25
            ns.location = (-400.0, 120.0)
            nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
            height_out = ns.outputs["Fac"]
            color_fac = ns.outputs["Fac"]
        elif k == "tile":
            brick = nt.nodes.new("ShaderNodeTexBrick")
            brick.name = "Tile_Grid"
            brick.inputs["Scale"].default_value = sc * 0.4
            brick.inputs["Mortar Size"].default_value = 0.015
            brick.inputs["Mortar Smooth"].default_value = 0.1
            brick.inputs["Color1"].default_value = c1
            brick.inputs["Color2"].default_value = _scale_rgba(c1, 0.88)
            brick.inputs["Mortar"].default_value = c2
            brick.location = (-360.0, 140.0)
            nt.links.new(mp.outputs["Vector"], brick.inputs["Vector"])
            bs = bsdf_socket(bsdf, "Base Color", "Color")
            if bs is not None:
                nt.links.new(brick.outputs["Color"], bs)
            height_out = brick.outputs["Fac"]
        elif k == "wood":
            wave = nt.nodes.new("ShaderNodeTexWave")
            wave.name = "Wood_Grain"
            wave.wave_type = "RINGS"
            wave.inputs["Scale"].default_value = sc * 0.5
            wave.inputs["Distortion"].default_value = 6.0
            wave.inputs["Detail"].default_value = 4.0
            wave.location = (-400.0, 120.0)
            nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
            height_out = wave.outputs["Fac"]
            color_fac = wave.outputs["Fac"]
        else:
            # concrete, metal, glass, noise
            ns = nt.nodes.new("ShaderNodeTexNoise")
            ns.name = "Surface_Noise"
            ns.inputs["Scale"].default_value = sc
            ns.inputs["Detail"].default_value = 8.0 if k in ("concrete", "noise") else 5.0
            ns.inputs["Roughness"].default_value = 0.65 if k == "concrete" else 0.5
            ns.location = (-400.0, 120.0)
            nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
            height_out = ns.outputs["Fac"]
            color_fac = ns.outputs["Fac"]

        if color_fac is not None and k != "glass":
            mix = nt.nodes.new("ShaderNodeMix")
            mix.name = "Color_Mix"
            mix.data_type = "RGBA"
            mix.location = (-120.0, 180.0)
            fac_s = _resolve_socket(mix.inputs, "Factor")
            a_s = _resolve_socket(mix.inputs, "A")
            b_s = _resolve_socket(mix.inputs, "B")
            res_s = _resolve_socket(mix.outputs, "Result")
            bs = bsdf_socket(bsdf, "Base Color", "Color")
            if a_s is not None and b_s is not None and fac_s is not None and res_s is not None and bs is not None:
                a_s.default_value = c2
                b_s.default_value = c1
                nt.links.new(color_fac, fac_s)
                nt.links.new(res_s, bs)

        if height_out is not None and k != "glass":
            rm = nt.nodes.new("ShaderNodeMapRange")
            rm.name = "Rough_Range"
            rm.location = (-120.0, -20.0)
            rm.inputs["To Min"].default_value = max(0.04, rg - 0.14)
            rm.inputs["To Max"].default_value = min(0.98, rg + 0.14)
            nt.links.new(height_out, rm.inputs["Value"])
            rsock = bsdf_socket(bsdf, "Roughness")
            if rsock is not None:
                nt.links.new(rm.outputs["Result"], rsock)

        if height_out is not None and bp > 0.0:
            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.name = "Surface_Bump"
            bmp.location = (-80.0, -240.0)
            bmp.inputs["Strength"].default_value = bp
            bmp.inputs["Distance"].default_value = (
                0.015 if k in ("scales", "tile", "concrete")
                else (0.0025 if k == "fabric" else 0.006)
            )
            nt.links.new(height_out, bmp.inputs["Height"])
            nsock = bsdf_socket(bsdf, "Normal")
            if nsock is not None:
                nt.links.new(bmp.outputs["Normal"], nsock)

    if isinstance(shape, Shape):
        obj = shape.ensure_linked()
        if obj.type != "MESH" or obj.data is None:
            raise GeometryError(f"mat_proc requires a MESH object, got '{obj.name}'")
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        ctx.record_changed(obj.name)
        return shape

    ctx.record_note(f"mat_proc '{mat.name}' ({k})")
    return mat.name


def op_compositor_dump(ctx: BatchContext) -> str:
    """Dump the active scene's compositor node tree."""
    require_flag(ctx.config, "module_nodes", "compositor_dump")
    require_flag(ctx.config, "allow_compositor_edits", "compositor_dump")
    nt = get_compositor_tree(bpy.context.scene, create=False)
    ctx.record_note("compositor_dump")
    return serialize_node_tree(nt)


def op_compositor_patch(ctx: BatchContext, ops: list[Any]) -> str:
    """Apply transactional patch operations to the active scene's compositor node tree."""
    require_flag(ctx.config, "module_nodes", "compositor_patch")
    require_flag(ctx.config, "allow_compositor_edits", "compositor_patch")
    nt = get_compositor_tree(bpy.context.scene, create=True)
    if nt is None:
        raise RuntimeError("compositor node tree is unavailable")
    _apply_node_patch(nt, ops)
    ctx.record_note(f"compositor_patch: {len(ops)} ops")
    return serialize_node_tree(nt)
