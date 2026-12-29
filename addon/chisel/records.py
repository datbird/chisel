"""Per-object records: what each object looks like, and named diffs between two versions."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix

RECORD_VERSION = 1
MAX_WEIGHT_VERTS = 20000

# UI state and derived values, not user edits
_SKIP_PROPS = frozenset(
    {
        "rna_type", "name", "name_full", "session_uid", "tag", "is_active", "is_override_data",
        "show_expanded", "show_in_editmode", "show_on_cage", "show_viewport", "use_pin_to_last",
        "use_fake_user", "use_extra_user", "id_data", "original", "asset_data", "library",
        "preview", "preview_render_type", "use_preview_world", "open_warnings_panel",
        "open_output_attributes_panel", "open_manage_panel", "open_bake_panel",
        "open_bake_data_blocks_panel", "open_named_attributes_panel",
    }
)
# node editor layout
_SKIP_NODE_PROPS = _SKIP_PROPS | {
    "location", "location_absolute", "width", "height", "width_hidden", "dimensions", "select",
    "hide", "show_options", "show_preview", "show_texture", "label", "color_tag", "color",
    "use_custom_color", "is_active_output", "warning_propagation", "parent",
}
# channels that read the same in every Blender version
STABLE_CHANNELS = frozenset(
    {"type", "matrix", "parent", "materials", "mesh", "verts", "uv", "hidden", "collections"}
)

CHANNEL_LABELS = {
    "mesh": "mesh edited",
    "uv": "UVs edited",
    "shapekeys": "shape keys edited",
    "weights": "vertex weights edited",
    "anim": "animation edited",
}


def _hash(*chunks: Any) -> str:
    h = hashlib.blake2b(digest_size=10)
    for chunk in chunks:
        h.update(chunk if isinstance(chunk, (bytes, memoryview)) else str(chunk).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


class Names:
    """Original names of datablocks, for files whose names Blender changed while appending."""

    def __init__(self) -> None:
        self._by_ptr: dict[int, str] = {}

    def add(self, item: Any, name: str) -> None:
        self._by_ptr[item.as_pointer()] = name

    def of(self, item: Any) -> str | None:
        if item is None:
            return None
        return self._by_ptr.get(item.as_pointer(), item.name)


def _plain(value: Any, names: Names) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else str(value)
    if isinstance(value, bpy.types.ID):
        return names.of(value)
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict(), names)
    if hasattr(value, "to_list"):
        return _plain(value.to_list(), names)
    if isinstance(value, dict):
        return {str(k): _plain(v, names) for k, v in value.items()}
    if hasattr(value, "__iter__"):
        return [_plain(v, names) for v in value]
    return type(value).__name__


def _curve_points(mapping: Any) -> list[Any]:
    return [
        [[round(float(p.location[0]), 5), round(float(p.location[1]), 5), p.handle_type] for p in c.points]
        for c in mapping.curves
    ]


def dump_props(item: Any, names: Names, skip: frozenset[str] = _SKIP_PROPS) -> dict[str, Any]:
    """Plain values of an RNA struct's own editable settings."""
    out: dict[str, Any] = {}
    for prop in item.bl_rna.properties:
        pid = prop.identifier
        if pid in skip or pid.startswith("bl_"):
            continue
        try:
            if prop.type in ("BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"):
                if not prop.is_readonly:
                    out[pid] = _plain(getattr(item, pid), names)
            elif prop.type == "POINTER":
                val = getattr(item, pid)
                if val is None:
                    continue
                if isinstance(val, bpy.types.ID):
                    if not isinstance(val, bpy.types.NodeTree) or pid in ("node_group", "node_tree"):
                        out[pid] = names.of(val)
                elif isinstance(val, bpy.types.ColorRamp):
                    out[pid] = [val.interpolation, val.color_mode] + [
                        [_plain(e.position, names), _plain(e.color, names)] for e in val.elements
                    ]
                elif isinstance(val, bpy.types.CurveMapping):
                    out[pid] = _curve_points(val)
        except Exception:
            continue
    return out


def dump_nodes(tree: Any, names: Names, _seen: tuple[int, ...] = ()) -> Any:
    if tree is None or tree.as_pointer() in _seen:
        return None
    seen = _seen + (tree.as_pointer(),)
    nodes = {}
    for node in tree.nodes:
        if node.bl_idname in ("NodeFrame", "NodeReroute"):
            continue
        row = {"type": node.bl_idname, "set": dump_props(node, names, _SKIP_NODE_PROPS)}
        if node.mute:
            row["mute"] = True
        inputs = {}
        for i, sock in enumerate(node.inputs):
            if hasattr(sock, "default_value"):
                inputs[f"{i}:{sock.name}"] = _plain(sock.default_value, names)
        row["in"] = inputs
        # value and color nodes keep their setting on the output
        if not node.inputs:
            row["out"] = [
                _plain(s.default_value, names) for s in node.outputs if hasattr(s, "default_value")
            ]
        inner = getattr(node, "node_tree", None)
        if inner is not None:
            row["group"] = dump_nodes(inner, names, seen)
        nodes[node.name] = row
    links = sorted(
        f"{ln.from_node.name}.{ln.from_socket.identifier}>{ln.to_node.name}.{ln.to_socket.identifier}"
        for ln in tree.links
        if ln.from_node is not None and ln.to_node is not None
    )
    return {"nodes": nodes, "links": links}


def _foreach(coll: Any, attr: str, width: int, dtype: Any) -> bytes:
    arr = np.empty(len(coll) * width, dtype=dtype)
    if len(arr):
        coll.foreach_get(attr, arr)
    return arr.tobytes()


_ATTR_READ = {
    "FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int32),
    "BOOLEAN": ("value", 1, bool), "FLOAT2": ("vector", 2, np.float32),
    "FLOAT_VECTOR": ("vector", 3, np.float32), "FLOAT_COLOR": ("color", 4, np.float32),
    "BYTE_COLOR": ("color", 4, np.float32), "QUATERNION": ("value", 4, np.float32),
    "INT32_2D": ("value", 2, np.int32), "INT16_2D": ("value", 2, np.int32),
}
_TOPOLOGY = (".edge_verts", ".corner_vert")


def _is_uv(attr: Any) -> bool:
    return (attr.data_type == "FLOAT2" and attr.domain == "CORNER") or attr.name == "uv_seam"


def _attr_hash(mesh: Any, uvs: bool) -> list[Any]:
    chunks: list[Any] = []
    for attr in sorted(mesh.attributes, key=lambda a: a.name):
        # dotted names are selection and other editor state
        if attr.name.startswith(".") and attr.name not in _TOPOLOGY:
            continue
        if _is_uv(attr) != uvs or attr.data_type not in _ATTR_READ:
            continue
        field, width, dtype = _ATTR_READ[attr.data_type]
        raw = _foreach(attr.data, field, width, dtype)
        # Blender adds and drops all-zero layers on its own
        if uvs or any(raw):
            chunks += [attr.name, raw]
    return chunks


def mesh_hash(mesh: Any) -> str:
    return _hash(
        len(mesh.vertices),
        _foreach(mesh.polygons, "loop_start", 1, np.int32),
        *_attr_hash(mesh, uvs=False),
    )


def _mesh_center(mesh: Any) -> list[float] | None:
    if not len(mesh.vertices):
        return None
    co = np.frombuffer(_foreach(mesh.vertices, "co", 3, np.float32), np.float32).reshape(-1, 3)
    return [round(float(v), 4) for v in (co.min(axis=0) + co.max(axis=0)) / 2]


def _uv_hash(mesh: Any) -> str | None:
    chunks = _attr_hash(mesh, uvs=True)
    return _hash(*chunks) if chunks else None


def _weights_hash(obj: Any) -> str | None:
    if not len(obj.vertex_groups):
        return None
    chunks: list[Any] = [g.name for g in obj.vertex_groups]
    if len(obj.data.vertices) <= MAX_WEIGHT_VERTS:
        chunks.append(
            repr([[(g.group, round(g.weight, 5)) for g in v.groups] for v in obj.data.vertices])
        )
    return _hash(*chunks)


def _shapekey_hash(data: Any) -> str | None:
    keys = getattr(data, "shape_keys", None)
    if keys is None:
        return None
    animated = keys.animation_data is not None
    chunks: list[Any] = []
    for kb in keys.key_blocks:
        chunks.append(f"{kb.name}:{kb.mute}:{0 if animated else round(kb.value, 5)}")
        chunks.append(_foreach(kb.data, "co", 3, np.float32))
    return _hash(*chunks)


def action_fcurves(action: Any) -> list[Any]:
    """All F-curves of an action, on both the old and the layered animation API."""
    if hasattr(action, "layers") and len(action.layers):
        return [
            fc
            for layer in action.layers
            for strip in layer.strips
            for bag in getattr(strip, "channelbags", ())
            for fc in bag.fcurves
        ]
    return list(getattr(action, "fcurves", ()))


def _action_dump(action: Any) -> list[Any]:
    return sorted(
        [
            fc.data_path,
            fc.array_index,
            [
                [round(float(k.co[0]), 4), round(float(k.co[1]), 5), k.interpolation]
                for k in fc.keyframe_points
            ],
        ]
        for fc in action_fcurves(action)
    )


def _anim_dump(owner: Any, names: Names) -> Any:
    ad = getattr(owner, "animation_data", None)
    if ad is None:
        return None
    out: dict[str, Any] = {}
    if ad.action is not None:
        out["action"] = names.of(ad.action)
        out["keys"] = _hash(json.dumps(_action_dump(ad.action)))
    if len(ad.nla_tracks):
        out["nla"] = [
            [t.name, t.mute, [[s.name, s.frame_start, s.frame_end] for s in t.strips]]
            for t in ad.nla_tracks
        ]
    if len(ad.drivers):
        out["drivers"] = sorted([d.data_path, d.array_index, d.driver.expression] for d in ad.drivers)
    return out or None


def _data_dump(obj: Any, names: Names) -> Any:
    """Settings of lights, cameras, curves, text and other non-mesh data."""
    data = obj.data
    if data is None or obj.type == "MESH":
        return None
    out = dump_props(data, names)
    out.pop("materials", None)
    if obj.type == "CAMERA":
        out["dof"] = dump_props(data.dof, names)
    if getattr(data, "splines", None) is not None:
        rows = []
        for sp in data.splines:
            pts = sp.bezier_points if sp.type == "BEZIER" else sp.points
            rows.append(
                [sp.type, sp.use_cyclic_u, [[round(float(c), 5) for c in p.co] for p in pts]]
            )
        out["splines"] = _hash(json.dumps(rows))
    if obj.type == "ARMATURE":
        out["bones"] = _hash(
            json.dumps(
                [
                    [b.name, b.parent.name if b.parent else None]
                    + [round(float(c), 5) for c in (*b.head_local, *b.tail_local)]
                    for b in data.bones
                ]
            )
        )
    if getattr(data, "use_nodes", False) and getattr(data, "node_tree", None) is not None:
        out["nodes"] = _hash(json.dumps(dump_nodes(data.node_tree, names), sort_keys=True))
    return out


def dump_modifier(mod: Any, names: Names) -> dict[str, Any]:
    out = {"type": mod.type, "set": dump_props(mod, names)}
    out["set"]["show_viewport"] = bool(mod.show_viewport)
    if mod.type == "NODES":
        out["in"] = {
            k: _plain(mod[k], names) for k in mod.keys() if not k.endswith("_attribute_name")
        }
    return out


def material_look(mat: Any, names: Names) -> str:
    row = [dump_props(mat, names), [round(float(c), 5) for c in mat.diffuse_color]]
    if getattr(mat, "use_nodes", True) and mat.node_tree is not None:
        row.append(dump_nodes(mat.node_tree, names))
    return _hash(json.dumps(row, sort_keys=True, default=str))


def _animates_transform(obj: Any) -> bool:
    ad = obj.animation_data
    if ad is None:
        return False
    paths = [d.data_path for d in ad.drivers]
    if ad.action is not None:
        paths += [fc.data_path for fc in action_fcurves(ad.action)]
    return bool(len(ad.nla_tracks)) or any(
        p.startswith(("location", "rotation", "scale", "delta_")) for p in paths
    )


def record_scene(scene: Any, names: Names | None = None) -> dict[str, dict[str, Any]]:
    """Record every scene object. The result is plain JSON data."""
    names = names or Names()
    looks: dict[int, str] = {}
    meshes: dict[int, tuple[Any, ...]] = {}
    out: dict[str, dict[str, Any]] = {}
    for obj in scene.objects:
        if obj.mode != "OBJECT" and obj.type == "MESH":
            obj.update_from_editmode()
        rec: dict[str, Any] = {
            "type": obj.type,
            "uid": int(getattr(obj, "session_uid", 0)),
            "parent": names.of(obj.parent),
            "hidden": [bool(obj.hide_viewport), bool(obj.hide_render)],
            "collections": sorted(
                "" if c == scene.collection else (names.of(c) or "") for c in obj.users_collection
            ),
            "modifiers": [[m.name, dump_modifier(m, names)] for m in obj.modifiers],
            "constraints": [[c.name, c.type, dump_props(c, names)] for c in obj.constraints],
            "anim": _anim_dump(obj, names),
        }
        # an animated transform changes with the playhead, so its keys are recorded instead
        if not _animates_transform(obj):
            rec["matrix"] = [round(float(v), 6) for row in obj.matrix_basis for v in row]
        mats = [s.material for s in obj.material_slots]
        rec["materials"] = [names.of(m) for m in mats]
        look = {}
        for m in mats:
            if m is not None:
                ptr = m.as_pointer()
                if ptr not in looks:
                    looks[ptr] = material_look(m, names)
                look[names.of(m)] = looks[ptr]
        rec["look"] = look
        if obj.type == "MESH" and obj.data is not None:
            ptr = obj.data.as_pointer()
            if ptr not in meshes:
                m = obj.data
                meshes[ptr] = (mesh_hash(m), _uv_hash(m), _shapekey_hash(m), _mesh_center(m))
            rec["mesh"], rec["uv"], rec["shapekeys"], rec["center"] = meshes[ptr]
            rec["verts"] = len(obj.data.vertices)
            rec["weights"] = _weights_hash(obj)
        else:
            rec["data"] = _data_dump(obj, names)
        out[names.of(obj) or obj.name] = rec
    return out


def _same_matrix(a: list[float], b: list[float]) -> bool:
    return all(abs(x - y) <= 2e-5 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def _num(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _settings_diff(old: dict[str, Any], new: dict[str, Any], label: str) -> list[str]:
    changes = [
        f"{label} {k} {_num(old.get(k))} to {_num(new.get(k))}"
        if not isinstance(new.get(k), (list, dict))
        else f"{label} {k} changed"
        for k in sorted(set(old) | set(new))
        if old.get(k) != new.get(k)
    ]
    return changes if len(changes) <= 3 else changes[:3] + [f"{len(changes) - 3} more settings"]


def _transform_text(old: list[float], new: list[float]) -> str:
    a = Matrix([old[i : i + 4] for i in range(0, 16, 4)])
    b = Matrix([new[i : i + 4] for i in range(0, 16, 4)])
    la, qa, sa = a.decompose()
    lb, qb, sb = b.decompose()
    out = []
    dist = (lb - la).length
    if dist > 2e-5:
        out.append(f"moved {dist:.3g} m")
    ang = math.degrees(qa.rotation_difference(qb).angle)
    ang = min(ang, 360.0 - ang)
    if ang > 0.05:
        out.append(f"rotated {ang:.3g} deg")
    if (sb - sa).length > 2e-5:
        out.append("scaled to " + "x".join(f"{v:.3g}" for v in sb))
    return ", ".join(out) or "transform changed"


def diff_record(old: dict[str, Any], new: dict[str, Any]) -> dict[str, str]:
    """Changed channels between two versions of one object, each with a short description."""
    out: dict[str, str] = {}
    if old["type"] != new["type"]:
        return {"type": f"{old['type'].lower()} replaced by {new['type'].lower()}"}
    if "matrix" in old and "matrix" in new and not _same_matrix(old["matrix"], new["matrix"]):
        out["matrix"] = _transform_text(old["matrix"], new["matrix"])
    if old["parent"] != new["parent"]:
        out["parent"] = f"parent {old['parent']} to {new['parent']}"
    if old["materials"] != new["materials"]:
        a, b = (", ".join(str(m) for m in r["materials"]) or "none" for r in (old, new))
        out["materials"] = f"material {a} to {b}"
    if old.get("mesh") != new.get("mesh"):
        a, b = old.get("verts"), new.get("verts")
        out["mesh"] = CHANNEL_LABELS["mesh"] + (f" ({a} to {b} verts)" if a != b else "")
    if old.get("uv") != new.get("uv"):
        out["uv"] = CHANNEL_LABELS["uv"]
    if old["hidden"] != new["hidden"]:
        out["hidden"] = "hidden" if any(new["hidden"]) else "made visible"
    if old["collections"] != new["collections"]:
        out["collections"] = "moved to collection " + (
            ", ".join(c or "Scene" for c in new["collections"]) or "none"
        )
    for key in ("shapekeys", "weights"):
        if old.get(key) != new.get(key):
            out[key] = CHANNEL_LABELS[key]
    if old.get("anim") != new.get("anim") or ("matrix" in old) != ("matrix" in new):
        out["anim"] = CHANNEL_LABELS["anim"]
    looks = [m for m, h in new["look"].items() if m in old["look"] and old["look"][m] != h]
    if looks:
        out["look"] = f"material {', '.join(looks)} edited"
    if old["modifiers"] != new["modifiers"]:
        a, b = dict(old["modifiers"]), dict(new["modifiers"])
        parts = [f"modifier {n} added" for n in b if n not in a]
        parts += [f"modifier {n} removed" for n in a if n not in b]
        for n in b:
            if n in a and a[n] != b[n]:
                parts += _settings_diff(
                    {**a[n]["set"], **a[n].get("in", {})},
                    {**b[n]["set"], **b[n].get("in", {})},
                    f"modifier {n}",
                )
        out["modifiers"] = ", ".join(parts) or "modifier order changed"
    if old["constraints"] != new["constraints"]:
        out["constraints"] = "constraints changed"
    if old.get("data") != new.get("data"):
        out["data"] = ", ".join(
            _settings_diff(old.get("data") or {}, new.get("data") or {}, new["type"].lower())
        )
    return out


def copy_modifiers(rows: list[dict[str, Any]], obj: Any) -> None:
    """Replace an object's modifiers with the given saved ones."""
    obj.modifiers.clear()
    for row in rows:
        mod = obj.modifiers.new(row["name"], row["type"])
        if mod is None:
            continue
        # a few settings only accept a value once others are set, so go twice
        for _ in range(2):
            for key, val in row["set"].items():
                try:
                    setattr(mod, key, val)
                except Exception:
                    pass
        for key, val in row["in"].items():
            try:
                mod[key] = val
            except Exception:
                pass


def save_modifiers(obj: Any) -> list[dict[str, Any]]:
    """Live settings of every modifier, enough for copy_modifiers to rebuild them."""
    rows = []
    for mod in obj.modifiers:
        vals = {}
        for prop in mod.bl_rna.properties:
            if prop.is_readonly or prop.identifier in ("name", "type", "is_active"):
                continue
            try:
                val = getattr(mod, prop.identifier)
            except Exception:
                continue
            vals[prop.identifier] = tuple(val) if getattr(prop, "is_array", False) else val
        inputs = {}
        if mod.type == "NODES":
            for k in mod.keys():
                v = mod[k]
                inputs[k] = v.to_list() if hasattr(v, "to_list") else v
        rows.append({"name": mod.name, "type": mod.type, "set": vals, "in": inputs})
    return rows


def record_hash(rec: dict[str, Any]) -> str:
    """Short digest of an object's shape and place."""
    place = [round(v, 4) + 0.0 for v in rec.get("matrix", [])]
    return _hash(json.dumps([place, rec.get("parent"), rec.get("mesh"), rec.get("data")]))
