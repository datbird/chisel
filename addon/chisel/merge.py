"""Carry a user's edits over when Chisel is about to overwrite a .blend file."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import bpy

from .edits import EditTracker, comparable, describe, read_baseline
from .records import Names, copy_modifiers, diff_record, record_scene, save_modifiers

_POOLS = ("objects", "materials", "images", "node_groups", "meshes", "collections", "actions")
_DATA_CHANNELS = ("mesh", "uv", "shapekeys", "weights", "data")

# files this Blender session loaded or saved, so the open scene already holds their content
_own_files: dict[str, tuple[int, int]] = {}


def _signature(path: str | Path) -> tuple[int, int] | None:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _key(path: str | Path) -> str:
    return str(Path(path).resolve())


def note_saved(path: str | Path) -> None:
    sig = _signature(path)
    if sig is not None:
        _own_files[_key(path)] = sig


@bpy.app.handlers.persistent
def _on_save(*_args: Any) -> None:
    if bpy.data.filepath:
        note_saved(bpy.data.filepath)


@bpy.app.handlers.persistent
def _on_load(*_args: Any) -> None:
    _own_files.clear()
    _on_save()


def install_handlers() -> None:
    for pool, fn in ((bpy.app.handlers.save_post, _on_save), (bpy.app.handlers.load_post, _on_load)):
        if fn not in pool:
            pool.append(fn)


def remove_handlers() -> None:
    for pool, fn in ((bpy.app.handlers.save_post, _on_save), (bpy.app.handlers.load_post, _on_load)):
        if fn in pool:
            pool.remove(fn)


def _backup(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = path.with_name(f"{path.stem}.user-{stamp}.blend")
    n = 2
    while out.exists():
        out = path.with_name(f"{path.stem}.user-{stamp}-{n}.blend")
        n += 1
    shutil.copy2(path, out)
    return out


def _load_scene(path: Path, prefer: str) -> tuple[Any, Names]:
    """Append the file's scene and remember the names its datablocks had there."""
    names = Names()
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        if not src.scenes:
            raise ValueError("the file has no scene")
        wanted = {pool: list(getattr(src, pool)) for pool in _POOLS}
        for pool, items in wanted.items():
            setattr(dst, pool, list(items))
        dst.scenes = [prefer if prefer in src.scenes else src.scenes[0]]
    for pool, items in wanted.items():
        for item, name in zip(getattr(dst, pool), items):
            if item is not None:
                names.add(item, name)
    return dst.scenes[0], names


class _Carrier:
    """Copies edited channels from the user's objects onto the current scene."""

    def __init__(self, scene: Any, user_scene: Any, names: Names):
        self.scene = scene
        self.user = {names.of(o): o for o in user_scene.objects}
        self.names = names
        self.kept_data: set[int] = set()

    def _collection(self, name: str) -> Any:
        if not name:
            return self.scene.collection
        for col in self.scene.collection.children_recursive:
            if col.name == name:
                return col
        col = bpy.data.collections.new(name)
        self.scene.collection.children.link(col)
        return col

    def _set_collections(self, obj: Any, wanted: list[str]) -> None:
        cols = [self._collection(n) for n in wanted] or [self.scene.collection]
        for col in cols:
            if obj.name not in col.objects:
                col.objects.link(obj)
        for col in list(obj.users_collection):
            if col not in cols:
                col.objects.unlink(obj)

    def _material(self, mat: Any, edited: set[str]) -> Any:
        """Chisel's material of the same name, unless the user edited theirs."""
        if mat is None:
            return None
        name = self.names.of(mat)
        mine = self._mine(bpy.data.materials, name, mat)
        if mine is None:
            mat.name = name
            return mat
        if name in edited:
            mine.user_remap(mat)
            bpy.data.materials.remove(mine)
            mat.name = name
            self.names.add(mat, name)
            return mat
        return mine

    def _mine(self, pool: Any, name: str | None, theirs: Any) -> Any:
        item = pool.get(name) if name else None
        return None if item is None or item == theirs or self._is_user(item) else item

    def _is_user(self, item: Any) -> bool:
        return item.as_pointer() in self.names._by_ptr

    def _use_materials(self, obj: Any, edited: set[str]) -> None:
        for slot in obj.material_slots:
            if slot.material is not None:
                slot.material = self._material(slot.material, edited)

    def _point_at_scene(self, obj: Any) -> None:
        """Aim modifiers and constraints at the scene's objects, not the user's copies."""
        for item in (*obj.modifiers, *obj.constraints):
            for prop in item.bl_rna.properties:
                if prop.type != "POINTER" or prop.is_readonly:
                    continue
                val = getattr(item, prop.identifier, None)
                if isinstance(val, bpy.types.Object) and self._is_user(val):
                    mine = self.scene.objects.get(self.names.of(val) or "")
                    if mine is not None and mine != val:
                        setattr(item, prop.identifier, mine)

    def add(self, name: str, rec: dict[str, Any], edited: set[str]) -> Any:
        """Bring over a whole object."""
        obj = self.user[name]
        old = self.scene.objects.get(name)
        if old is not None and old != obj:
            old.user_remap(obj)
            bpy.data.objects.remove(old, do_unlink=True)
        self._set_collections(obj, rec["collections"])
        obj.name = name
        if obj.data is not None:
            self.kept_data.add(obj.data.as_pointer())
        self._use_materials(obj, edited)
        return obj

    def apply(self, name: str, channels: set[str], rec: dict[str, Any], edited: set[str]) -> None:
        obj, theirs = self.scene.objects[name], self.user[name]
        if channels & set(_DATA_CHANNELS):
            slots = [s.material for s in obj.material_slots]
            obj.data = theirs.data
            self.kept_data.add(theirs.data.as_pointer())
            if "materials" not in channels and len(slots) == len(obj.material_slots):
                for slot, mat in zip(obj.material_slots, slots):
                    slot.material = mat
        if "materials" in channels and obj.type == "MESH":
            mats = [s.material for s in theirs.material_slots]
            obj.data.materials.clear()
            for mat in mats:
                obj.data.materials.append(mat)
        if channels & {"materials", "look", *_DATA_CHANNELS}:
            self._use_materials(obj, edited)
        if "look" in channels:
            for slot in theirs.material_slots:
                if self.names.of(slot.material) in edited:
                    self._material(slot.material, edited)
        if "modifiers" in channels:
            copy_modifiers(save_modifiers(theirs), obj)
        if "constraints" in channels:
            obj.constraints.clear()
            for con in theirs.constraints:
                obj.constraints.copy(con)
        if "hidden" in channels:
            obj.hide_viewport, obj.hide_render = theirs.hide_viewport, theirs.hide_render
        if "collections" in channels:
            self._set_collections(obj, rec["collections"])
        if "anim" in channels:
            ad = theirs.animation_data
            obj.animation_data_clear()
            if ad is not None and ad.action is not None:
                mine = obj.animation_data_create()
                mine.action = ad.action
                if hasattr(ad, "action_slot") and ad.action_slot is not None:
                    mine.action_slot = ad.action_slot
        if channels & {"matrix", "anim"}:
            for attr in (
                "rotation_mode", "location", "rotation_euler", "rotation_quaternion",
                "rotation_axis_angle", "scale",
            ):
                setattr(obj, attr, getattr(theirs, attr))

    def set_parent(self, name: str, rec: dict[str, Any]) -> None:
        obj, theirs = self.scene.objects[name], self.user[name]
        inverse = theirs.matrix_parent_inverse.copy()
        parent = self.scene.objects.get(rec["parent"]) if rec["parent"] else None
        obj.parent = parent
        if parent is not None:
            obj.matrix_parent_inverse = inverse


def _far_apart(a: list[float] | None, b: list[float] | None) -> bool:
    return bool(a and b) and any(abs(x - y) > 0.01 for x, y in zip(a, b))


def _known_ids() -> dict[str, set[int]]:
    pools = (*_POOLS, "scenes", "lights", "cameras", "curves", "armatures", "worlds", "texts")
    return {p: {i.as_pointer() for i in getattr(bpy.data, p)} for p in pools}


def _drop_new_unused(before: dict[str, set[int]], path: Path) -> None:
    """Remove what the user's file brought in and nothing uses."""
    # Blender will not save over a file it still lists as a library
    for lib in list(bpy.data.libraries):
        if _key(bpy.path.abspath(lib.filepath)) == _key(path):
            bpy.data.libraries.remove(lib)
    for _ in range(4):
        gone = [
            item
            for pool, ptrs in before.items()
            for item in getattr(bpy.data, pool)
            if item.as_pointer() not in ptrs
            and item.users - int(item.use_fake_user) <= 0
        ]
        if not gone:
            return
        bpy.data.batch_remove(gone)


def merge_user_edits(scene: Any, path: Path, tracker: EditTracker) -> dict[str, Any] | None:
    """Before `path` is overwritten: keep a copy of it and carry the user's edits into `scene`.

    Returns None when nothing on disk needs protecting.
    """
    if not path.is_file() or _own_files.get(_key(path)) == _signature(path):
        return None
    known = _known_ids()
    try:
        user_scene, names = _load_scene(path, scene.name)
    except Exception as exc:
        kept = _backup(path)
        _drop_new_unused(known, path)
        return {"kept_copy": kept.name, "warnings": [f"could not read the old file ({exc})"]}

    try:
        baseline = read_baseline(user_scene)
        if baseline is None:
            return {
                "kept_copy": _backup(path).name,
                "warnings": ["the old file was not made by Chisel, so no edits were carried over"],
            }
        theirs = record_scene(user_scene, names)
        base = comparable(baseline, theirs)
        edits = {
            n: line
            for n in sorted(set(base) | set(theirs))
            if (line := describe(n, base.get(n), theirs.get(n)))
        }
        if not edits:
            return None
        # copy first, so a failed merge can never lose the user's work
        out: dict[str, Any] = {"kept_copy": _backup(path).name, "carried": [], "warnings": []}
        mine = record_scene(scene)
        carrier = _Carrier(scene, user_scene, names)
        edited_mats = {
            m
            for n in edits
            if n in base and n in theirs
            for m, h in theirs[n]["look"].items()
            if base[n]["look"].get(m) not in (None, h)
        }
        reparent: list[str] = []
        moved: list[Any] = []
        new_base: dict[str, Any] = {}

        for name, line in edits.items():
            old, new, cur = base.get(name), theirs.get(name), mine.get(name)
            if new is None:
                if cur is not None:
                    if diff_record(old, cur):
                        out["warnings"].append(f"{name}: Chisel changed it, the user deleted it, deleted")
                    bpy.data.objects.remove(scene.objects[name], do_unlink=True)
                    new_base[name] = cur
                    out["carried"].append(line)
                continue
            if cur is not None and not diff_record(cur, new):
                continue
            if old is None or cur is None or cur["type"] != new["type"] or old["type"] != new["type"]:
                if cur is not None:
                    out["warnings"].append(f"{name}: both versions have one, kept the user's")
                elif old is not None:
                    out["warnings"].append(f"{name}: Chisel dropped it, the user had edited it, kept")
                moved.append(carrier.add(name, new, edited_mats))
                reparent.append(name)
                new_base[name] = cur
                out["carried"].append(line)
                continue
            channels = set(diff_record(old, new))
            clash = channels & set(diff_record(old, cur)) & set(diff_record(cur, new))
            channels &= set(diff_record(cur, new))
            if not channels:
                continue
            if clash:
                out["warnings"].append(
                    f"{name}: both changed {', '.join(sorted(clash))}, kept the user's"
                )
            # placement ops write into the mesh, so both moves would add up unseen
            if "matrix" in channels and _far_apart(old.get("center"), cur.get("center")):
                out["warnings"].append(
                    f"{name}: Chisel moved it and the user moved it, both moves apply, check its place"
                )
            carrier.apply(name, channels, new, edited_mats)
            if "parent" in channels:
                reparent.append(name)
            new_base[name] = cur
            out["carried"].append(line)

        for name in reparent:
            carrier.set_parent(name, theirs[name])
        for name in new_base:
            if name in scene.objects:
                carrier._point_at_scene(scene.objects[name])
        # carried edits stay the user's until the agent acknowledges them
        tracker.adopt(scene, new_base)
        return out
    finally:
        keep = {o.as_pointer() for o in scene.objects}
        doomed = [o for o in user_scene.objects if o.as_pointer() not in keep]
        doomed += [
            o for o in bpy.data.objects
            if o.as_pointer() not in known["objects"] and o.as_pointer() not in keep and o not in doomed
        ]
        bpy.data.scenes.remove(user_scene)
        bpy.data.batch_remove(doomed)
        _drop_new_unused(known, path)
