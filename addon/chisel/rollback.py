"""Scene snapshot and full rollback for atomic Chisel eval batches."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import bpy
from mathutils import Matrix

from .records import (
    Names,
    _action_dump,
    _data_dump,
    copy_modifiers,
    dump_modifier,
    material_look,
    save_modifiers,
)

_TRANSFORM_ATTRS = (
    "rotation_mode", "location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle",
    "scale", "delta_location", "delta_rotation_euler", "delta_rotation_quaternion", "delta_scale",
)


@dataclass
class _ObjectBackup:
    obj_ref: bpy.types.Object
    name: str
    obj_type: str
    matrix_world: Matrix
    hide_viewport: bool
    hide_render: bool
    hide_get: bool
    parent_name: str | None
    matrix_parent_inverse: Matrix | None
    collection_names: list[str]
    backup_mesh: bpy.types.Mesh | None
    data_name: str | None
    non_mesh_data: Any
    pre_mods: list[Any]
    mod_rows: list[dict[str, Any]]
    transform: dict[str, Any]
    action: Any


@dataclass
class _DataBackup:
    """A copy of a material, light, action or other datablock that a batch may edit in place."""

    ref: Any
    copy: Any
    name: str
    kind: str
    state: Any


def _data_state(item: Any, kind: str) -> Any:
    names = Names()
    if isinstance(item, bpy.types.Material):
        return material_look(item, names)
    if isinstance(item, bpy.types.Action):
        return _action_dump(item)
    return _data_dump(SimpleNamespace(data=item, type=kind), names)


def _mods_state(obj: Any) -> list[Any]:
    names = Names()
    return [[m.name, dump_modifier(m, names)] for m in obj.modifiers]


def _safe_pointer(item: Any) -> int | None:
    try:
        _ = item.name
        return int(item.as_pointer())
    except ReferenceError:
        return None


class SceneSnapshot:
    """Deep scene snapshot enabling atomic rollback on eval failure."""

    def __init__(
        self,
        snapshots: list[_ObjectBackup],
        pre_object_names: set[str],
        pre_all_objs: list[bpy.types.Object],
        pre_meshes: list[bpy.types.Mesh],
        pre_mesh_records: list[tuple[int, str]],
        pre_orphan_meshes: list[bpy.types.Mesh],
        backup_meshes: list[bpy.types.Mesh],
        data_backups: list[_DataBackup] | None = None,
    ):
        self._snapshots = snapshots
        self.pre_object_names = pre_object_names
        self._pre_all_objs = pre_all_objs
        self._pre_meshes = pre_meshes
        self.pre_mesh_records = pre_mesh_records
        self._pre_orphan_meshes = pre_orphan_meshes
        self._backup_meshes = backup_meshes
        self._data_backups = data_backups or []

    @classmethod
    def capture(cls, scene: bpy.types.Scene) -> "SceneSnapshot":
        """Capture every object in scene and record pre-existing mesh datablocks."""
        pre_all_objs = list(bpy.data.objects)
        pre_meshes = list(bpy.data.meshes)
        pre_object_names = {obj.name for obj in scene.objects}
        pre_mesh_records = [(int(m.as_pointer()), m.name) for m in pre_meshes]
        pre_orphan_meshes = [m for m in pre_meshes if m.users == 0]

        snapshots: list[_ObjectBackup] = []
        backup_meshes: list[bpy.types.Mesh] = []

        data_backups: list[_DataBackup] = []
        seen: set[int] = set()

        def back_up(item: Any, kind: str) -> None:
            if item is None or item.library is not None or item.as_pointer() in seen:
                return
            seen.add(item.as_pointer())
            state = _data_state(item, kind)
            name = item.name
            dup = item.copy()
            dup.name = f".chisel_bak_{name}"
            dup.use_fake_user = True
            data_backups.append(_DataBackup(item, dup, name, kind, state))

        for obj in list(scene.objects):
            for slot in obj.material_slots:
                back_up(slot.material, "MATERIAL")
            action = obj.animation_data.action if obj.animation_data is not None else None
            back_up(action, "ACTION")
            if obj.type != "MESH":
                back_up(obj.data, obj.type)

        for obj in list(scene.objects):
            backup_mesh: bpy.types.Mesh | None = None
            data_name: str | None = None
            non_mesh_data: Any = None
            if obj.type == "MESH" and obj.data is not None:
                data_name = obj.data.name
                backup_mesh = obj.data.copy()
                backup_mesh.use_fake_user = True
                backup_meshes.append(backup_mesh)
            else:
                non_mesh_data = obj.data

            snapshots.append(
                _ObjectBackup(
                    obj_ref=obj,
                    name=obj.name,
                    obj_type=obj.type,
                    matrix_world=obj.matrix_world.copy(),
                    hide_viewport=bool(obj.hide_viewport),
                    hide_render=bool(obj.hide_render),
                    hide_get=bool(obj.hide_get()),
                    parent_name=obj.parent.name if obj.parent is not None else None,
                    matrix_parent_inverse=(
                        obj.matrix_parent_inverse.copy() if obj.parent is not None else None
                    ),
                    collection_names=[col.name for col in obj.users_collection],
                    backup_mesh=backup_mesh,
                    data_name=data_name,
                    non_mesh_data=non_mesh_data,
                    pre_mods=_mods_state(obj),
                    mod_rows=save_modifiers(obj),
                    transform={
                        a: getattr(obj, a) if a == "rotation_mode" else tuple(getattr(obj, a))
                        for a in _TRANSFORM_ATTRS
                    },
                    action=obj.animation_data.action if obj.animation_data is not None else None,
                )
            )

        return cls(
            snapshots=snapshots,
            pre_object_names=pre_object_names,
            pre_all_objs=pre_all_objs,
            pre_meshes=pre_meshes,
            pre_mesh_records=pre_mesh_records,
            pre_orphan_meshes=pre_orphan_meshes,
            backup_meshes=backup_meshes,
            data_backups=data_backups,
        )

    def restore(self, scene: bpy.types.Scene) -> None:
        """Remove batch-created objects, restore pre-existing state, and purge new orphan meshes."""
        alive_pre_ptrs = {
            ptr for ref in self._pre_all_objs if (ptr := _safe_pointer(ref)) is not None
        }
        for obj in list(bpy.data.objects):
            if obj.as_pointer() not in alive_pre_ptrs:
                bpy.data.objects.remove(obj, do_unlink=True)

        self._restore_data()
        restored: dict[str, bpy.types.Object] = {}
        for snap in self._snapshots:
            if snap.backup_mesh is not None:
                snap.backup_mesh.use_fake_user = False

            is_alive = _safe_pointer(snap.obj_ref) is not None
            if is_alive:
                obj = snap.obj_ref
                obj.name = snap.name
                if snap.obj_type == "MESH" and snap.backup_mesh is not None:
                    obj.data = snap.backup_mesh
            else:
                data = snap.backup_mesh if snap.obj_type == "MESH" else snap.non_mesh_data
                obj = bpy.data.objects.new(snap.name, data)

            linked_any = False
            for cname in snap.collection_names:
                col = (
                    scene.collection
                    if cname == scene.collection.name
                    else bpy.data.collections.get(cname)
                )
                if col is not None:
                    if obj.name not in col.objects:
                        col.objects.link(obj)
                    linked_any = True
            if not linked_any and obj.name not in scene.collection.objects:
                scene.collection.objects.link(obj)

            obj.hide_viewport = snap.hide_viewport
            obj.hide_render = snap.hide_render
            try:
                obj.hide_set(snap.hide_get)
            except RuntimeError:
                pass
            restored[snap.name] = obj

        for snap in self._snapshots:
            obj = restored[snap.name]
            if snap.parent_name is not None:
                parent_obj = restored.get(snap.parent_name) or scene.objects.get(
                    snap.parent_name
                )
                obj.parent = parent_obj
                if parent_obj is not None and snap.matrix_parent_inverse is not None:
                    obj.matrix_parent_inverse = snap.matrix_parent_inverse.copy()
            else:
                obj.parent = None
            # set the channels themselves, going through matrix_world would round them
            for attr, val in snap.transform.items():
                setattr(obj, attr, val)

        for snap in self._snapshots:
            obj = restored[snap.name]
            if _mods_state(obj) != snap.pre_mods:
                copy_modifiers(snap.mod_rows, obj)
            cur = obj.animation_data.action if obj.animation_data is not None else None
            if cur != snap.action and (snap.action is None or _safe_pointer(snap.action)):
                if snap.action is None:
                    obj.animation_data_clear()
                else:
                    (obj.animation_data or obj.animation_data_create()).action = snap.action

        pre_orphan_ptrs = {
            ptr
            for mesh in self._pre_orphan_meshes
            if (ptr := _safe_pointer(mesh)) is not None
        }
        for mesh in list(bpy.data.meshes):
            if mesh.users == 0 and mesh.as_pointer() not in pre_orphan_ptrs:
                bpy.data.meshes.remove(mesh)

        for snap in self._snapshots:
            obj = restored[snap.name]
            if snap.obj_type == "MESH" and obj.data is not None and snap.data_name:
                obj.data.name = snap.data_name

        self._clear()

    def _restore_data(self) -> None:
        """Put back materials, lights, cameras and actions that the batch edited."""
        for bak in self._data_backups:
            alive = _safe_pointer(bak.ref) is not None
            if alive:
                bak.ref.name = bak.name
                if _data_state(bak.ref, bak.kind) == bak.state:
                    continue
            for snap in self._snapshots:
                if snap.action == bak.ref:
                    snap.action = bak.copy
                if snap.non_mesh_data == bak.ref:
                    snap.non_mesh_data = bak.copy
            if alive:
                bak.ref.user_remap(bak.copy)
                bpy.data.batch_remove([bak.ref])
            bak.copy.name = bak.name
            bak.copy.use_fake_user = False
            bak.copy = None
        self._drop_copies()

    def _drop_copies(self) -> None:
        gone = [b.copy for b in self._data_backups if b.copy is not None and _safe_pointer(b.copy)]
        if gone:
            bpy.data.batch_remove(gone)
        self._data_backups.clear()

    def discard(self) -> None:
        """Free temporary backup mesh datablocks after a successful batch."""
        for mesh in self._backup_meshes:
            try:
                mesh.use_fake_user = False
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
            except ReferenceError:
                pass
        self._drop_copies()
        self._clear()

    def _clear(self) -> None:
        self._snapshots.clear()
        self._pre_all_objs.clear()
        self._pre_meshes.clear()
        self._pre_orphan_meshes.clear()
        self._backup_meshes.clear()
