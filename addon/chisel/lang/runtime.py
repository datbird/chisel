"""Chisel Blender runtime object model, consumption/caching, and boolean evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector

from ..prefs import ChiselConfig


class ChiselError(Exception):
    """Base exception for Chisel language execution errors."""


class GeometryError(ChiselError):
    """Raised when modeling or boolean operations produce invalid or non-manifold geometry."""


class SelectorError(ChiselError):
    """Raised when a selector matches zero geometry elements."""


class EvalError(ChiselError):
    """Runtime error tagged with 1-based Chisel source line number."""

    def __init__(self, line: int, message: str):
        self.line = line
        self.message = message
        super().__init__(f"fail line {line}: {message}")


class Vec3(tuple):
    """3D vector tuple supporting unary +/- and scalar arithmetic in Chisel expressions."""

    def __new__(cls, x: float, y: float = 0.0, z: float = 0.0) -> "Vec3":
        return super().__new__(cls, (float(x), float(y), float(z)))

    @property
    def x(self) -> float:
        return self[0]

    @property
    def y(self) -> float:
        return self[1]

    @property
    def z(self) -> float:
        return self[2]

    def __pos__(self) -> "Vec3":
        return self

    def __neg__(self) -> "Vec3":
        return Vec3(-self[0], -self[1], -self[2])

    def __add__(self, other: Any) -> Any:
        if isinstance(other, (tuple, list)) and len(other) == 3:
            return Vec3(self[0] + other[0], self[1] + other[1], self[2] + other[2])
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        if isinstance(other, (tuple, list)) and len(other) == 3:
            return Vec3(other[0] + self[0], other[1] + self[1], other[2] + self[2])
        return NotImplemented

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, (tuple, list)) and len(other) == 3:
            return Vec3(self[0] - other[0], self[1] - other[1], self[2] - other[2])
        return NotImplemented

    def __rsub__(self, other: Any) -> Any:
        if isinstance(other, (tuple, list)) and len(other) == 3:
            return Vec3(other[0] - self[0], other[1] - self[1], other[2] - self[2])
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        if isinstance(other, (int, float)) and not isinstance(other, bool):
            return Vec3(self[0] * other, self[1] * other, self[2] * other)
        return NotImplemented

    def __rmul__(self, other: Any) -> Any:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        if isinstance(other, (int, float)) and not isinstance(other, bool):
            if other == 0:
                raise ZeroDivisionError("division by zero")
            return Vec3(self[0] / other, self[1] / other, self[2] / other)
        return NotImplemented


def _is_identity_matrix(mat: Matrix, tol: float = 1e-6) -> bool:
    ident = Matrix.Identity(4)
    for r in range(4):
        for c in range(4):
            if abs(mat[r][c] - ident[r][c]) > tol:
                return False
    return True


def own_mesh(obj: bpy.types.Object) -> None:
    """Give an object its own mesh before an edit, so that copies which share it stay as they are."""
    if obj.data.users > 1:
        obj.data = obj.data.copy()


def bake_world_transform(obj: bpy.types.Object) -> None:
    """Bake object world transform into mesh vertices and reset matrix_world to identity."""
    if obj.type != "MESH" or obj.data is None:
        return
    mw = obj.matrix_world.copy()
    if _is_identity_matrix(mw):
        return
    own_mesh(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.transform(bm, matrix=mw, verts=bm.verts)
        if mw.determinant() < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()


def check_bmesh_manifold(bm: bmesh.types.BMesh) -> tuple[bool, str]:
    """Return (True, '') if non-empty, finite, closed, and manifold; else (False, reason)."""
    if len(bm.faces) == 0:
        return False, "empty mesh (0 faces)"
    for v in bm.verts:
        if not all(math.isfinite(c) for c in v.co):
            return False, "non-finite vertex coordinates"
    bad_edges = sum(1 for e in bm.edges if not e.is_manifold)
    if bad_edges:
        return False, f"{bad_edges} non-manifold or boundary edge(s)"
    bad_verts = sum(1 for v in bm.verts if not v.is_manifold)
    if bad_verts:
        return False, f"{bad_verts} non-manifold vertex/vertices"
    return True, ""


def _mesh_bbox_world(obj: bpy.types.Object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if obj.type == "MESH" and obj.data is not None and len(obj.data.vertices) > 0:
        mw = obj.matrix_world
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for v in obj.data.vertices:
            co = mw @ v.co
            xs.append(co.x)
            ys.append(co.y)
            zs.append(co.z)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    if corners:
        return (
            (min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)),
            (max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)),
        )
    loc = obj.matrix_world.translation
    return ((loc.x, loc.y, loc.z), (loc.x, loc.y, loc.z))


def _mesh_bbox_local(mesh: bpy.types.Mesh) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if len(mesh.vertices) == 0:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


class FaceRef:
    """Reference to the top or bottom plane of a Shape bounding box."""

    def __init__(self, shape: "Shape", side: str):
        self._shape = shape
        self._side = side

    @property
    def z(self) -> float:
        bmin, bmax = self._shape.bbox
        return bmax[2] if self._side == "top" else bmin[2]

    @property
    def center(self) -> tuple[float, float, float]:
        cx, cy, _ = self._shape.center
        return (cx, cy, self.z)

    @property
    def corners(self) -> list[tuple[float, float, float]]:
        (x0, y0, z0), (x1, y1, z1) = self._shape.bbox
        z = z1 if self._side == "top" else z0
        return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


class Shape:
    """Chisel wrapper around a Blender scene object with batch consumption caching."""

    def __init__(
        self,
        obj: bpy.types.Object,
        btype: str = "solid",
        ctx: "BatchContext | None" = None,
    ):
        self._obj: bpy.types.Object | None = obj
        self._cached_mesh: bpy.types.Mesh | None = None
        self._cached_name: str = obj.name
        self.btype = btype
        self._ctx = ctx
        if ctx is not None:
            ctx.shapes.append(self)

    @property
    def name(self) -> str:
        if self._obj is not None:
            try:
                return self._obj.name
            except ReferenceError:
                self._obj = None
        return self._cached_name

    @property
    def is_linked(self) -> bool:
        if self._obj is None:
            return False
        try:
            return self._obj.name in bpy.data.objects and len(self._obj.users_collection) > 0
        except ReferenceError:
            self._obj = None
            return False

    def ensure_linked(self) -> bpy.types.Object:
        """Return a linked Blender object with identity matrix_world, cloning cached mesh if consumed."""
        if self.is_linked:
            assert self._obj is not None
            if self._obj.type == "MESH":
                bake_world_transform(self._obj)
            return self._obj
        if self._cached_mesh is None:
            raise GeometryError(
                f"object '{self._cached_name}' was deleted. b = a | at(..) moves a and does not copy it, "
                "so both names are one object. For a copy use b = a | instance() | at(..)"
            )
        new_mesh = self._cached_mesh.copy()
        new_obj = bpy.data.objects.new(self._cached_name, new_mesh)
        target_col = (
            self._ctx.target_collection()
            if self._ctx is not None
            else bpy.context.scene.collection
        )
        target_col.objects.link(new_obj)
        self._obj = new_obj
        if self._ctx is not None:
            self._ctx.temp_meshes.add(new_mesh)
        return new_obj

    def consume(self) -> bpy.types.Mesh:
        """Cache mesh copy in batch scope and unlink/remove the active scene object."""
        if self._obj is not None:
            try:
                obj = self._obj
                self._cached_name = obj.name
                if obj.type == "MESH" and obj.data is not None:
                    bake_world_transform(obj)
                    old_mesh = obj.data
                    cached = old_mesh.copy()
                    if self._ctx is not None:
                        self._ctx.temp_meshes.add(old_mesh)
                        self._ctx.temp_meshes.add(cached)
                    self._cached_mesh = cached
                bpy.data.objects.remove(obj, do_unlink=True)
            except ReferenceError:
                pass
            self._obj = None
        if self._cached_mesh is None:
            raise GeometryError(f"object '{self._cached_name}' has no mesh to reuse")
        return self._cached_mesh

    def rename(self, target_name: str) -> None:
        """Rename the active linked object to target_name, replacing any existing scene object."""
        obj = self.ensure_linked()
        existing = bpy.data.objects.get(target_name)
        if existing is not None and existing is not obj:
            if self._ctx is not None:
                for other in self._ctx.shapes:
                    if other is not self and other._obj is existing:
                        other.consume()
                        break
            if existing.name in bpy.data.objects:
                old_data = existing.data if existing.type == "MESH" else None
                bpy.data.objects.remove(existing, do_unlink=True)
                if old_data is not None and self._ctx is not None:
                    self._ctx.temp_meshes.add(old_data)
        obj.name = target_name
        if obj.type == "MESH" and obj.data is not None and obj.data.users == 1:
            obj.data.name = target_name
        self._cached_name = obj.name

    @property
    def bbox(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if self.is_linked:
            assert self._obj is not None
            return _mesh_bbox_world(self._obj)
        if self._cached_mesh is not None:
            return _mesh_bbox_local(self._cached_mesh)
        raise GeometryError(f"object '{self._cached_name}' has no geometry")

    @property
    def center(self) -> tuple[float, float, float]:
        bmin, bmax = self.bbox
        return (
            (bmin[0] + bmax[0]) * 0.5,
            (bmin[1] + bmax[1]) * 0.5,
            (bmin[2] + bmax[2]) * 0.5,
        )

    @property
    def dims(self) -> tuple[float, float, float]:
        bmin, bmax = self.bbox
        return (
            bmax[0] - bmin[0],
            bmax[1] - bmin[1],
            bmax[2] - bmin[2],
        )

    @property
    def x0(self) -> float:
        return self.bbox[0][0]

    @property
    def x1(self) -> float:
        return self.bbox[1][0]

    @property
    def y0(self) -> float:
        return self.bbox[0][1]

    @property
    def y1(self) -> float:
        return self.bbox[1][1]

    @property
    def z0(self) -> float:
        return self.bbox[0][2]

    @property
    def z1(self) -> float:
        return self.bbox[1][2]

    @property
    def top(self) -> FaceRef:
        return FaceRef(self, "top")

    @property
    def bottom(self) -> FaceRef:
        return FaceRef(self, "bottom")

    @property
    def corners(self) -> list[tuple[float, float, float]]:
        return self.bottom.corners + self.top.corners


class BatchContext:
    """Execution state and temporary datablock tracker for one Chisel eval call."""

    def __init__(
        self,
        allow_python: bool = False,
        known_btypes: dict[str, str] | None = None,
        config: ChiselConfig | None = None,
        checkpoints: Any = None,
        approval: Any = None,
        output_dir: Path | None = None,
        dry_run: bool = False,
        workflow: Any = None,
        edits: Any = None,
    ):
        if config is not None:
            self.config = config.copy()
            if allow_python:
                self.config.allow_python = True
        else:
            self.config = ChiselConfig(allow_python=allow_python)
        self.known_btypes: dict[str, str] = dict(known_btypes) if known_btypes else {}
        self.warnings: list[str] = []
        self.notes: list[str] = []
        self.env: dict[str, Any] = {}
        self.scratch_names: set[str] = set()
        self.temp_meshes: set[bpy.types.Mesh] = set()
        self.shapes: list[Shape] = []
        self.changed: list[str] = []
        self.checkpoints = checkpoints
        self.approval = approval
        self.output_dir = output_dir
        self.dry_run = bool(dry_run)
        self.workflow = workflow
        self.edits = edits
        self.acked: set[str] = set()
        self._counter = 0

    @property
    def allow_python(self) -> bool:
        return bool(self.config.allow_python)

    def target_collection(self) -> bpy.types.Collection:
        scene = bpy.context.scene
        if not self.config.scratch_collection_mode:
            return scene.collection
        col = bpy.data.collections.get("_Chisel_Draft")
        if col is None:
            col = bpy.data.collections.new("_Chisel_Draft")
        if col.name not in scene.collection.children:
            scene.collection.children.link(col)
        return col

    def request_approval(
        self,
        action: str,
        detail: str,
        *,
        destructive: bool = False,
        cost_usd: float = 0.0,
    ) -> None:
        if self.approval is not None:
            self.approval.check(
                self.config,
                action,
                detail,
                destructive=destructive,
                cost_usd=cost_usd,
            )

    def record_note(self, text: str) -> None:
        if text:
            self.notes.append(str(text))

    def next_name(self, prefix: str) -> str:
        self._counter += 1
        return f"_chisel_{prefix}_{self._counter}"

    def record_changed(self, name: str) -> None:
        if name not in self.changed:
            self.changed.append(name)

    def cleanup_scratch(self) -> None:
        """Remove any linked objects bound to underscore-prefixed scratch variables."""
        for name in list(self.scratch_names):
            val = self.env.get(name)
            if isinstance(val, Shape) and val._obj is not None:
                try:
                    obj = val._obj
                    old_mesh = obj.data if obj.type == "MESH" else None
                    if obj.name in bpy.data.objects:
                        bpy.data.objects.remove(obj, do_unlink=True)
                    if old_mesh is not None:
                        self.temp_meshes.add(old_mesh)
                except ReferenceError:
                    pass
                val._obj = None
            self.changed = [c for c in self.changed if c != name]

    def cleanup(self) -> None:
        """Release batch mesh caches and purge unlinked temporary mesh datablocks."""
        self.cleanup_scratch()
        for shape in self.shapes:
            shape._cached_mesh = None
        for mesh in list(self.temp_meshes):
            try:
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
            except ReferenceError:
                pass
        self.temp_meshes.clear()


def create_mesh_object(
    ctx: BatchContext,
    name: str,
    bm: bmesh.types.BMesh,
    btype: str = "solid",
) -> Shape:
    """Create a linked Blender MESH object at identity matrix_world from a BMesh."""
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = Matrix.Identity(4)
    ctx.target_collection().objects.link(obj)
    ctx.temp_meshes.add(mesh)
    return Shape(obj, btype=btype, ctx=ctx)


def replace_mesh_from_bmesh(ctx: BatchContext, shape: Shape, bm: bmesh.types.BMesh) -> bpy.types.Object:
    """Write a BMesh back into a linked Shape's mesh datablock."""
    obj = shape.ensure_linked()
    if obj.type != "MESH" or obj.data is None:
        raise GeometryError(f"object '{obj.name}' is not a MESH")
    own_mesh(obj)
    bm.normal_update()
    bm.to_mesh(obj.data)
    obj.data.update()
    obj.matrix_world = Matrix.Identity(4)
    return obj


def _copy_eval_mesh(
    ctx: BatchContext,
    obj: bpy.types.Object,
    name: str,
) -> tuple[bpy.types.Mesh, bmesh.types.BMesh]:
    """Evaluate modifiers via depsgraph into a fresh Mesh + BMesh without bpy.ops."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    if eval_mesh is None:
        raise GeometryError(f"modifier evaluation produced no mesh on '{obj.name}'")
    bm = bmesh.new()
    try:
        bm.from_mesh(eval_mesh)
        new_mesh = bpy.data.meshes.new(name)
        for mat in eval_mesh.materials:
            if mat is None:
                new_mesh.materials.append(None)
            else:
                orig = getattr(mat, "original", None)
                real_mat = (
                    orig
                    if (orig is not None and orig.name in bpy.data.materials)
                    else bpy.data.materials.get(mat.name)
                )
                new_mesh.materials.append(real_mat)
    finally:
        eval_obj.to_mesh_clear()
    ctx.temp_meshes.add(new_mesh)
    return new_mesh, bm


def evaluate_modifier_to_mesh(
    ctx: BatchContext,
    obj: bpy.types.Object,
    mod: bpy.types.Modifier,
) -> None:
    """Evaluate a single modifier into obj.data via depsgraph and remove the modifier."""
    new_mesh, bm = _copy_eval_mesh(ctx, obj, f"{obj.name}_mod")
    try:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(new_mesh)
        new_mesh.update()
    finally:
        bm.free()
    obj.modifiers.remove(mod)
    old_mesh = obj.data
    obj.data = new_mesh
    if old_mesh is not None:
        ctx.temp_meshes.add(old_mesh)


def boolean_op(ctx: BatchContext, op: str, left: Shape, right: Shape) -> Shape:
    """Run BOOLEAN modifier (EXACT, fallback FLOAT/FAST) and consume both operands."""
    if not isinstance(left, Shape) or not isinstance(right, Shape):
        raise TypeError("boolean operators require two Shape operands")
    if left.btype == "sheet" or right.btype == "sheet":
        raise GeometryError("boolean operators require solid meshes, not 2D sheets")

    lhs_name = left.name
    left_obj = left.ensure_linked()

    temp_self_clone = False
    if left is right:
        mesh_copy = left_obj.data.copy()
        ctx.temp_meshes.add(mesh_copy)
        right_obj = bpy.data.objects.new(ctx.next_name("selfbool"), mesh_copy)
        bpy.context.scene.collection.objects.link(right_obj)
        temp_self_clone = True
    else:
        right_obj = right.ensure_linked()

    if left_obj.type != "MESH" or right_obj.type != "MESH":
        if temp_self_clone:
            bpy.data.objects.remove(right_obj, do_unlink=True)
        raise GeometryError("boolean operands must be MESH objects")

    mod = left_obj.modifiers.new(name="_ChiselBool", type="BOOLEAN")
    mod.operation = op
    mod.operand_type = "OBJECT"
    mod.object = right_obj

    solver_items = {item.identifier for item in mod.bl_rna.properties["solver"].enum_items}
    solvers: list[str] = []
    if "EXACT" in solver_items:
        solvers.append("EXACT")
    fast_solver = "FLOAT" if "FLOAT" in solver_items else ("FAST" if "FAST" in solver_items else None)
    if fast_solver is not None:
        solvers.append(fast_solver)
    if not solvers:
        solvers = [next(iter(solver_items))]

    chosen_mesh: bpy.types.Mesh | None = None
    last_reason = "unknown boolean failure"
    used_fallback = False

    try:
        for idx, solver in enumerate(solvers):
            mod.solver = solver
            if hasattr(mod, "use_self"):
                mod.use_self = solver == "EXACT"
            if hasattr(mod, "use_hole_tolerant"):
                mod.use_hole_tolerant = solver == "EXACT"

            cand_mesh, bm = _copy_eval_mesh(ctx, left_obj, f"{lhs_name}_bool")
            try:
                ok, reason = check_bmesh_manifold(bm)
                if ok:
                    bm.normal_update()
                    bm.to_mesh(cand_mesh)
                    cand_mesh.update()
                    chosen_mesh = cand_mesh
                    if idx > 0:
                        used_fallback = True
                    break
                last_reason = reason
            finally:
                bm.free()

        if chosen_mesh is None:
            raise GeometryError(f"non-manifold boolean result ({last_reason})")

        if used_fallback:
            ctx.warnings.append(
                f"boolean {op.lower()} on '{lhs_name}' fell back from EXACT to {solvers[-1]}"
            )
    finally:
        if mod.name in left_obj.modifiers:
            left_obj.modifiers.remove(mod)
        if temp_self_clone:
            bpy.data.objects.remove(right_obj, do_unlink=True)

    # Consume operands AFTER extracting chosen_mesh, and BEFORE creating result with lhs_name.
    left.consume()
    if not temp_self_clone:
        right.consume()

    # If another object in bpy.data.objects already holds lhs_name, remove/replace only if unused?
    # Note: left.consume() already removed left_obj (which had lhs_name).
    res_obj = bpy.data.objects.new(lhs_name, chosen_mesh)
    res_obj.matrix_world = Matrix.Identity(4)
    ctx.target_collection().objects.link(res_obj)
    chosen_mesh.name = res_obj.name
    return Shape(res_obj, btype="solid", ctx=ctx)
