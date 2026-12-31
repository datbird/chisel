"""Phase 7 asset library search and import operations."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector

from ..compat import preserve_user_state, require_online, view3d_override
from ..lang.runtime import BatchContext, _mesh_bbox_world, bake_world_transform
from ..transport import state_dir
from . import require_flag

_KNOWN_PROVIDERS = ("local", "polyhaven", "ambientcg", "sketchfab", "blenderkit")
_SEARCH_EXTS = frozenset({".glb", ".gltf", ".fbx", ".obj", ".blend", ".stl", ".hdr", ".exr"})
_IMPORT_EXTS = frozenset({".glb", ".gltf", ".fbx", ".obj", ".blend", ".stl"})
_HTTP_TIMEOUT = 10.0


def _validate_provider(ctx: BatchContext, provider: str) -> str:
    prov = str(provider).strip().lower()
    if prov not in _KNOWN_PROVIDERS:
        raise ValueError(f"unknown asset provider '{provider}'; expected {_KNOWN_PROVIDERS}")
    active = ctx.config.active_asset_providers()
    if prov not in active:
        raise PermissionError(
            f"asset provider '{prov}' is disabled; enabled providers: {', '.join(active) or 'none'}"
        )
    return prov


def _http_get_json(url: str, timeout: float = _HTTP_TIMEOUT) -> Any:
    require_online(url)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Chisel-Blender/2.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"asset request failed for '{url}': {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from '{url}': {exc}") from exc


def _local_search_dirs(ctx: BatchContext) -> list[Path]:
    raw = str(ctx.config.asset_local_dirs or "").strip()
    parts: list[str] = []
    if raw:
        for chunk in raw.split(";"):
            parts.extend(chunk.split(os.pathsep))
    elif ctx.output_dir is not None:
        parts.append(str(ctx.output_dir))
    dirs: list[Path] = []
    seen: set[Path] = set()
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        p = Path(cleaned).expanduser()
        if p.is_dir() and p not in seen:
            seen.add(p)
            dirs.append(p)
    return dirs


def _search_local(ctx: BatchContext, query: str, limit: int) -> list[dict[str, Any]]:
    q_low = query.lower()
    results: list[dict[str, Any]] = []
    for root in _local_search_dirs(ctx):
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in _SEARCH_EXTS:
                    continue
                if q_low and q_low not in fname.lower() and q_low not in str(fpath).lower():
                    continue
                results.append(
                    {
                        "id": fpath.stem,
                        "name": fname,
                        "provider": "local",
                        "path_or_url": str(fpath),
                    }
                )
                if len(results) >= limit:
                    return results
    return results


def _search_polyhaven(query: str, limit: int) -> list[dict[str, Any]]:
    data = _http_get_json("https://api.polyhaven.com/assets?t=models")
    if not isinstance(data, dict):
        return []
    q_low = query.lower()
    results: list[dict[str, Any]] = []
    for asset_id, meta in data.items():
        if not isinstance(meta, dict):
            continue
        title = str(meta.get("name", asset_id))
        tags = " ".join(str(t) for t in meta.get("tags", []) or [])
        cats = " ".join(str(c) for c in meta.get("categories", []) or [])
        haystack = f"{asset_id} {title} {tags} {cats}".lower()
        if q_low and q_low not in haystack:
            continue
        results.append(
            {
                "id": str(asset_id),
                "name": title,
                "provider": "polyhaven",
                "path_or_url": f"https://polyhaven.com/a/{asset_id}",
            }
        )
        if len(results) >= limit:
            break
    return results


def _search_ambientcg(query: str, limit: int) -> list[dict[str, Any]]:
    qs = urllib.parse.urlencode({"q": query, "limit": limit})
    data = _http_get_json(f"https://ambientcg.com/api/v2/full_json?{qs}")
    items = data.get("foundAssets", []) if isinstance(data, dict) else []
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        aid = str(item.get("assetId", ""))
        if not aid:
            continue
        name = str(item.get("displayName") or aid)
        url = str(item.get("shortLink") or f"https://ambientcg.com/view?id={aid}")
        results.append(
            {
                "id": aid,
                "name": name,
                "provider": "ambientcg",
                "path_or_url": url,
            }
        )
        if len(results) >= limit:
            break
    return results


def _search_sketchfab(ctx: BatchContext, query: str, limit: int) -> list[dict[str, Any]]:
    qs = urllib.parse.urlencode(
        {"type": "models", "downloadable": "true", "q": query, "count": limit}
    )
    data = _http_get_json(f"https://api.sketchfab.com/v3/search?{qs}")
    items = data.get("results", []) if isinstance(data, dict) else []
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        uid = str(item.get("uid", ""))
        if not uid:
            continue
        results.append(
            {
                "id": uid,
                "name": str(item.get("name") or uid),
                "provider": "sketchfab",
                "path_or_url": str(item.get("viewerUrl") or f"https://sketchfab.com/models/{uid}"),
                "auth_required_for_download": True,
            }
        )
        if len(results) >= limit:
            break
    ctx.warnings.append("sketchfab search works publicly; model download requires an API token")
    return results


def _search_blenderkit(ctx: BatchContext, query: str, limit: int) -> list[dict[str, Any]]:
    full_q = f"{query} asset_type:model".strip()
    qs = urllib.parse.urlencode({"query": full_q, "page_size": limit})
    data = _http_get_json(f"https://www.blenderkit.com/api/v1/search/?{qs}")
    items = data.get("results", []) if isinstance(data, dict) else []
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        aid = str(item.get("assetBaseId") or item.get("id") or "")
        if not aid:
            continue
        url = str(item.get("webpageUrl") or f"https://www.blenderkit.com/asset-gallery-detail/{aid}/")
        results.append(
            {
                "id": aid,
                "name": str(item.get("name") or aid),
                "provider": "blenderkit",
                "path_or_url": url,
                "auth_required_for_download": bool(item.get("isFree") is False),
            }
        )
        if len(results) >= limit:
            break
    ctx.warnings.append(
        "blenderkit search works publicly; downloading gated/account assets requires a BlenderKit token"
    )
    return results


def op_asset_search(
    ctx: BatchContext,
    query: str,
    provider: str = "local",
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search local asset folders or an enabled online asset provider."""
    require_flag(ctx.config, "module_assets", "asset_search")
    prov = _validate_provider(ctx, provider)
    lim = max(1, min(100, int(limit)))
    q = str(query).strip()

    if prov == "local":
        results = _search_local(ctx, q, lim)
    elif prov == "polyhaven":
        results = _search_polyhaven(q, lim)
    elif prov == "ambientcg":
        results = _search_ambientcg(q, lim)
    elif prov == "sketchfab":
        results = _search_sketchfab(ctx, q, lim)
    elif prov == "blenderkit":
        results = _search_blenderkit(ctx, q, lim)
    else:
        results = []

    ctx.record_note(f"asset_search provider={prov} q='{q}' hits={len(results)}")
    return results


def _combined_bbox(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    mins = [math.inf, math.inf, math.inf]
    maxs = [-math.inf, -math.inf, -math.inf]
    found = False
    for obj in objs:
        bmin, bmax = _mesh_bbox_world(obj)
        found = True
        for i in range(3):
            mins[i] = min(mins[i], bmin[i])
            maxs[i] = max(maxs[i], bmax[i])
    if not found:
        return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0))
    return Vector(mins), Vector(maxs)


def _transform_mesh_verts(obj: bpy.types.Object, mat: Matrix) -> None:
    if obj.type != "MESH" or obj.data is None:
        return
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()


def _normalize_imported_objects(ctx: BatchContext, imported: list[bpy.types.Object]) -> None:
    if not imported:
        return

    for obj in imported:
        mw = obj.matrix_world.copy()
        if obj.parent is not None:
            obj.parent = None
            obj.matrix_world = mw
        if obj.type == "MESH":
            bake_world_transform(obj)

    bmin, bmax = _combined_bbox(imported)
    dims = bmax - bmin
    max_dim = max(dims.x, dims.y, dims.z)
    if max_dim > 50.0:
        scale_f = 0.001 if max_dim > 500.0 else 0.01
        unit_guess = "mm" if scale_f == 0.001 else "cm"
        ctx.warnings.append(
            f"imported asset max dimension {max_dim:.1f}m (>50m); "
            f"auto-scaled by {scale_f} ({unit_guess} -> m)"
        )
        scale_mat = Matrix.Scale(scale_f, 4)
        for obj in imported:
            if obj.type == "MESH":
                _transform_mesh_verts(obj, scale_mat)
            else:
                obj.location = obj.location * scale_f
                obj.scale = obj.scale * scale_f
        bmin, bmax = _combined_bbox(imported)

    cx = (bmin.x + bmax.x) * 0.5
    cy = (bmin.y + bmax.y) * 0.5
    shift = Vector((-cx, -cy, -bmin.z))
    if shift.length > 1e-7:
        trans_mat = Matrix.Translation(shift)
        for obj in imported:
            if obj.type == "MESH":
                _transform_mesh_verts(obj, trans_mat)
            else:
                obj.location += shift


def _link_to_target_collection(obj: bpy.types.Object, target_col: bpy.types.Collection) -> None:
    if obj.name not in target_col.objects:
        target_col.objects.link(obj)
    for col in list(obj.users_collection):
        if col is not target_col:
            col.objects.unlink(obj)


def import_local_file(
    ctx: BatchContext,
    path: str | Path,
    *,
    normalize: bool | None = None,
    name: str | None = None,
) -> list[str]:
    """Import a local 3D asset file into the scene, optionally normalizing transforms and scale."""
    fpath = Path(path).expanduser().resolve()
    if not fpath.is_file():
        raise FileNotFoundError(f"asset file not found: {path}")
    ext = fpath.suffix.lower()
    if ext not in _IMPORT_EXTS:
        raise ValueError(f"unsupported asset extension '{ext}'; expected {sorted(_IMPORT_EXTS)}")

    before_ptrs = {o.as_pointer() for o in bpy.data.objects}
    target_col = ctx.target_collection()

    with preserve_user_state(force_object_mode=True):
        with view3d_override():
            if ext in (".glb", ".gltf"):
                bpy.ops.import_scene.gltf(filepath=str(fpath))
            elif ext == ".fbx":
                bpy.ops.import_scene.fbx(filepath=str(fpath))
            elif ext == ".obj":
                if hasattr(bpy.ops.wm, "obj_import"):
                    bpy.ops.wm.obj_import(filepath=str(fpath))
                else:
                    bpy.ops.import_scene.obj(filepath=str(fpath))
            elif ext == ".stl":
                if hasattr(bpy.ops.wm, "stl_import"):
                    bpy.ops.wm.stl_import(filepath=str(fpath))
                else:
                    bpy.ops.import_mesh.stl(filepath=str(fpath))
            elif ext == ".blend":
                with bpy.data.libraries.load(str(fpath), link=False) as (data_from, data_to):
                    data_to.objects = list(data_from.objects)
                for loaded in data_to.objects:
                    if loaded is not None and loaded.name not in target_col.objects:
                        target_col.objects.link(loaded)

    imported = [o for o in bpy.data.objects if o.as_pointer() not in before_ptrs]
    if ctx.config.scratch_collection_mode:
        for obj in imported:
            _link_to_target_collection(obj, target_col)

    if name:
        clean_name = str(name).strip()
        if clean_name and imported:
            if len(imported) == 1:
                imported[0].name = clean_name
            else:
                for idx, obj in enumerate(imported):
                    obj.name = clean_name if idx == 0 else f"{clean_name}_{idx}"

    do_norm = ctx.config.normalize_imported_assets if normalize is None else bool(normalize)
    if do_norm:
        _normalize_imported_objects(ctx, imported)

    names = [o.name for o in imported]
    for obj_name in names:
        ctx.known_btypes[obj_name] = "asset"
        ctx.record_changed(obj_name)
    ctx.record_note(f"asset_import '{fpath.name}' objs={len(names)} norm={do_norm}")
    return names


def _resolve_polyhaven_download(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] == "a":
        asset_id = parts[1]
        files = _http_get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(asset_id)}")
        if isinstance(files, dict):
            for fmt in ("glb", "blend", "fbx", "gltf"):
                fmt_block = files.get(fmt)
                if not isinstance(fmt_block, dict):
                    continue
                for res_key in ("2k", "1k", "4k"):
                    entry = fmt_block.get(res_key, {}).get(fmt) if isinstance(fmt_block.get(res_key), dict) else None
                    if isinstance(entry, dict) and entry.get("url"):
                        return str(entry["url"])
                for entry in fmt_block.values():
                    if isinstance(entry, dict):
                        sub = entry.get(fmt)
                        if isinstance(sub, dict) and sub.get("url"):
                            return str(sub["url"])
        raise RuntimeError(f"no downloadable model file found on PolyHaven for '{asset_id}'")
    return url


def _download_https_asset(ctx: BatchContext, url: str, provider: str) -> Path:
    parsed = urllib.parse.urlparse(url)
    ext = Path(parsed.path).suffix.lower()

    if provider == "polyhaven" and ext not in _IMPORT_EXTS:
        url = _resolve_polyhaven_download(url)
        parsed = urllib.parse.urlparse(url)
        ext = Path(parsed.path).suffix.lower()
    elif provider in ("sketchfab", "blenderkit") and ext not in _IMPORT_EXTS:
        raise PermissionError(
            f"{provider} download requires an authenticated account/API token; "
            "download the file locally and import its local path"
        )

    if ext not in _IMPORT_EXTS:
        raise ValueError(
            f"cannot determine importable mesh extension from URL '{url}' (expected {sorted(_IMPORT_EXTS)})"
        )

    cache_root = (
        (Path(ctx.output_dir) / "assets_cache")
        if ctx.output_dir is not None
        else (state_dir() / "assets_cache")
    ).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    raw_name = Path(parsed.path).name or f"asset{ext}"
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name)
    if not safe_name.lower().endswith(ext):
        safe_name += ext
    dest = (cache_root / safe_name).resolve()
    if dest.parent != cache_root:
        raise ValueError("unsafe download filename")

    require_online(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Chisel-Blender/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            data = resp.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"failed to download asset '{url}': {exc}") from exc
    dest.write_bytes(data)
    return dest


def op_asset_import(
    ctx: BatchContext,
    path_or_url: str,
    provider: str = "local",
    normalize: bool | None = None,
    name: str | None = None,
) -> list[str]:
    """Import a local asset file or https:// asset from an enabled provider."""
    require_flag(ctx.config, "module_assets", "asset_import")
    prov = _validate_provider(ctx, provider)
    target = str(path_or_url).strip()
    if not target:
        raise ValueError("path_or_url must be non-empty")

    if target.startswith("https://"):
        local_path = _download_https_asset(ctx, target, prov)
        return import_local_file(ctx, local_path, normalize=normalize, name=name)
    if target.startswith("http://"):
        raise ValueError("insecure http:// asset URLs are not allowed; use https:// or local path")
    return import_local_file(ctx, target, normalize=normalize, name=name)
