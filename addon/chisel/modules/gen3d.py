"""Phase 7 asynchronous generative 3D job submission, polling, and import."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

import bpy

from ..compat import require_online
from ..lang.runtime import BatchContext, Shape
from . import assets, require_flag

_PAID_PROVIDERS = ("rodin", "meshy", "tripo")
_VALID_PROVIDERS = ("local",) + _PAID_PROVIDERS
_HTTP_TIMEOUT = 10.0

_JOBS: dict[str, dict[str, Any]] = {}


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = _HTTP_TIMEOUT,
) -> dict[str, Any]:
    require_online(url)
    body: bytes | None = None
    headers = {"User-Agent": "Chisel-Blender/2.0", "Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"gen3d worker request failed for '{url}': {exc}") from exc
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from gen3d worker '{url}': {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"expected JSON object from gen3d worker '{url}'")
    return parsed


def op_gen3d_submit(
    ctx: BatchContext,
    prompt: str,
    provider: str = "local",
    image: str | None = None,
    confirm_cost: float = 0.0,
) -> dict[str, Any]:
    """Submit an asynchronous generative 3D job to a local worker or gated paid API."""
    require_flag(ctx.config, "module_gen3d", "gen3d_submit")
    clean_prompt = str(prompt).strip()
    if not clean_prompt:
        raise ValueError("gen3d_submit prompt must be non-empty")

    prov = str(provider).strip().lower()
    if prov not in _VALID_PROVIDERS:
        raise ValueError(f"unknown gen3d provider '{provider}'; expected {_VALID_PROVIDERS}")

    if prov == "local":
        worker_url = str(ctx.config.gen3d_local_worker_url or "").strip().rstrip("/")
        if not worker_url:
            raise ValueError("gen3d_local_worker_url is not configured")
        if not (worker_url.startswith("http://") or worker_url.startswith("https://")):
            raise ValueError("gen3d_local_worker_url must start with http:// or https://")

        resp = _http_json(
            f"{worker_url}/jobs",
            method="POST",
            payload={"prompt": clean_prompt, "image": image},
        )
        job_id = str(resp.get("job_id") or resp.get("id") or f"local_{uuid.uuid4().hex[:10]}")
        status = str(resp.get("status") or "submitted")
        _JOBS[job_id] = {
            "job_id": job_id,
            "provider": prov,
            "prompt": clean_prompt,
            "image": image,
            "worker_url": worker_url,
            "status": status,
            "output_path": resp.get("output_path"),
            "error": resp.get("error"),
        }
    else:
        if not ctx.config.gen3d_allow_paid_apis:
            raise PermissionError(
                f"paid generative 3D provider '{prov}' is disabled (gen3d_allow_paid_apis=False)"
            )
        est_cost = max(0.05, float(confirm_cost))
        ctx.request_approval(
            "gen3d_paid_submit",
            f"{prov}: {clean_prompt[:40]}",
            destructive=False,
            cost_usd=est_cost,
        )
        job_id = f"{prov}_{uuid.uuid4().hex[:10]}"
        status = "queued"
        _JOBS[job_id] = {
            "job_id": job_id,
            "provider": prov,
            "prompt": clean_prompt,
            "image": image,
            "worker_url": "",
            "status": status,
            "cost_usd": est_cost,
            "output_path": None,
            "error": None,
        }

    ctx.record_note(f"gen3d_submit {job_id} provider={prov} status={status}")
    return {"job_id": job_id, "provider": prov, "status": status}


def op_gen3d_status(ctx: BatchContext, job_id: str) -> dict[str, Any]:
    """Poll a local worker for job status or return stored job state."""
    require_flag(ctx.config, "module_gen3d", "gen3d_status")
    jid = str(job_id).strip()
    job = _JOBS.get(jid)
    if job is None:
        raise ValueError(f"unknown gen3d job '{jid}'")

    if job["provider"] == "local" and job.get("worker_url"):
        url = f"{job['worker_url']}/jobs/{urllib.parse.quote(jid)}"
        resp = _http_json(url, method="GET")
        if "status" in resp and resp["status"] is not None:
            job["status"] = str(resp["status"])
        if "output_path" in resp:
            job["output_path"] = resp["output_path"]
        if "error" in resp:
            job["error"] = resp["error"]

    out = {
        "job_id": jid,
        "provider": job["provider"],
        "status": job.get("status", "unknown"),
        "output_path": job.get("output_path"),
        "error": job.get("error"),
    }
    ctx.record_note(f"gen3d_status {jid} status={out['status']}")
    return out


def op_gen3d_import(
    ctx: BatchContext,
    job_id: str,
    retopo_faces: int = 0,
) -> list[str]:
    """Import a completed generative 3D job's mesh and optionally quad-retopologize it."""
    require_flag(ctx.config, "module_gen3d", "gen3d_import")
    jid = str(job_id).strip()
    job = _JOBS.get(jid)
    if job is None:
        raise ValueError(f"unknown gen3d job '{jid}'")

    if not job.get("output_path") and job["provider"] == "local" and job.get("worker_url"):
        op_gen3d_status(ctx, jid)

    output_path = job.get("output_path")
    if not output_path:
        raise RuntimeError(
            f"gen3d job '{jid}' has no output_path (status={job.get('status')}, error={job.get('error')})"
        )

    names = assets.import_local_file(ctx, str(output_path), normalize=True)
    faces_target = int(retopo_faces)
    if faces_target > 0 and ctx.config.module_mesh_uv:
        try:
            from . import mesh_uv
        except ImportError:
            mesh_uv = None
        if mesh_uv is not None and hasattr(mesh_uv, "op_retopo_quad"):
            for obj_name in names:
                obj = bpy.data.objects.get(obj_name)
                if obj is not None and obj.type == "MESH":
                    shape = Shape(obj, btype="solid", ctx=ctx)
                    mesh_uv.op_retopo_quad(ctx, shape, faces=faces_target)

    ctx.record_note(f"gen3d_import {jid} objs={len(names)} retopo={faces_target}")
    return names
