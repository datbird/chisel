"""Loader and schema validator for Chisel Phase 0 benchmark tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TASKS_DIR = Path(__file__).resolve().parent / "tasks"

TASK_ORDER = [
    "flange_plate",
    "l_bracket",
    "pipe_tee",
    "slotted_block",
    "stepped_shaft",
    "table_frame",
    "beveled_enclosure",
    "hex_nut",
    "subdiv_mug",
    "pedestal_bowl",
    "arched_bridge",
    "chess_pawn",
]

REQUIRED_FIELDS = (
    "id",
    "category",
    "prompt",
    "units",
    "up_axis",
    "expected_bbox",
    "volume_range",
    "require_watertight",
    "require_single_component",
    "solid_probes",
    "void_probes",
)


def validate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields and basic shapes of a task definition."""
    for key in REQUIRED_FIELDS:
        if key not in task:
            raise ValueError(f"Task {task.get('id', '<unknown>')} missing field: {key}")

    bbox = task["expected_bbox"]
    if (
        not isinstance(bbox, list)
        or len(bbox) != 2
        or len(bbox[0]) != 3
        or len(bbox[1]) != 3
    ):
        raise ValueError(f"Task {task['id']} has invalid expected_bbox: {bbox}")

    for i in range(3):
        if bbox[0][i] >= bbox[1][i]:
            raise ValueError(f"Task {task['id']} has non-positive bbox span on axis {i}")

    vol_range = task["volume_range"]
    if not isinstance(vol_range, list) or len(vol_range) != 2 or vol_range[0] >= vol_range[1]:
        raise ValueError(f"Task {task['id']} has invalid volume_range: {vol_range}")

    if not task["solid_probes"] or not task["void_probes"]:
        raise ValueError(f"Task {task['id']} must define both solid_probes and void_probes")

    return task


def list_task_ids() -> list[str]:
    """Return all task IDs in canonical order, plus any extras sorted alphabetically."""
    on_disk = {p.stem for p in TASKS_DIR.glob("*.json")}
    ordered = [tid for tid in TASK_ORDER if tid in on_disk]
    extras = sorted(on_disk - set(ordered))
    return ordered + extras


def load_task(task_id: str) -> dict[str, Any]:
    """Load and validate a single benchmark task by ID."""
    path = TASKS_DIR / f"{task_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown task '{task_id}': {path} not found")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("id") != task_id:
        raise ValueError(f"Task file {path} has mismatched id '{data.get('id')}'")
    return validate_task(data)


def load_all_tasks() -> list[dict[str, Any]]:
    """Load and validate all benchmark tasks."""
    return [load_task(tid) for tid in list_task_ids()]


if __name__ == "__main__":
    all_tasks = load_all_tasks()
    print(f"Loaded {len(all_tasks)} tasks from {TASKS_DIR}:")
    for t in all_tasks:
        print(
            f"  - {t['id']} ({t['category']}): "
            f"{len(t['solid_probes'])} solid, {len(t['void_probes'])} void probes"
        )
