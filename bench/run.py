#!/usr/bin/env python3
"""Phase 0 benchmark runner for Chisel baseline Blender MCP servers."""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from tasks import list_task_ids, load_task  # noqa: E402

BRIDGE_SCRIPT = BENCH_DIR / "mcp_bridge.py"
# The Windows machine that runs Blender: its ssh name, and the repo folder on it.
BENCH_HOST = os.environ.get("CHISEL_BENCH_HOST", "blender-pc")
REMOTE_SESSION_SCRIPT = os.environ.get("CHISEL_BENCH_REPO", "C:/chisel") + "/bench/hosts/remote_session.py"
MCP_SERVER_NAME = "bench-blender"

VALID_BASELINES = ("frugal", "blender-lab", "chisel")
VALID_MODELS = ("flash", "sonnet", "haiku", "hydrogen")

AGY_MODEL_MAP = {
    "flash": "gemini-4-carbon-medium",
    "hydrogen": "gemini-4-hydrogen-medium",
}

CLAUDE_MODEL_MAP = {
    "sonnet": "sonnet",
    "haiku": "haiku",
}

HARNESS_ADDENDUM = (
    "Environment: Blender 5.3.0 (Z-up, meters) is already running with an empty scene and connected via MCP. "
    "Build the model exclusively using the connected Blender MCP tools (do not use local shell or file tools). "
    "Leave ONLY the final single watertight manifold mesh object in the active scene (delete any helper/cutter objects). "
    "Do not save or export files; the harness saves and verifies the scene automatically when you finish."
)


class QuotaExceededError(RuntimeError):
    """Raised when model quota crosses the configured safety threshold."""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def parse_usage_percent(cmd: list[str]) -> int:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Quota command {' '.join(cmd)} failed (rc={proc.returncode}): {proc.stderr.strip()}")
    first_token = proc.stdout.strip().split()[0]
    return int(first_token)


def check_quota(model: str) -> None:
    if model in AGY_MODEL_MAP:
        u5 = parse_usage_percent(["usagegem"])
        uw = parse_usage_percent(["usagegem", "--week"])
        if u5 >= 93 or uw >= 93:
            raise QuotaExceededError(f"Gemini quota too high (session={u5}%, week={uw}%, limit=93%)")
    elif model in CLAUDE_MODEL_MAP:
        u5 = parse_usage_percent(["usage5h"])
        u7 = parse_usage_percent(["usage7d"])
        if u5 >= 90 or u7 >= 90:
            raise QuotaExceededError(f"Claude quota too high (5h={u5}%, 7d={u7}%, limit=90%)")


def run_remote_session(subcmd: str, extra_args: list[str], timeout: float = 90.0) -> str:
    quoted_args = " ".join(ps_quote(a) for a in extra_args)
    remote_cmd = f"python {ps_quote(REMOTE_SESSION_SCRIPT)} {subcmd} {quoted_args}"
    proc = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", BENCH_HOST, remote_cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"remote_session.py {subcmd} failed (rc={proc.returncode}).\n"
            f"stdout: {proc.stdout.strip()}\nstderr: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def parse_json_from_stdout(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def extract_metrics(model: str, data: dict[str, Any] | None, wall_duration_s: float) -> dict[str, Any]:
    if not data:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "thinking_tokens": 0,
            "non_cached_tokens": 0,
            "total_tokens": 0,
            "num_turns": None,
            "duration_s": round(wall_duration_s, 3),
            "cost_usd": None,
            "raw_status": None,
        }

    usage = data.get("usage") or {}
    if model in AGY_MODEL_MAP:
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        cache_read = int(usage.get("cache_read_tokens") or 0)
        cache_create = int(usage.get("cache_creation_tokens") or 0)
        thinking = int(usage.get("thinking_tokens") or 0)
        non_cached = inp + out + cache_create
        total = inp + out + cache_read + cache_create
        duration_s = float(data.get("duration_seconds") if data.get("duration_seconds") is not None else wall_duration_s)
        return {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cache_read,
            "cache_creation_tokens": cache_create,
            "thinking_tokens": thinking,
            "non_cached_tokens": non_cached,
            "total_tokens": total,
            "num_turns": data.get("num_turns"),
            "duration_s": round(duration_s, 3),
            "cost_usd": data.get("cost_usd"),
            "raw_status": data.get("status"),
        }

    # sonnet (Claude Code JSON schema)
    inp = int(usage.get("input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_create = int(usage.get("cache_creation_input_tokens") or 0)
    details = usage.get("output_tokens_details") or {}
    thinking = int(details.get("thinking_tokens") or 0)
    if thinking == 0 and isinstance(data.get("modelUsage"), dict):
        thinking = sum(int(m.get("thinkingTokens") or 0) for m in data["modelUsage"].values() if isinstance(m, dict))
    non_cached = inp + out + cache_create
    total = inp + out + cache_read + cache_create
    duration_ms = data.get("duration_ms")
    duration_s = (float(duration_ms) / 1000.0) if duration_ms is not None else wall_duration_s
    raw_status = "ERROR" if data.get("is_error") else (data.get("subtype") or "success")
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_create,
        "thinking_tokens": thinking,
        "non_cached_tokens": non_cached,
        "total_tokens": total,
        "num_turns": data.get("num_turns"),
        "duration_s": round(duration_s, 3),
        "cost_usd": data.get("total_cost_usd"),
        "raw_status": raw_status,
    }


def agy_mcp_remove() -> None:
    subprocess.run(
        ["agy", "mcp", "remove", MCP_SERVER_NAME],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def run_model_turn(
    model: str,
    baseline: str,
    conn: str,
    prompt: str,
    timeout_s: int,
) -> tuple[str, str | None, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="chisel_agent_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        t0 = time.monotonic()

        if model in AGY_MODEL_MAP:
            agy_mcp_remove()
            subprocess.run(
                [
                    "agy",
                    "mcp",
                    "add",
                    MCP_SERVER_NAME,
                    "--",
                    sys.executable,
                    str(BRIDGE_SCRIPT),
                    "--baseline",
                    baseline,
                    "--conn",
                    conn,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
            try:
                cmd = [
                    "agy",
                    "-p",
                    prompt,
                    "--model",
                    AGY_MODEL_MAP[model],
                    "--output-format",
                    "json",
                    "--dangerously-skip-permissions",
                    "--disable-slash-commands",
                    "--print-timeout",
                    f"{timeout_s}s",
                ]
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(tmp_path),
                        capture_output=True,
                        text=True,
                        timeout=timeout_s + 30,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    wall = time.monotonic() - t0
                    metrics = extract_metrics(model, None, wall)
                    return "timeout", f"agy timed out after {timeout_s + 30}s: {exc}", metrics
            finally:
                agy_mcp_remove()
        else:
            mcp_cfg_path = tmp_path / "mcp_config.json"
            mcp_cfg = {
                "mcpServers": {
                    MCP_SERVER_NAME: {
                        "command": sys.executable,
                        "args": [
                            str(BRIDGE_SCRIPT),
                            "--baseline",
                            baseline,
                            "--conn",
                            conn,
                        ],
                    }
                }
            }
            mcp_cfg_path.write_text(json.dumps(mcp_cfg), encoding="utf-8")
            cmd = [
                "claude",
                "-p",
                prompt,
                "--model",
                CLAUDE_MODEL_MAP[model],
                "--output-format",
                "json",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                str(mcp_cfg_path),
                "--tools",
                "",
                "--dangerously-skip-permissions",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_path),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s + 30,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                wall = time.monotonic() - t0
                metrics = extract_metrics(model, None, wall)
                return "timeout", f"claude timed out after {timeout_s + 30}s: {exc}", metrics

        wall = time.monotonic() - t0
        data = parse_json_from_stdout(proc.stdout)
        metrics = extract_metrics(model, data, wall)

        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip()
            return "error", f"rc={proc.returncode}: {err_msg[:500]}", metrics

        if data is None:
            return "error", f"Unparseable JSON output: {proc.stdout.strip()[:500]}", metrics

        if model in AGY_MODEL_MAP and data.get("status") != "SUCCESS":
            return str(data.get("status") or "error"), str(data.get("response") or "")[:500], metrics
        if model in CLAUDE_MODEL_MAP and data.get("is_error"):
            return "error", str(data.get("result") or "")[:500], metrics

        return "SUCCESS", None, metrics


def run_attempt(
    baseline: str,
    model: str,
    task: dict[str, Any],
    attempt_num: int,
    run_tag: str,
    timeout_s: int,
) -> dict[str, Any]:
    task_id = task["id"]
    run_dir = f"bench/runs/{run_tag}/{baseline}__{model}__{task_id}__a{attempt_num}"
    full_prompt = f"{task['prompt']}\n\n{HARNESS_ADDENDUM}"

    session_started = False
    verify_result: dict[str, Any] | None = None
    status = "error"
    error: str | None = None
    metrics = extract_metrics(model, None, 0.0)

    try:
        start_out = run_remote_session(
            "start",
            ["--baseline", baseline, "--run-dir", run_dir, "--task", task_id],
            timeout=60.0,
        )
        session = json.loads(start_out)
        session_started = True

        status, error, metrics = run_model_turn(
            model=model,
            baseline=baseline,
            conn=str(session["conn"]),
            prompt=full_prompt,
            timeout_s=timeout_s,
        )

        try:
            finish_out = run_remote_session(
                "finish",
                ["--run-dir", run_dir, "--task", task_id],
                timeout=90.0,
            )
            verify_result = json.loads(finish_out)
        except Exception as exc:
            err_detail = f"verify/finish failed: {exc}"
            error = f"{error}; {err_detail}" if error else err_detail
            if status == "SUCCESS":
                status = "verify_error"
    finally:
        if session_started:
            try:
                run_remote_session("cleanup", ["--run-dir", run_dir], timeout=30.0)
            except Exception as exc:
                sys.stderr.write(f"[warn] cleanup failed for {run_dir}: {exc}\n")

    passed = bool(verify_result and verify_result.get("passed"))
    return {
        "attempt": attempt_num,
        "status": status,
        "error": error,
        "passed": passed,
        "input_tokens": metrics["input_tokens"],
        "output_tokens": metrics["output_tokens"],
        "cache_read_tokens": metrics["cache_read_tokens"],
        "cache_creation_tokens": metrics["cache_creation_tokens"],
        "thinking_tokens": metrics["thinking_tokens"],
        "non_cached_tokens": metrics["non_cached_tokens"],
        "total_tokens": metrics["total_tokens"],
        "num_turns": metrics["num_turns"],
        "duration_s": metrics["duration_s"],
        "cost_usd": metrics["cost_usd"],
        "verify": verify_result,
    }


def compute_summary(results: dict[str, Any], max_attempts: int) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for baseline, models_map in results.items():
        summary[baseline] = {}
        for model, tasks_map in models_map.items():
            task_entries = list(tasks_map.values())
            total = len(task_entries)
            passed_1 = 0
            passed_any = 0
            attempt1_tokens: list[int] = []
            attempt1_non_cached: list[int] = []
            attempt1_output: list[int] = []
            total_tokens_sum = 0
            non_cached_tokens_sum = 0
            output_tokens_sum = 0
            total_duration_s = 0.0
            costs: list[float] = []

            for entry in task_entries:
                attempts = entry.get("attempts") or []
                if attempts:
                    if attempts[0].get("passed"):
                        passed_1 += 1
                    attempt1_tokens.append(int(attempts[0].get("total_tokens") or 0))
                    attempt1_non_cached.append(int(attempts[0].get("non_cached_tokens") or 0))
                    attempt1_output.append(int(attempts[0].get("output_tokens") or 0))
                if any(a.get("passed") for a in attempts):
                    passed_any += 1
                for att in attempts:
                    total_tokens_sum += int(att.get("total_tokens") or 0)
                    non_cached_tokens_sum += int(att.get("non_cached_tokens") or 0)
                    output_tokens_sum += int(att.get("output_tokens") or 0)
                    total_duration_s += float(att.get("duration_s") or 0.0)
                    if att.get("cost_usd") is not None:
                        costs.append(float(att["cost_usd"]))

            pass_at_1 = round(passed_1 / total, 4) if total else None
            passed_3 = sum(1 for e in task_entries if any(a.get("passed") for a in (e.get("attempts") or [])[:3]))
            pass_at_3 = round(passed_3 / total, 4) if (total and max_attempts >= 3) else None
            entry_summary: dict[str, Any] = {
                "tasks_total": total,
                "tasks_passed_attempt_1": passed_1,
                "tasks_passed_any": passed_any,
                "pass_at_1": pass_at_1,
                "pass_at_3": pass_at_3,
                "attempt1_tokens_mean": round(statistics.mean(attempt1_tokens), 1) if attempt1_tokens else None,
                "attempt1_tokens_median": round(statistics.median(attempt1_tokens), 1) if attempt1_tokens else None,
                "attempt1_non_cached_mean": round(statistics.mean(attempt1_non_cached), 1) if attempt1_non_cached else None,
                "attempt1_output_mean": round(statistics.mean(attempt1_output), 1) if attempt1_output else None,
                "total_tokens_sum": total_tokens_sum,
                "non_cached_tokens_sum": non_cached_tokens_sum,
                "output_tokens_sum": output_tokens_sum,
                "total_duration_s": round(total_duration_s, 3),
                "total_cost_usd": round(sum(costs), 6) if costs else None,
            }
            if max_attempts not in (1, 3):
                entry_summary[f"pass_at_{max_attempts}"] = round(passed_any / total, 4) if total else None
            summary[baseline][model] = entry_summary
    return summary


def save_output(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = now_iso()
    payload["summary"] = compute_summary(
        payload["results"], payload["config"]["max_attempts"]
    )
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Chisel Phase 0 Blender MCP benchmarks")
    parser.add_argument("--baselines", default="frugal,blender-lab", help="Comma-separated baselines")
    parser.add_argument("--models", default="flash,sonnet", help="Comma-separated models")
    parser.add_argument("--tasks", default="all", help="'all' or comma-separated task IDs")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max attempts per task")
    parser.add_argument("--timeout", type=int, default=360, help="Per-attempt model timeout in seconds")
    parser.add_argument("--out", default="bench/results/baseline.json", help="Output JSON file")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for b in baselines:
        if b not in VALID_BASELINES:
            raise SystemExit(f"Invalid baseline '{b}'; expected one of {VALID_BASELINES}")
    for m in models:
        if m not in VALID_MODELS:
            raise SystemExit(f"Invalid model '{m}'; expected one of {VALID_MODELS}")
    if args.max_attempts < 1:
        raise SystemExit("--max-attempts must be >= 1")

    if args.tasks.strip().lower() == "all":
        task_ids = list_task_ids()
    else:
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
    tasks = [load_task(tid) for tid in task_ids]

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (Path.cwd() / out_path).resolve()

    if args.resume and out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        run_tag = payload.get("run_tag") or out_path.stem
        payload["config"] = {
            "baselines": baselines,
            "models": models,
            "tasks": task_ids,
            "max_attempts": args.max_attempts,
            "timeout_s": args.timeout,
        }
    else:
        run_tag = f"{out_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        payload = {
            "schema_version": 1,
            "run_tag": run_tag,
            "started_at": now_iso(),
            "updated_at": now_iso(),
            "config": {
                "baselines": baselines,
                "models": models,
                "tasks": task_ids,
                "max_attempts": args.max_attempts,
                "timeout_s": args.timeout,
            },
            "results": {},
            "summary": {},
        }

    # Ensure SIGINT/SIGTERM still clean up MCP config before exiting.
    def _handle_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        for baseline in baselines:
            b_map = payload["results"].setdefault(baseline, {})
            for model in models:
                m_map = b_map.setdefault(model, {})
                for task in tasks:
                    tid = task["id"]
                    t_entry = m_map.setdefault(
                        tid,
                        {
                            "task_id": tid,
                            "category": task["category"],
                            "passed": False,
                            "passed_attempt": None,
                            "attempts": [],
                        },
                    )
                    if t_entry.get("passed"):
                        print(f"[skip] {baseline} / {model} / {tid} (already passed)")
                        continue

                    existing_count = len(t_entry["attempts"])
                    if existing_count >= args.max_attempts:
                        print(f"[skip] {baseline} / {model} / {tid} (reached {existing_count} attempts)")
                        continue

                    for attempt_num in range(existing_count + 1, args.max_attempts + 1):
                        check_quota(model)
                        print(
                            f"[run] {baseline} / {model} / {tid} (attempt {attempt_num}/{args.max_attempts})",
                            flush=True,
                        )
                        att = run_attempt(
                            baseline=baseline,
                            model=model,
                            task=task,
                            attempt_num=attempt_num,
                            run_tag=run_tag,
                            timeout_s=args.timeout,
                        )
                        t_entry["attempts"].append(att)
                        if att["passed"]:
                            t_entry["passed"] = True
                            t_entry["passed_attempt"] = attempt_num
                        save_output(out_path, payload)
                        print(
                            f"[done] {baseline} / {model} / {tid} a{attempt_num}: "
                            f"passed={att['passed']} status={att['status']} "
                            f"tokens={att['total_tokens']} dur={att['duration_s']}s",
                            flush=True,
                        )
                        if att["passed"]:
                            break
    except QuotaExceededError as exc:
        save_output(out_path, payload)
        sys.stderr.write(f"[quota-stop] {exc}\n")
        return 2
    except KeyboardInterrupt:
        save_output(out_path, payload)
        sys.stderr.write("[interrupted] Saved partial progress.\n")
        return 130
    finally:
        if any(m in AGY_MODEL_MAP for m in models):
            agy_mcp_remove()

    save_output(out_path, payload)
    print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
