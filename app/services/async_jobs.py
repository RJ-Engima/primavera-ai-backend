from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Awaitable, Callable

from sqlalchemy.orm import Session

from app.db.models import ApiOperation
from app.services.registry import get_operation_by_id, list_operations

TERMINAL_JOB_RE = re.compile(r"(?i)complet|fail|error|cancel|abort")
RUNNING_JOB_RE = re.compile(r"(?i)pending|running|queued|progress|start")
FAILED_JOB_RE = re.compile(r"(?i)fail|error|cancel|abort")
JOB_LOG_MAX_CHARS = 6000


class AsyncJobError(RuntimeError):
    """Raised when a P6 async job cannot be resolved, triggered, or polled."""


def extract_p6_job_log_facts(log_text: str) -> dict[str, Any]:
    """Extract structured summary metrics from a Primavera P6 scheduling log."""
    def _int_val(label: str) -> int | None:
        m = re.search(rf"{label}:\s*(\d+)", log_text)
        return int(m.group(1)) if m else None

    def _str_val(label: str) -> str | None:
        m = re.search(rf"{label}:\s*([^\r\n]+)", log_text)
        return m.group(1).strip() if m else None

    has_loops: bool | None = None
    if "invalid relationship loops" in log_text.lower():
        has_loops = not bool(re.search(r"invalid relationship loops\s*\r?\n\s*none", log_text, re.IGNORECASE))

    return {
        "activities": _int_val("Number of Activities"),
        "critical": _int_val("Critical Activities"),
        "data_date": _str_val("Earliest Data Date"),
        "latest_early_finish": _str_val("Latest Early Finish Date"),
        "loops": has_loops,
    }


def _extract_job_status(payload: Any) -> str:
    row = payload[0] if isinstance(payload, list) and payload else payload
    if isinstance(row, dict):
        return str(row.get("JobStatus") or row.get("Status") or "")
    return str(row or "")


def resolve_job_operations(
    db: Session,
    *,
    system_name: str = "primavera_p6",
    trigger_operation_id: str | None = None,
) -> dict[str, ApiOperation | None]:
    """Discover registered async job endpoints from PostgreSQL without hardcoding external paths."""
    ops, _ = list_operations(db, system_name=system_name, limit=800)
    trigger_op = (
        get_operation_by_id(db, operation_id=trigger_operation_id, system_name=system_name)
        if trigger_operation_id
        else None
    )
    status_op: ApiOperation | None = None
    log_op: ApiOperation | None = None
    for op in ops:
        path_low = (op.endpoint_path or "").lower()
        method = (op.http_method or "").upper()
        if trigger_op is None and method == "POST" and path_low.endswith("/job/schedule"):
            trigger_op = op
        elif method in ("GET", "POST") and "readjobstatus" in path_low:
            status_op = op
        elif method == "POST" and "readjoblog" in path_low:
            log_op = op
    return {"trigger": trigger_op, "status": status_op, "log": log_op}


async def run_and_poll_async_job(
    db: Session,
    *,
    system_name: str = "primavera_p6",
    trigger_operation_id: str | None = None,
    request_body: Any = None,
    execution_mode: str = "mock",
    poll_interval_s: float = 2.0,
    timeout_s: float = 120.0,
    call_op: Callable[[ApiOperation, dict[str, Any], Any], Awaitable[Any]] | None = None,
) -> dict[str, Any]:
    """Trigger a registered P6 async job (mock or governed live), poll status, and extract log facts."""
    ops = resolve_job_operations(db, system_name=system_name, trigger_operation_id=trigger_operation_id)
    trigger_op = ops["trigger"]
    status_op = ops["status"]
    log_op = ops["log"]

    if trigger_op is None:
        raise AsyncJobError("No async job trigger operation (e.g., /job/schedule) is registered in OpenAPI sources.")

    started = time.perf_counter()

    if execution_mode != "live" or call_op is None:
        proj_ids = []
        if isinstance(request_body, dict):
            proj_ids = request_body.get("ProjectObjectId") or []
        sim_log = (
            "Primavera P6 Scheduling Log (Simulated)\n"
            f"Projects: {proj_ids or ['simulated']}\n"
            "Number of Activities: 24\n"
            "Critical Activities: 5\n"
            "Earliest Data Date: 2026-06-01\n"
            "Latest Early Finish Date: 2026-11-18\n"
            "Invalid relationship loops\n"
            "None\n"
        )
        return {
            "job_id": "sim:1",
            "operation_id": trigger_op.operation_id,
            "endpoint_path": trigger_op.endpoint_path,
            "status": "Complete",
            "finished": True,
            "is_simulated": True,
            "seconds": round(time.perf_counter() - started, 2),
            "log": sim_log,
            "log_truncated": False,
            "facts": extract_p6_job_log_facts(sim_log),
        }

    trigger_resp = await call_op(trigger_op, {}, request_body)
    first = trigger_resp[0] if isinstance(trigger_resp, list) and trigger_resp else trigger_resp
    job_id = (first or {}).get("JobId") if isinstance(first, dict) else None
    if not job_id:
        raise AsyncJobError(f"Job trigger did not return a JobId: {trigger_resp!r}")

    status = _extract_job_status(first)
    while (
        status_op is not None
        and not TERMINAL_JOB_RE.search(status)
        and (time.perf_counter() - started) < timeout_s
    ):
        await asyncio.sleep(poll_interval_s)
        if (status_op.http_method or "").upper() == "POST":
            status_resp = await call_op(status_op, {}, {"JobId": str(job_id)})
        else:
            status_resp = await call_op(status_op, {"JobId": str(job_id)}, None)
        status = _extract_job_status(status_resp)
        if status and not TERMINAL_JOB_RE.search(status) and not RUNNING_JOB_RE.search(status):
            break

    finished = bool(TERMINAL_JOB_RE.search(status)) and not bool(FAILED_JOB_RE.search(status))
    log_text = ""
    if log_op is not None:
        try:
            log_resp = await call_op(log_op, {}, [{"JobId": str(job_id)}])
            entry = log_resp[0] if isinstance(log_resp, list) and log_resp else log_resp
            log_text = str((entry or {}).get("JobLog") or "") if isinstance(entry, dict) else str(entry or "")
        except Exception as exc:  # pragma: no cover - defensive live log fallback
            log_text = f"(the scheduling log could not be read: {exc})"

    truncated = len(log_text) > JOB_LOG_MAX_CHARS
    shown_log = log_text[:JOB_LOG_MAX_CHARS] if truncated else log_text
    return {
        "job_id": str(job_id),
        "operation_id": trigger_op.operation_id,
        "endpoint_path": trigger_op.endpoint_path,
        "status": status,
        "finished": finished,
        "is_simulated": False,
        "seconds": round(time.perf_counter() - started, 2),
        "log": shown_log,
        "log_truncated": truncated,
        "facts": extract_p6_job_log_facts(shown_log),
    }
