from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiExecutionLog, ApiOperation, ApiSource
from app.db.session import SessionLocal
from app.services.analytics import (
    compute_cpm_and_whatif,
    compute_schedule_forensics,
    compute_turn_analytics,
)
from app.services.async_jobs import AsyncJobError, run_and_poll_async_job
from app.services.audit_hash import get_audit_hasher
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    _build_live_auth_headers,
    _extract_http_error_detail,
    _p6_session_manager,
    _parse_live_response_body,
    _resolve_live_base_url,
    _validate_live_base_url,
    execute_registered_operation,
)
from app.services.registry import get_operation_by_id
from app.services.retrieval import expand_business_query, search_operations_multi
from app.services.validation import ValidationError, validate_operation_and_args
from app.services.write_governance import (
    ConfirmationTokenError,
    WritePolicyError,
    propose_or_apply_write,
)

ToolProfile = Literal["basic", "review", "full"]

BASIC_MCP_TOOLS = frozenset(
    {
        "p6_discover_operations",
        "p6_get_operation_schema",
        "p6_execute_read",
        "p6_compute_analytics",
    }
)
REVIEW_MCP_TOOLS = BASIC_MCP_TOOLS | frozenset(
    {
        "p6_schedule_forensics",
        "p6_cpm_whatif",
        "p6_diagnose_runtime",
        "p6_audit_summary",
    }
)
FULL_MCP_TOOLS = REVIEW_MCP_TOOLS | frozenset(
    {
        "p6_propose_or_apply_write",
        "p6_poll_async_job",
    }
)

PROFILE_TOOL_SETS: dict[str, frozenset[str]] = {
    "basic": BASIC_MCP_TOOLS,
    "review": REVIEW_MCP_TOOLS,
    "full": FULL_MCP_TOOLS,
}

WIRE_CHAR_LIMIT = 32_000


def json_wire(payload: Any) -> str:
    """Serialize compact wire JSON capped safely for MCP tool consumers."""
    text = json.dumps(payload, separators=(",", ":"), default=str)
    if len(text) <= WIRE_CHAR_LIMIT:
        return text
    if isinstance(payload, dict) and isinstance(payload.get("response_data"), list):
        trimmed = dict(payload)
        rows = list(payload["response_data"])
        total = len(rows)
        lo, hi = 1, len(rows)
        best = json.dumps({**trimmed, "response_data": rows[:1], "truncated": True, "total_records": total}, separators=(",", ":"), default=str)
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = json.dumps(
                {**trimmed, "response_data": rows[:mid], "returned_records": mid, "total_records": total, "truncated": mid < total},
                separators=(",", ":"),
                default=str,
            )
            if len(cand) <= WIRE_CHAR_LIMIT:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best
    return json.dumps(
        {"truncated": True, "preview": text[: WIRE_CHAR_LIMIT - 80]},
        separators=(",", ":"),
        default=str,
    )


def _open_db(db_override: Session | None) -> tuple[Session, bool]:
    if db_override is not None:
        return db_override, False
    return SessionLocal(), True


def build_mcp_server(
    *,
    profile: ToolProfile | None = None,
    db_override: Session | None = None,
) -> MCPServer:
    """Create a configured MCP 2.x server exposing dynamic OpenAPI + analytics + governance tools."""
    settings = get_settings()
    active_profile = profile or settings.mcp_tool_profile
    if active_profile not in PROFILE_TOOL_SETS:
        active_profile = "basic"
    allowed = PROFILE_TOOL_SETS[active_profile]

    mcp = MCPServer(
        name="Primavera P6 Enterprise AI",
        version="0.1.0",
        instructions=(
            "Dynamic OpenAPI-backed Primavera P6 MCP server. Discover registered GET/write "
            "operations first, pass exact schema fields, and rely on computed_analytics for "
            "all EVM, schedule health, and CPM calculations."
        ),
    )

    ro_local = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
    ro_open = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)
    write_ann = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)

    if "p6_discover_operations" in allowed:

        @mcp.tool(
            name="p6_discover_operations",
            description="Hybrid semantic + FTS search over registered OpenAPI operations.",
            annotations=ro_local,
        )
        def p6_discover_operations(
            query: Annotated[str, Field(min_length=1, description="Business or endpoint search query.")],
            system_name: Annotated[str, Field(description="Registered OpenAPI system identifier.")] = "primavera_p6",
            http_method: Annotated[str | None, Field(description="Optional HTTP method filter (e.g. GET, POST).")] = None,
            limit: Annotated[int, Field(ge=1, le=20)] = 8,
        ) -> str:
            db, close_it = _open_db(db_override)
            try:
                queries = [query, *expand_business_query(query)]
                hits = search_operations_multi(
                    db,
                    queries=queries,
                    mode="hybrid",
                    system_name=system_name,
                    http_method=http_method.upper() if http_method else None,
                    limit=limit,
                )
                return json_wire(
                    {
                        "query": query,
                        "count": len(hits),
                        "operations": [
                            {
                                "operation_id": h.operation.operation_id,
                                "http_method": h.operation.http_method,
                                "endpoint_path": h.operation.endpoint_path,
                                "summary": h.operation.summary,
                                "hybrid_score": round(h.hybrid_score, 4),
                                "parameters": [p.get("name") for p in (h.operation.parameters or []) if p.get("name")][:12],
                            }
                            for h in hits
                        ],
                    }
                )
            finally:
                if close_it:
                    db.close()

    if "p6_get_operation_schema" in allowed:

        @mcp.tool(
            name="p6_get_operation_schema",
            description="Return parameter definitions, request/response JSON schemas, and learned field hints for an operation_id.",
            annotations=ro_local,
        )
        def p6_get_operation_schema(
            operation_id: Annotated[str, Field(min_length=1, description="Exact registered OpenAPI operation_id.")],
            system_name: Annotated[str, Field(description="Registered OpenAPI system identifier.")] = "primavera_p6",
        ) -> str:
            db, close_it = _open_db(db_override)
            try:
                op = get_operation_by_id(db, operation_id=operation_id, system_name=system_name)
                if op is None:
                    raise ToolError(f"Unknown operation_id '{operation_id}' in system '{system_name}'.")
                return json_wire(
                    {
                        "operation_id": op.operation_id,
                        "http_method": op.http_method,
                        "endpoint_path": op.endpoint_path,
                        "summary": op.summary,
                        "parameters": op.parameters,
                        "request_schema": op.request_schema,
                        "response_schema": op.response_schema,
                        "learned_fields": op.learned_fields,
                    }
                )
            finally:
                if close_it:
                    db.close()

    if "p6_execute_read" in allowed:

        @mcp.tool(
            name="p6_execute_read",
            description="Validate and execute a registered GET operation by operation_id (never arbitrary URLs), plus compute deterministic analytics.",
            annotations=ro_open,
        )
        async def p6_execute_read(
            operation_id: Annotated[str, Field(min_length=1, description="Exact registered GET operation_id.")],
            path_params: Annotated[dict[str, Any] | None, Field(description="OpenAPI path parameters.")] = None,
            query_params: Annotated[dict[str, Any] | None, Field(description="OpenAPI query parameters (Fields, Filter, etc.).")] = None,
            mode: Annotated[Literal["mock", "live"] | None, Field(description="Execution mode override (defaults to server setting).")] = None,
            system_name: Annotated[str, Field(description="Registered OpenAPI system identifier.")] = "primavera_p6",
        ) -> str:
            db, close_it = _open_db(db_override)
            try:
                try:
                    res = await execute_registered_operation(
                        db,
                        operation_id=operation_id,
                        system_name=system_name,
                        path_params=path_params or {},
                        query_params=query_params or {},
                        requested_mode=mode,
                    )
                except (ValidationError, ExecutionSecurityError, ExecutionRuntimeError) as exc:
                    raise ToolError(str(exc)) from exc

                analytics = compute_turn_analytics(
                    [
                        {
                            "execution": {
                                "resolved_path": res.resolved_path,
                                "response_data": res.response_data,
                            }
                        }
                    ]
                )
                return json_wire(
                    {
                        "operation_id": res.operation_id,
                        "http_method": res.http_method,
                        "resolved_path": res.resolved_path,
                        "execution_mode": res.execution_mode,
                        "is_simulated": res.is_simulated,
                        "status_code": res.status_code,
                        "duration_ms": res.duration_ms,
                        "response_data": res.response_data,
                        **({"computed_analytics": {k: v for k, v in analytics.items() if k != "interactive_dataset"}} if analytics else {}),
                    }
                )
            finally:
                if close_it:
                    db.close()

    if "p6_compute_analytics" in allowed:

        @mcp.tool(
            name="p6_compute_analytics",
            description="Run pure-Python EVM, S-curve, DCMA schedule health, forensics, and CPM risk over REST step payloads.",
            annotations=ro_local,
        )
        def p6_compute_analytics(
            steps: Annotated[list[dict[str, Any]], Field(description="List of {'resolved_path': str, 'response_data': list|dict} execution objects.")],
            include_interactive: Annotated[bool, Field(description="Whether to include sliceable UI dataset rows.")] = False,
        ) -> str:
            wrapped = [{"execution": s} for s in steps]
            res = compute_turn_analytics(wrapped) or {}
            if not include_interactive and "interactive_dataset" in res:
                res = {k: v for k, v in res.items() if k != "interactive_dataset"}
            return json_wire({"computed_analytics": res})

    if "p6_schedule_forensics" in allowed:

        @mcp.tool(
            name="p6_schedule_forensics",
            description="Compute controlling driving path, slip decomposition, redundant transitive FS links, CPLI/BEI, and update anomalies.",
            annotations=ro_local,
        )
        def p6_schedule_forensics(
            activities: Annotated[list[dict[str, Any]], Field(description="Activity REST JSON objects.")],
            relationships: Annotated[list[dict[str, Any]] | None, Field(description="Optional Relationship REST JSON objects.")] = None,
            projects: Annotated[list[dict[str, Any]] | None, Field(description="Optional Project REST JSON objects (for DataDate/MustFinishByDate).")] = None,
        ) -> str:
            res = compute_schedule_forensics(
                activities=activities,
                relationships=relationships,
                projects=projects,
            )
            return json_wire({"forensics": res or {}})

    if "p6_cpm_whatif" in allowed:

        @mcp.tool(
            name="p6_cpm_whatif",
            description="Run read-only topological CPM forward/backward pass, +slip shock what-if, and Monte Carlo PERT risk.",
            annotations=ro_local,
        )
        def p6_cpm_whatif(
            activities: Annotated[list[dict[str, Any]], Field(description="Activity REST JSON objects.")],
            relationships: Annotated[list[dict[str, Any]], Field(description="Relationship REST JSON objects.")],
            slip_activity_oid: Annotated[int | None, Field(description="Target Activity ObjectId to shock (optional).")] = None,
            slip_days: Annotated[float, Field(ge=0.0, le=365.0)] = 5.0,
            hours_per_day: Annotated[float, Field(gt=0.0, le=24.0)] = 8.0,
        ) -> str:
            res = compute_cpm_and_whatif(
                activities=activities,
                relationships=relationships,
                hours_per_day=hours_per_day,
                slip_activity_oid=slip_activity_oid,
                slip_days=slip_days,
            )
            return json_wire({"cpm_simulation": res or {}})

    if "p6_diagnose_runtime" in allowed:

        @mcp.tool(
            name="p6_diagnose_runtime",
            description="Inspect backend DB health, registered OpenAPI sources/operation counts, execution/write policy flags, and active MCP profile.",
            annotations=ro_local,
        )
        def p6_diagnose_runtime() -> str:
            db, close_it = _open_db(db_override)
            try:
                op_count = int(db.scalar(select(func.count(ApiOperation.id))) or 0)
                sources = list(db.scalars(select(ApiSource).where(ApiSource.is_active.is_(True))))
                return json_wire(
                    {
                        "mcp_profile": active_profile,
                        "registered_tools": sorted(allowed),
                        "execution_mode": settings.execution_mode,
                        "p6_live_enabled": settings.p6_live_enabled,
                        "p6_allow_writes": settings.p6_allow_writes,
                        "operation_count": op_count,
                        "sources": [
                            {"system_name": s.system_name, "display_name": s.display_name, "version": s.version}
                            for s in sources
                        ],
                    }
                )
            finally:
                if close_it:
                    db.close()

    if "p6_audit_summary" in allowed:

        @mcp.tool(
            name="p6_audit_summary",
            description="Inspect recent API execution logs with privacy-safe HMAC argument fingerprints (no plaintext sensitive params).",
            annotations=ro_local,
        )
        def p6_audit_summary(
            limit: Annotated[int, Field(ge=1, le=50)] = 15,
        ) -> str:
            db, close_it = _open_db(db_override)
            try:
                hasher = get_audit_hasher()
                rows = list(
                    db.scalars(
                        select(ApiExecutionLog).order_by(ApiExecutionLog.created_at.desc()).limit(limit)
                    )
                )
                return json_wire(
                    {
                        "count": len(rows),
                        "entries": [
                            {
                                "operation_id": r.operation_id,
                                "http_method": r.http_method,
                                "endpoint_path": r.endpoint_path,
                                "execution_mode": r.execution_mode,
                                "status_code": r.status_code,
                                "success": r.success,
                                "duration_ms": r.duration_ms,
                                "hmac_fingerprint": (
                                    (r.request_params or {}).get("hmac_fingerprint")
                                    or hasher.fingerprint(r.request_params or {})
                                ),
                                "created_at": r.created_at.isoformat() if r.created_at else None,
                            }
                            for r in rows
                        ],
                    }
                )
            finally:
                if close_it:
                    db.close()

    if "p6_propose_or_apply_write" in allowed:

        @mcp.tool(
            name="p6_propose_or_apply_write",
            description=(
                "Two-step TOCTOU-safe confirmation flow for registered mutating operations. "
                "Defaults to dry_run=True to preview plan & mint single-use confirmation_token; "
                "apply with dry_run=False requires matching token, owner, and unchanged live state."
            ),
            annotations=write_ann,
        )
        async def p6_propose_or_apply_write(
            operation_id: Annotated[str, Field(min_length=1)],
            path_params: Annotated[dict[str, Any] | None, Field(description="Path parameters.")] = None,
            query_params: Annotated[dict[str, Any] | None, Field(description="Query parameters.")] = None,
            body: Annotated[Any, Field(description="JSON request body matching OpenAPI request_schema.")] = None,
            dry_run: Annotated[bool, Field(description="Default True; set False only with a confirmation_token.")] = True,
            confirmation_token: Annotated[str | None, Field(description="Single-use token from dry_run=True.")] = None,
            confirmation_text: Annotated[str | None, Field(description="Exact text required for destructive operations.")] = None,
            preflight_operation_id: Annotated[str | None, Field(description="Optional GET operation_id to snapshot for TOCTOU guard.")] = None,
            mode: Annotated[Literal["mock", "live"] | None, Field(description="Execution mode override.")] = None,
            system_name: Annotated[str, Field(description="Registered OpenAPI system identifier.")] = "primavera_p6",
        ) -> str:
            db, close_it = _open_db(db_override)
            try:
                try:
                    res = await propose_or_apply_write(
                        db,
                        operation_id=operation_id,
                        system_name=system_name,
                        path_params=path_params,
                        query_params=query_params,
                        body=body,
                        dry_run=dry_run,
                        confirmation_token=confirmation_token,
                        confirmation_text=confirmation_text,
                        preflight_operation_id=preflight_operation_id,
                        requested_mode=mode,
                    )
                    return json_wire(res)
                except (
                    ValidationError,
                    ExecutionSecurityError,
                    ExecutionRuntimeError,
                    ConfirmationTokenError,
                    WritePolicyError,
                ) as exc:
                    raise ToolError(str(exc)) from exc
            finally:
                if close_it:
                    db.close()

    if "p6_poll_async_job" in allowed:

        @mcp.tool(
            name="p6_poll_async_job",
            description="Trigger and poll a registered P6 async job (/job/schedule -> /job/readJobStatus -> /job/readJobLog) and extract scheduling log facts.",
            annotations=write_ann,
        )
        async def p6_poll_async_job(
            request_body: Annotated[dict[str, Any] | None, Field(description="Job payload e.g. {'ProjectObjectId': [101]}.")] = None,
            trigger_operation_id: Annotated[str | None, Field(description="Optional registered POST job operation_id.")] = None,
            mode: Annotated[Literal["mock", "live"] | None, Field(description="Execution mode override.")] = None,
            system_name: Annotated[str, Field(description="Registered OpenAPI system identifier.")] = "primavera_p6",
        ) -> str:
            db, close_it = _open_db(db_override)
            try:
                eff_mode = (mode or settings.execution_mode or "mock").lower()
                if eff_mode == "live" and not settings.p6_allow_writes:
                    raise ToolError("Live async job execution requires P6_ALLOW_WRITES=true.")

                async def _call_live_job_op(op: ApiOperation, query_p: dict[str, Any], body_p: Any) -> Any:
                    import httpx

                    validated = validate_operation_and_args(
                        op, query_params=query_p, body=body_p, allow_write_methods=True
                    )
                    base_url = _resolve_live_base_url(
                        settings.p6_base_url, db=db, system_name=op.system_name
                    )
                    _validate_live_base_url(base_url)
                    headers, basic_auth = _build_live_auth_headers(op)
                    headers["Content-Type"] = "application/json"
                    cookies = (
                        await _p6_session_manager.get_cookies(base_url)
                        if settings.p6_auth_type == "session_cookie"
                        else {}
                    )
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(settings.http_timeout_seconds),
                        follow_redirects=False,
                        auth=basic_auth,
                        verify=settings.p6_verify_ssl,
                    ) as client:
                        resp = await client.request(
                            op.http_method.upper(),
                            f"{base_url.rstrip('/')}{validated.resolved_path}",
                            params=validated.query_params,
                            headers=headers,
                            cookies=cookies,
                            json=body_p,
                        )
                        if resp.is_error:
                            raise AsyncJobError(_extract_http_error_detail(resp))
                        return _parse_live_response_body(resp, validated.resolved_path)

                try:
                    res = await run_and_poll_async_job(
                        db,
                        system_name=system_name,
                        trigger_operation_id=trigger_operation_id,
                        request_body=request_body,
                        execution_mode=eff_mode,
                        call_op=_call_live_job_op if eff_mode == "live" else None,
                    )
                    return json_wire(res)
                except (AsyncJobError, ValidationError, ExecutionSecurityError) as exc:
                    raise ToolError(str(exc)) from exc
            finally:
                if close_it:
                    db.close()

    return mcp
