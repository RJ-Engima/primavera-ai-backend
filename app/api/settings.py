from __future__ import annotations

import inspect
from datetime import datetime, timezone
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiExecutionLog, Conversation, LlmCallLog, Message
from app.db.session import get_db
from app.schemas.registry import RuntimeStatusOut
from app.services.auth import resolve_request_auth
from app.services.evals import (
    list_eval_runs,
    list_golden_eval_cases,
    run_deterministic_eval_suite,
    run_llm_eval_suite,
)
from app.services.observability import build_metrics_dashboard
from app.services.mcp_tools import ToolProfile, build_mcp_server
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    test_p6_session_connection,
)

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("/status", response_model=RuntimeStatusOut)
def get_runtime_status(request: Request, db: Session = Depends(get_db)) -> RuntimeStatusOut:
    settings = get_settings()
    user_session, is_mock_guest, allow_env_fallback = resolve_request_auth(request, db=db)
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    env_creds_ok = bool(settings.p6_auth_token.strip()) or bool(
        settings.p6_bearer_token.strip()
    ) or bool(settings.p6_username.strip() and settings.p6_password.strip())

    if user_session is not None:
        live_ready = bool(settings.p6_live_enabled and settings.p6_base_url.strip())
        creds_ok = True
        exec_mode = "live" if live_ready else "mock"
        auth_mode = "p6_user"
    elif not allow_env_fallback:
        live_ready = False
        creds_ok = False
        exec_mode = "mock"
        auth_mode = "mock_guest" if is_mock_guest else "unauthenticated"
    else:
        live_ready = settings.live_p6_ready
        creds_ok = env_creds_ok
        exec_mode = settings.default_execution_mode
        auth_mode = "unauthenticated"

    return RuntimeStatusOut(
        ai_provider=settings.ai_provider,
        ai_model=settings.ai_model,
        ai_key_configured=bool(settings.resolved_ai_api_key.strip()),
        default_ai_profile=(
            "local"
            if not settings.ai_third_party_enabled
            else (settings.ai_default_profile if settings.local_ai_configured else "cloud")
        ),
        ai_third_party_enabled=settings.ai_third_party_enabled,
        cloud_ai_configured=settings.cloud_ai_configured,
        local_ai_configured=settings.local_ai_configured,
        ollama_model=settings.ollama_model,
        ai_auto_fallback_local=settings.ai_auto_fallback_local,
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        execution_mode=exec_mode,
        live_p6_enabled=settings.p6_live_enabled,
        live_p6_ready=live_ready,
        p6_base_url_configured=bool(settings.p6_base_url.strip()),
        p6_auth_type=settings.p6_auth_type,
        p6_database_configured=bool(
            (user_session.database_name if user_session else settings.p6_database_name).strip()
        ),
        p6_credentials_configured=creds_ok,
        user_authenticated=user_session is not None,
        auth_mode=auth_mode,
        auth_username=user_session.username if user_session else None,
        auth_database_name=(user_session.database_name or None) if user_session else None,
        default_openapi_url=settings.default_openapi_url,
        database_connected=db_ok,
    )


@router.post("/test-p6-connection")
async def test_p6_connection(request: Request, db: Session = Depends(get_db)) -> dict:
    user_session, _, allow_env_fallback = resolve_request_auth(request, db=db)
    try:
        return await test_p6_session_connection(
            db=db,
            user_session=user_session,
            allow_env_fallback=allow_env_fallback,
        )
    except ExecutionSecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ExecutionRuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get("/llm-logs")
def get_llm_call_logs(
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[dict]:
    logs = list(
        db.scalars(select(LlmCallLog).order_by(LlmCallLog.created_at.desc()).limit(limit))
    )
    return [
        {
            "id": str(entry.id),
            "conversation_id": str(entry.conversation_id) if entry.conversation_id else None,
            "provider": entry.provider,
            "model": entry.model,
            "purpose": entry.purpose,
            "message_count": entry.message_count,
            "estimated_input_tokens": entry.estimated_input_tokens,
            "estimated_output_tokens": entry.estimated_output_tokens,
            "summary_version": entry.summary_version,
            "tool_calls": entry.tool_calls,
            "tool_status": entry.tool_status,
            "retry_count": entry.retry_count,
            "error_message": entry.error_message,
            "duration_ms": entry.duration_ms,
            "created_at": entry.created_at.isoformat() if entry.created_at else None,
        }
        for entry in logs
    ]


@router.get("/study-export")
def export_study_traces(
    conversation_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict:
    """Export full conversation, planner decision, LLM telemetry, and API execution traces (no secrets)."""
    if conversation_id is not None:
        conv = db.get(Conversation, conversation_id)
        convs = [conv] if conv is not None else []
    else:
        convs = list(
            db.scalars(
                select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit)
            )
        )

    conv_ids = [c.id for c in convs]
    exported_convs = []
    for c in convs:
        msgs = list(
            db.scalars(
                select(Message)
                .where(Message.conversation_id == c.id)
                .order_by(Message.created_at.asc())
            )
        )
        exported_convs.append(
            {
                "id": str(c.id),
                "title": c.title,
                "system_name": c.system_name,
                "summary_version": c.summary_version,
                "summary_json": c.summary_json,
                "created_at": c.created_at.isoformat() if c.created_at else None,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
                "messages": [
                    {
                        "id": str(m.id),
                        "role": m.role,
                        "content": m.content,
                        "metadata_json": m.metadata_json,
                        "created_at": m.created_at.isoformat() if m.created_at else None,
                    }
                    for m in msgs
                ],
            }
        )

    exec_stmt = select(ApiExecutionLog).order_by(ApiExecutionLog.created_at.desc())
    llm_stmt = select(LlmCallLog).order_by(LlmCallLog.created_at.desc())
    if conv_ids:
        exec_stmt = exec_stmt.where(ApiExecutionLog.conversation_id.in_(conv_ids))
        llm_stmt = llm_stmt.where(LlmCallLog.conversation_id.in_(conv_ids))
    else:
        exec_stmt = exec_stmt.limit(limit * 4)
        llm_stmt = llm_stmt.limit(limit * 4)

    exec_logs = list(db.scalars(exec_stmt))
    llm_logs = list(db.scalars(llm_stmt))

    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "conversation_count": len(exported_convs),
        "conversations": exported_convs,
        "api_execution_logs": [
            {
                "id": str(entry.id),
                "conversation_id": str(entry.conversation_id) if entry.conversation_id else None,
                "operation_id": entry.operation_id,
                "http_method": entry.http_method,
                "endpoint_path": entry.endpoint_path,
                "execution_mode": entry.execution_mode,
                "request_params": entry.request_params,
                "status_code": entry.status_code,
                "duration_ms": entry.duration_ms,
                "is_simulated": entry.is_simulated,
                "success": entry.success,
                "error_message": entry.error_message,
                "response_summary": entry.response_summary,
                "created_at": entry.created_at.isoformat() if entry.created_at else None,
            }
            for entry in exec_logs
        ],
        "llm_call_logs": [
            {
                "id": str(entry.id),
                "conversation_id": str(entry.conversation_id) if entry.conversation_id else None,
                "provider": entry.provider,
                "model": entry.model,
                "purpose": entry.purpose,
                "message_count": entry.message_count,
                "estimated_input_tokens": entry.estimated_input_tokens,
                "estimated_output_tokens": entry.estimated_output_tokens,
                "summary_version": entry.summary_version,
                "tool_calls": entry.tool_calls,
                "tool_status": entry.tool_status,
                "retry_count": entry.retry_count,
                "error_message": entry.error_message,
                "duration_ms": entry.duration_ms,
                "created_at": entry.created_at.isoformat() if entry.created_at else None,
            }
            for entry in llm_logs
        ],
    }


@router.get("/metrics")
def get_observability_metrics(
    conversation_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict:
    """Return aggregated token, context-usage, latency, and turn-waterfall metrics for the Traces UI."""
    return build_metrics_dashboard(db, conversation_id=conversation_id, limit=limit)


class RunEvalRequest(BaseModel):
    mode: str = Field(default="deterministic", pattern="^(deterministic|llm_e2e)$")
    profile: str = Field(default="local", pattern="^(auto|cloud|local)$")
    limit: int = Field(default=6, ge=1, le=50)


@router.get("/evals")
def get_golden_eval_history(
    limit: int = Query(default=15, ge=1, le=50),
    db: Session = Depends(get_db),
) -> dict:
    """Return Golden Eval benchmark definitions and persisted historical eval runs."""
    return {
        "cases": list_golden_eval_cases(),
        "runs": list_eval_runs(db, limit=limit),
    }


@router.post("/evals/run")
async def execute_golden_eval(
    payload: RunEvalRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Run deterministic offline checks or end-to-end local LLM Golden Eval cases and persist results."""
    settings = get_settings()
    if payload.mode == "llm_e2e":
        return await run_llm_eval_suite(
            db,
            system_name=settings.default_system_name,
            ai_profile=payload.profile,
            limit=payload.limit,
        )
    return run_deterministic_eval_suite(
        db,
        system_name=settings.default_system_name,
        persist=True,
    )


@router.get("/mcp-tools")
async def list_registered_mcp_tools(
    profile: ToolProfile = Query(default="basic"),
) -> dict:
    """List MCP 2.x tools and ToolAnnotations exposed for the requested profile tier."""
    settings = get_settings()
    server = build_mcp_server(profile=profile)
    raw_tools = server.list_tools() if callable(getattr(server, "list_tools", None)) else []
    tools = await raw_tools if inspect.isawaitable(raw_tools) else raw_tools
    return {
        "profile": profile,
        "p6_allow_writes": settings.p6_allow_writes,
        "tool_count": len(tools),
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "annotations": t.annotations.model_dump(by_alias=True) if t.annotations else None,
            }
            for t in tools
        ],
    }
