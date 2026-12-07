from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ApiExecutionLog
from app.db.session import get_db
from app.services.auth import resolve_request_auth
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    execute_registered_operation,
)
from app.services.validation import ValidationError

router = APIRouter(prefix="/api/execution", tags=["execution"])


class ExecuteOperationRequest(BaseModel):
    operation_id: str = Field(..., min_length=1)
    system_name: str = Field(default="primavera_p6", min_length=1)
    path_params: dict[str, Any] = Field(default_factory=dict)
    query_params: dict[str, Any] = Field(default_factory=dict)
    execution_mode: str | None = Field(default=None, pattern="^(mock|live)$")


class ExecutionLogOut(BaseModel):
    id: uuid.UUID
    system_name: str
    operation_id: str
    http_method: str
    endpoint_path: str
    execution_mode: str
    request_params: dict[str, Any]
    status_code: int | None
    duration_ms: int | None
    is_simulated: bool
    success: bool
    error_message: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


@router.post("/execute")
async def execute_operation(
    payload: ExecuteOperationRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    user_session, _, allow_env_fallback = resolve_request_auth(request, db=db)
    try:
        res = await execute_registered_operation(
            db,
            operation_id=payload.operation_id,
            system_name=payload.system_name,
            path_params=payload.path_params,
            query_params=payload.query_params,
            requested_mode=payload.execution_mode,
            user_session=user_session,
            allow_env_fallback=allow_env_fallback,
        )
    except (ValidationError, ExecutionSecurityError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ExecutionRuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {
        "execution_id": str(res.execution_id),
        "system_name": res.system_name,
        "operation_id": res.operation_id,
        "http_method": res.http_method,
        "endpoint_path": res.endpoint_path,
        "resolved_path": res.resolved_path,
        "request_url_preview": res.request_url_preview,
        "query_params": res.query_params,
        "path_params": res.path_params,
        "execution_mode": res.execution_mode,
        "is_simulated": res.is_simulated,
        "status_code": res.status_code,
        "duration_ms": res.duration_ms,
        "notice": res.notice,
        "response_data": res.response_data,
    }


@router.get("/logs", response_model=list[ExecutionLogOut])
def get_execution_logs(
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ExecutionLogOut]:
    logs = list(
        db.scalars(
            select(ApiExecutionLog).order_by(ApiExecutionLog.created_at.desc()).limit(limit)
        )
    )
    return [ExecutionLogOut.model_validate(entry) for entry in logs]
