from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.registry import (
    ApiOperationDetailOut,
    ApiOperationSummaryOut,
    OperationsListResponse,
    RegistryStatsOut,
)
from app.services.registry import get_operation_by_pk, get_registry_stats, list_operations

router = APIRouter(prefix="/api/operations", tags=["operations"])


@router.get("", response_model=OperationsListResponse)
def get_operations(
    system_name: str | None = Query(default=None),
    http_method: str | None = Query(default=None),
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> OperationsListResponse:
    items, total = list_operations(
        db,
        system_name=system_name,
        http_method=http_method,
        tag=tag,
        q=q,
        limit=limit,
        offset=offset,
    )
    summaries = [
        ApiOperationSummaryOut(
            id=op.id,
            source_id=op.source_id,
            system_name=op.system_name,
            operation_id=op.operation_id,
            http_method=op.http_method,
            endpoint_path=op.endpoint_path,
            summary=op.summary,
            description=op.description,
            tags=op.tags or [],
            parameter_count=len(op.parameters or []),
            has_auth_header=bool((op.security or {}).get("auth_headers")),
        )
        for op in items
    ]
    return OperationsListResponse(items=summaries, total=total, limit=limit, offset=offset)


@router.get("/stats", response_model=RegistryStatsOut)
def operations_stats(
    system_name: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> RegistryStatsOut:
    return RegistryStatsOut(**get_registry_stats(db, system_name=system_name))


@router.get("/{op_pk}", response_model=ApiOperationDetailOut)
def get_operation_detail(
    op_pk: uuid.UUID,
    db: Session = Depends(get_db),
) -> ApiOperationDetailOut:
    op = get_operation_by_pk(db, op_pk)
    if op is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Operation not found.")
    return ApiOperationDetailOut.model_validate(op)
