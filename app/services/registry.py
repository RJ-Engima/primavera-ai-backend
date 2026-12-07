from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import ApiOperation, ApiSource


def list_sources(db: Session) -> list[ApiSource]:
    return list(db.scalars(select(ApiSource).order_by(ApiSource.updated_at.desc())))


def list_operations(
    db: Session,
    *,
    system_name: str | None = None,
    http_method: str | None = None,
    tag: str | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[ApiOperation], int]:
    stmt = select(ApiOperation)
    count_stmt = select(func.count(ApiOperation.id))

    filters = []
    if system_name:
        filters.append(ApiOperation.system_name == system_name)
    if http_method:
        filters.append(ApiOperation.http_method == http_method.upper())
    if tag:
        filters.append(ApiOperation.tags.contains([tag]))
    if q and q.strip():
        term = f"%{q.strip()}%"
        filters.append(
            or_(
                ApiOperation.operation_id.ilike(term),
                ApiOperation.endpoint_path.ilike(term),
                ApiOperation.summary.ilike(term),
                ApiOperation.description.ilike(term),
            )
        )

    for flt in filters:
        stmt = stmt.where(flt)
        count_stmt = count_stmt.where(flt)

    total = db.scalar(count_stmt) or 0
    items = list(
        db.scalars(
            stmt.order_by(ApiOperation.endpoint_path.asc(), ApiOperation.http_method.asc())
            .offset(offset)
            .limit(limit)
        )
    )
    return items, int(total)


def get_operation_by_pk(db: Session, op_pk: uuid.UUID) -> ApiOperation | None:
    return db.scalar(select(ApiOperation).where(ApiOperation.id == op_pk))


def get_operation_by_id(
    db: Session, *, operation_id: str, system_name: str | None = None
) -> ApiOperation | None:
    stmt = select(ApiOperation).where(ApiOperation.operation_id == operation_id)
    if system_name:
        stmt = stmt.where(ApiOperation.system_name == system_name)
    return db.scalar(stmt)


def get_registry_stats(db: Session, *, system_name: str | None = None) -> dict[str, Any]:
    stmt = select(ApiOperation.http_method, func.count(ApiOperation.id)).group_by(
        ApiOperation.http_method
    )
    if system_name:
        stmt = stmt.where(ApiOperation.system_name == system_name)

    method_counts = {method: int(cnt) for method, cnt in db.execute(stmt).all()}

    tag_stmt = select(ApiOperation.tags)
    if system_name:
        tag_stmt = tag_stmt.where(ApiOperation.system_name == system_name)
    tag_counts: dict[str, int] = {}
    for (tags,) in db.execute(tag_stmt).all():
        for t in tags or []:
            tag_counts[t] = tag_counts.get(t, 0) + 1

    sorted_tags = [
        {"name": name, "count": cnt}
        for name, cnt in sorted(tag_counts.items(), key=lambda x: (-x[1], x[0]))
    ]
    return {
        "total_operations": sum(method_counts.values()),
        "method_counts": method_counts,
        "tags": sorted_tags,
    }
