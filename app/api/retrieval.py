from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiEmbedding, ApiOperation
from app.db.session import get_db
from app.services.embeddings import sync_operation_embeddings
from app.services.retrieval import search_operations

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])


class SyncEmbeddingsRequest(BaseModel):
    source_id: uuid.UUID | None = None
    system_name: str | None = None
    force: bool = False


class SearchHitOut(BaseModel):
    id: uuid.UUID
    system_name: str
    operation_id: str
    http_method: str
    endpoint_path: str
    summary: str | None
    description: str | None
    tags: list[str]
    semantic_score: float
    keyword_score: float
    hybrid_score: float
    matched_by: list[str]


class RetrievalSearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SearchHitOut]


@router.get("/status")
def embedding_status(
    system_name: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    op_count_stmt = select(func.count(ApiOperation.id))
    emb_count_stmt = select(func.count(ApiEmbedding.id)).where(
        ApiEmbedding.model_name == settings.embedding_model
    )
    if system_name:
        op_count_stmt = op_count_stmt.where(ApiOperation.system_name == system_name)
        emb_count_stmt = emb_count_stmt.where(ApiEmbedding.system_name == system_name)

    total_ops = int(db.scalar(op_count_stmt) or 0)
    total_embs = int(db.scalar(emb_count_stmt) or 0)
    return {
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "total_operations": total_ops,
        "embedded_operations": total_embs,
        "in_sync": total_ops > 0 and total_embs >= total_ops,
    }


@router.post("/sync-embeddings")
def sync_embeddings_endpoint(
    payload: SyncEmbeddingsRequest = SyncEmbeddingsRequest(),
    db: Session = Depends(get_db),
) -> dict:
    return sync_operation_embeddings(
        db,
        source_id=payload.source_id,
        system_name=payload.system_name,
        force=payload.force,
    )


@router.get("/search", response_model=RetrievalSearchResponse)
def search_registry_hybrid(
    q: str = Query(..., min_length=1),
    mode: Literal["hybrid", "semantic", "keyword"] = Query(default="hybrid"),
    system_name: str | None = Query(default=None),
    http_method: str | None = Query(default=None),
    limit: int = Query(default=8, ge=1, le=30),
    db: Session = Depends(get_db),
) -> RetrievalSearchResponse:
    hits = search_operations(
        db,
        query=q,
        mode=mode,
        system_name=system_name,
        http_method=http_method,
        limit=limit,
    )
    return RetrievalSearchResponse(
        query=q,
        mode=mode,
        results=[
            SearchHitOut(
                id=h.operation.id,
                system_name=h.operation.system_name,
                operation_id=h.operation.operation_id,
                http_method=h.operation.http_method,
                endpoint_path=h.operation.endpoint_path,
                summary=h.operation.summary,
                description=h.operation.description,
                tags=h.operation.tags or [],
                semantic_score=h.semantic_score,
                keyword_score=h.keyword_score,
                hybrid_score=h.hybrid_score,
                matched_by=h.matched_by,
            )
            for h in hits
        ],
    )
