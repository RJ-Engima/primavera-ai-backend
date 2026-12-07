from __future__ import annotations

import uuid
from functools import lru_cache
from typing import Iterable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiEmbedding, ApiOperation
from app.services.openapi_parser import build_operation_search_text


class EmbeddingError(RuntimeError):
    """Raised when generating embeddings fails."""


@lru_cache(maxsize=2)
def _get_fastembed_model(model_name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embedding vectors using the configured EMBEDDING_PROVIDER."""
    if not texts:
        return []

    settings = get_settings()
    provider = settings.embedding_provider

    if provider == "fastembed_local":
        model = _get_fastembed_model(settings.embedding_model)
        return [vec.tolist() for vec in model.embed(texts)]

    if provider in ("openai", "openai_compatible"):
        from openai import OpenAI

        api_key = settings.embedding_api_key or settings.openai_api_key or settings.resolved_ai_api_key
        if not api_key:
            raise EmbeddingError("Missing API key for OpenAI/OpenAI-compatible embeddings.")
        client = OpenAI(
            api_key=api_key,
            base_url=settings.embedding_base_url or None,
        )
        resp = client.embeddings.create(model=settings.embedding_model, input=texts)
        return [item.embedding for item in resp.data]

    if provider == "gemini":
        from google import genai

        api_key = settings.embedding_api_key or settings.gemini_api_key or settings.resolved_ai_api_key
        if not api_key:
            raise EmbeddingError("Missing API key for Gemini embeddings.")
        client = genai.Client(api_key=api_key)
        vectors: list[list[float]] = []
        for t in texts:
            res = client.models.embed_content(model=settings.embedding_model, contents=t)
            vectors.append(list(res.embeddings[0].values))
        return vectors

    raise EmbeddingError(f"Unsupported embedding provider: {provider}")


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def _chunks(seq: list[ApiOperation], size: int) -> Iterable[list[ApiOperation]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def sync_operation_embeddings(
    db: Session,
    *,
    source_id: uuid.UUID | None = None,
    system_name: str | None = None,
    force: bool = False,
) -> dict[str, int | str]:
    """Generate and upsert pgvector embeddings for stored API operations."""
    settings = get_settings()
    model_name = settings.embedding_model

    stmt = select(ApiOperation)
    if source_id is not None:
        stmt = stmt.where(ApiOperation.source_id == source_id)
    if system_name:
        stmt = stmt.where(ApiOperation.system_name == system_name)

    operations = list(db.scalars(stmt.order_by(ApiOperation.endpoint_path.asc())))
    if not operations:
        return {"model_name": model_name, "total": 0, "embedded": 0, "skipped": 0}

    existing_by_op = {
        emb.operation_pk: emb
        for emb in db.scalars(
            select(ApiEmbedding).where(
                ApiEmbedding.model_name == model_name,
                ApiEmbedding.operation_pk.in_([op.id for op in operations]),
            )
        )
    }

    to_embed: list[tuple[ApiOperation, str]] = []
    skipped = 0
    for op in operations:
        doc_text = build_operation_search_text(
            system_name=op.system_name,
            operation_id=op.operation_id,
            http_method=op.http_method,
            endpoint_path=op.endpoint_path,
            summary=op.summary,
            description=op.description,
            tags=op.tags or [],
            parameters=op.parameters or [],
            response_schema=op.response_schema,
        )
        existing = existing_by_op.get(op.id)
        if not force and existing is not None and existing.document_text == doc_text:
            skipped += 1
            continue
        op.search_vector = func.to_tsvector("english", doc_text)
        to_embed.append((op, doc_text))

    embedded = 0
    for batch_start in range(0, len(to_embed), 64):
        batch = to_embed[batch_start : batch_start + 64]
        vectors = embed_texts([doc for _, doc in batch])
        for (op, doc_text), vec in zip(batch, vectors, strict=True):
            existing = existing_by_op.get(op.id)
            if existing is not None:
                existing.system_name = op.system_name
                existing.operation_id = op.operation_id
                existing.dimensions = len(vec)
                existing.document_text = doc_text
                existing.embedding = vec
            else:
                db.add(
                    ApiEmbedding(
                        id=uuid.uuid4(),
                        operation_pk=op.id,
                        system_name=op.system_name,
                        operation_id=op.operation_id,
                        model_name=model_name,
                        dimensions=len(vec),
                        document_text=doc_text,
                        embedding=vec,
                    )
                )
            embedded += 1
        db.flush()

    db.commit()
    return {
        "model_name": model_name,
        "total": len(operations),
        "embedded": embedded,
        "skipped": skipped,
    }
