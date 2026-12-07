from __future__ import annotations

import pytest

from app.db.session import SessionLocal
from app.services.openapi_parser import build_operation_search_text
from app.services.retrieval import (
    expand_business_query,
    search_operations,
    search_operations_multi,
)


def test_hybrid_search_returns_relevant_p6_operations() -> None:
    with SessionLocal() as db:
        hits = search_operations(
            db,
            query="Show me all projects.",
            mode="hybrid",
            system_name="primavera_p6",
            http_method="GET",
            limit=5,
        )
    if not hits:
        pytest.skip("No primavera_p6 operations/embeddings loaded in test DB")
    top_ids = [h.operation.operation_id for h in hits]
    assert any("project" in oid.lower() for oid in top_ids)
    assert all(0.0 <= h.hybrid_score <= 1.0 for h in hits)


def test_keyword_and_semantic_modes_work() -> None:
    with SessionLocal() as db:
        kw_hits = search_operations(
            db,
            query="Find project calendars",
            mode="keyword",
            system_name="primavera_p6",
            http_method="GET",
            limit=5,
        )
        sem_hits = search_operations(
            db,
            query="Find project calendars",
            mode="semantic",
            system_name="primavera_p6",
            http_method="GET",
            limit=5,
        )
    if not kw_hits or not sem_hits:
        pytest.skip("No primavera_p6 operations/embeddings loaded in test DB")
    assert any("calendar" in h.operation.endpoint_path.lower() for h in kw_hits)
    assert any("calendar" in h.operation.endpoint_path.lower() for h in sem_hits)


def test_business_query_expansion_and_schema_field_indexing() -> None:
    doc = build_operation_search_text(
        system_name="primavera_p6",
        operation_id="getProject",
        http_method="GET",
        endpoint_path="/project",
        summary="Read Projects",
        description="Reads Project objects.",
        tags=["Project"],
        parameters=[],
        response_schema={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ObjectId": {"type": "integer"},
                    "PlannedTotalCost": {"type": "number"},
                    "PlannedDuration": {"type": "number"},
                },
            },
        },
    )
    assert "PlannedTotalCost (Planned Total Cost)" in doc
    assert "PlannedDuration (Planned Duration)" in doc

    expansions = expand_business_query("what's the estimation of this project?")
    assert expansions
    assert "cost" in expansions[0] and "duration" in expansions[0]

    with SessionLocal() as db:
        hits = search_operations_multi(
            db,
            queries=["what's the estimation of this project?", *expansions],
            system_name="primavera_p6",
            http_method="GET",
            limit=8,
        )
    if not hits:
        pytest.skip("No primavera_p6 operations/embeddings loaded in test DB")
    paths = [h.operation.endpoint_path.lower() for h in hits]
    assert any("project" in p or "cost" in p or "expense" in p or "resource" in p for p in paths)
