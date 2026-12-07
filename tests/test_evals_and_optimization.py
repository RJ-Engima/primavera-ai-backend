from __future__ import annotations

import json
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.models import ApiOperation
from app.db.session import SessionLocal
from app.main import app
from app.services import ai_provider, routing
from app.services.context_manager import estimate_tokens
from app.services.evals import run_deterministic_eval_suite
from app.services.execution import _record_learned_fields
from app.services.orchestration import (
    SELECTION_SYSTEM_PROMPT,
    _extract_response_field_info,
    _format_candidates_for_llm,
)
from app.services.retrieval import RetrievedOperation


def test_progressive_hydration_and_compact_prompt_budget() -> None:
    ops: list[RetrievedOperation] = []
    for i in range(8):
        op = ApiOperation(
            id=uuid.uuid4(),
            source_id=uuid.uuid4(),
            system_name="primavera_p6",
            operation_id=f"getOp{i}",
            http_method="GET",
            endpoint_path=f"/entity{i}",
            summary=f"Read Entity {i}",
            description="Long description " * 8,
            parameters=[
                {
                    "name": "Filter",
                    "in": "query",
                    "required": False,
                    "description": "Supported Filter Operators - :gt:, :lt:, :eq:, :gte:, :lte:, :and:, :or:",
                    "schema": {"type": "string"},
                },
                {"name": "Fields", "in": "query", "required": True, "schema": {"type": "string"}},
            ],
            response_schema={
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ObjectId": {"type": "integer"},
                        "Name": {"type": "string"},
                        "SummaryPlannedCost": {"type": "number"},
                        **{f"ExtraCol{j}": {"type": "string"} for j in range(30)},
                    },
                },
            },
            security={},
            tags=[],
            raw_definition={},
        )
        ops.append(RetrievedOperation(op, 0.9 - i * 0.05, 0.8, 0.85, ["semantic"]))

    formatted = _format_candidates_for_llm(ops, query_hint="estimation cost")
    assert len(formatted) == 8
    # First 4 are hydrated with compact fields; 5-8 are stubs
    assert "_stub" not in formatted[0]
    assert "ObjectId:int" in formatted[0]["fields"]
    assert "SummaryPlannedCost:num" in formatted[0]["fields"]
    assert formatted[0]["params"] == "Filter?,Fields*"
    assert formatted[4]["_stub"] is True
    assert "fields" not in formatted[4]

    total_base_tokens = estimate_tokens(SELECTION_SYSTEM_PROMPT) + estimate_tokens(
        json.dumps(formatted, separators=(",", ":"))
    )
    assert total_base_tokens < 1600


def test_learned_fields_capture_and_surfacing() -> None:
    with SessionLocal() as db:
        parent_op = ApiOperation(
            id=uuid.uuid4(),
            source_id=uuid.uuid4(),
            system_name="temp_learned_test",
            operation_id="getTempWidget",
            http_method="GET",
            endpoint_path="/tempWidget",
            summary="Read TempWidget",
            parameters=[],
            response_schema=None,
            security={},
            tags=[],
            raw_definition={},
        )
        fields_op = ApiOperation(
            id=uuid.uuid4(),
            source_id=parent_op.source_id,
            system_name="temp_learned_test",
            operation_id="getTempWidgetFields",
            http_method="GET",
            endpoint_path="/tempWidget/fields",
            summary="Read TempWidget Fields",
            parameters=[],
            response_schema=None,
            security={},
            tags=[],
            raw_definition={},
        )
        # Cannot insert without existing ApiSource FK unless using existing source; test in-memory directly
        _record_learned_fields(
            db,
            operation=parent_op,
            resolved_path="/tempWidget",
            response_data=[{"ObjectId": 1, "CustomBudget": 5000, "Name": "Widget A"}],
        )
        assert parent_op.learned_fields is not None
        assert "CustomBudget" in parent_op.learned_fields["fields"]
        extracted, _ = _extract_response_field_info(parent_op, query_hint="budget")
        assert "CustomBudget" in extracted


def test_difficulty_routing_stays_local_by_default(monkeypatch) -> None:
    s = Settings(
        ai_default_profile="local",
        ai_provider="groq",
        ai_api_key="gsk_dummy",
        ollama_model="qwen3.5:9b",
        ollama_fast_model="qwen3.5:9b",
        ollama_complex_model="gemma4:12b-mlx",
        ai_difficulty_routing=True,
    )
    monkeypatch.setattr(routing, "get_settings", lambda: s)

    d1, _ = routing.classify_request_difficulty("Hi!")
    assert d1 == "trivial"
    r1 = routing.route_ai_target(profile="auto", difficulty=d1, reason="test")
    assert r1.target.profile == "local"
    assert r1.target.model == "qwen3.5:9b"

    d2, _ = routing.classify_request_difficulty(
        "What is the estimation of project MFG00772?",
        has_expansions=True,
    )
    assert d2 == "complex"
    r2 = routing.route_ai_target(profile="auto", difficulty=d2, reason="test")
    assert r2.target.profile == "local"
    assert r2.target.model == "gemma4:12b-mlx"


@pytest.mark.asyncio
async def test_ollama_provider_records_real_token_counts(monkeypatch) -> None:
    s = Settings(
        ai_default_profile="local",
        ollama_model="qwen3.5:9b",
        ollama_base_url="http://localhost:11434",
        ollama_think=False,
    )
    monkeypatch.setattr(ai_provider, "get_settings", lambda: s)

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            req = httpx.Request("POST", url)
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": '{"intent_summary":"Greet","action":"chat","conversational_reply":"Hi"}'
                    },
                    "prompt_eval_count": 312,
                    "eval_count": 24,
                },
                request=req,
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    res = await ai_provider.select_operation_with_llm(system_prompt="SYS", user_prompt="Hi")
    assert res.token_source == "provider"
    assert res.estimated_input_tokens == 312
    assert res.estimated_output_tokens == 24


def test_deterministic_golden_eval_suite_and_endpoint() -> None:
    with SessionLocal() as db:
        report = run_deterministic_eval_suite(db, system_name="primavera_p6", persist=False)
    assert report["total_cases"] == 15
    assert report["pass_rate"] == 100
    assert report["avg_tokens_per_case"] < 1600

    resp = TestClient(app).get("/api/settings/evals")
    assert resp.status_code == 200
    assert len(resp.json()["cases"]) == 15


def test_analytical_sizing_fields_and_highlights_surface_cleanly() -> None:
    from app.services.orchestration import _build_analytical_highlights, _extract_response_field_info
    from app.services.retrieval import expand_business_query
    from app.services.registry import get_operation_by_id

    exp = expand_business_query("find the biggest project")
    assert exp
    hint = " ".join(["find the biggest project", *exp])

    with SessionLocal() as db:
        proj_op = get_operation_by_id(db, operation_id="getProject", system_name="primavera_p6")
    assert proj_op is not None
    fields, _ = _extract_response_field_info(proj_op, query_hint=hint)
    assert any(
        f in fields
        for f in (
            "SummaryPlannedCost",
            "SummaryAtCompletionTotalCost",
            "CurrentBudget",
            "SummaryPlannedDuration",
            "SummaryCompletedActivityCount",
        )
    )

    sample_rows = [
        {"Id": f"P{i}", "Name": f"Proj {i}", "ObjectId": i, "SummaryPlannedCost": i * 100.0}
        for i in range(1, 35)
    ]
    highlights = _build_analytical_highlights(sample_rows)
    assert highlights is not None
    assert "SummaryPlannedCost" in highlights
    assert highlights["SummaryPlannedCost"]["top"][0]["Id"] == "P34"


def test_learned_constraints_capture_surface_and_enforce() -> None:
    import pytest
    from app.services.execution import _record_learned_constraints
    from app.services.orchestration import _format_candidates_for_llm
    from app.services.registry import get_operation_by_id
    from app.services.retrieval import RetrievedOperation
    from app.services.validation import ValidationError, validate_operation_and_args

    with SessionLocal() as db:
        proj_op = get_operation_by_id(db, operation_id="getProject", system_name="primavera_p6")
        assert proj_op is not None
        orig_learned = dict(proj_op.learned_fields or {})
        try:
            _record_learned_constraints(
                db,
                operation=proj_op,
                error_msg="HTTP 400 Bad Request on /project: Field FinishDate is not allowed in an order by clause.",
            )
            _record_learned_constraints(
                db,
                operation=proj_op,
                error_msg="HTTP 400 Bad Request on /project: Field FinishDate is not allowed in a where clause.",
            )
            assert "FinishDate" in (proj_op.learned_fields or {}).get("disallowed_order_by", [])
            assert "FinishDate" in (proj_op.learned_fields or {}).get("disallowed_filter", [])

            formatted = _format_candidates_for_llm(
                [
                    RetrievedOperation(
                        operation=proj_op,
                        semantic_score=0.9,
                        keyword_score=0.9,
                        hybrid_score=0.9,
                        matched_by=["semantic"],
                    )
                ]
            )
            assert "FinishDate" in (formatted[0].get("constraints") or {}).get("no_order_by", [])
            assert "FinishDate" in (formatted[0].get("constraints") or {}).get("no_filter", [])

            plan = validate_operation_and_args(
                proj_op,
                query_params={"Fields": "Id,Name,FinishDate", "OrderBy": "FinishDate"},
            )
            assert "OrderBy" not in plan.query_params
            assert any("OrderBy" in w for w in plan.warnings)

            with pytest.raises(ValidationError, match="where clause"):
                validate_operation_and_args(
                    proj_op,
                    query_params={"Fields": "Id,Name", "Filter": "FinishDate :lt: '2025-01-01'"},
                )
        finally:
            proj_op.learned_fields = orig_learned or None
            db.rollback()


def test_brief_shaping_and_binary_fit_budget() -> None:
    import json
    from app.services.orchestration import _fit_explain_payload, _shape_brief_data

    sparse_rows = [
        {
            "ObjectId": i,
            "Id": f"PRJ-{i:03d}",
            "Name": f"Capital Improvement Program Item {i} " + ("x" * 90),
            "Status": "Active",
            "EmptyStr": "",
            "NullField": None,
            "ZeroCount": 0,
            "FalseFlag": False,
        }
        for i in range(60)
    ]
    brief = _shape_brief_data(sparse_rows)
    assert "NullField" not in brief[0]
    assert "EmptyStr" not in brief[0]
    assert brief[0]["ZeroCount"] == 0
    assert brief[0]["FalseFlag"] is False

    payload = {
        "user_request": "List all projects",
        "conversation_summary": {},
        "steps": [
            {
                "operation_id": "getProject",
                "response_data": brief,
                "total_records": len(brief),
            }
        ],
    }
    fitted_json = _fit_explain_payload(payload, max_chars=2400)
    assert len(fitted_json) <= 2400
    parsed = json.loads(fitted_json)  # Always intact, valid JSON (never sliced mid-string)
    step0 = parsed["steps"][0]
    assert 1 <= step0["returned_records"] < 60
    assert "Showing" in step0["note"]


def test_declarative_playbooks_bind_dynamically_and_stay_under_budget() -> None:
    from app.services.orchestration import _retrieve_candidates
    from app.services.playbooks import resolve_playbook_for_query

    with SessionLocal() as db:
        for query, expected_id in (
            ("find the biggest project", "project_sizing_comparison"),
            ("what is the estimation of this project?", "project_estimation_cost"),
            ("run a schedule health check for MFG00772", "schedule_quality_health"),
        ):
            cands = _retrieve_candidates(db, query=query, system_name="primavera_p6")
            pb = resolve_playbook_for_query(
                db,
                query=query,
                system_name="primavera_p6",
                candidates=cands,
            )
            assert pb is not None
            assert pb.playbook_id == expected_id
            assert pb.steps
            assert all(step["fields"] for step in pb.steps)
            assert pb.explainer_guide
