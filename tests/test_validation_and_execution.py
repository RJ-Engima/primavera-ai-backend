from __future__ import annotations

import uuid

import pytest

from app.db.models import ApiOperation
from app.db.session import SessionLocal
from app.services.execution import (
    ExecutionSecurityError,
    _validate_live_base_url,
    execute_registered_operation,
)
from app.services.validation import ValidationError, validate_operation_and_args


def _sample_get_operation() -> ApiOperation:
    return ApiOperation(
        id=uuid.uuid4(),
        source_id=uuid.uuid4(),
        system_name="primavera_p6",
        operation_id="getSampleProjects",
        http_method="GET",
        endpoint_path="/project/{projectId}",
        summary="Read project by id",
        description="Read project.",
        parameters=[
            {"name": "projectId", "in": "path", "required": True, "schema": {"type": "string"}},
            {"name": "Fields", "in": "query", "required": True, "schema": {"type": "string"}},
        ],
        request_schema=None,
        response_schema={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ObjectId": {"type": "integer"},
                    "Name": {"type": "string"},
                    "Status": {"type": "string"},
                },
            },
        },
        security={"auth_headers": [{"name": "AuthToken", "in": "header"}]},
        tags=["Project"],
        raw_definition={},
    )


def test_validation_accepts_valid_get_params_and_resolves_path() -> None:
    op = _sample_get_operation()
    plan = validate_operation_and_args(
        op,
        path_params={"projectId": "PRJ-1"},
        query_params={"Fields": "ObjectId,Name"},
    )
    assert plan.resolved_path == "/project/PRJ-1"
    assert plan.query_params == {"Fields": "ObjectId,Name"}


def test_validation_rejects_non_get_and_unknown_and_traversal() -> None:
    op = _sample_get_operation()
    op.http_method = "DELETE"
    with pytest.raises(ValidationError, match="only GET"):
        validate_operation_and_args(op, path_params={"projectId": "1"}, query_params={"Fields": "Name"})

    op.http_method = "GET"
    with pytest.raises(ValidationError, match="Unknown query parameter"):
        validate_operation_and_args(
            op,
            path_params={"projectId": "1"},
            query_params={"Fields": "Name", "Injected": "bad"},
        )

    with pytest.raises(ValidationError, match="Unsafe characters"):
        validate_operation_and_args(
            op,
            path_params={"projectId": "../admin"},
            query_params={"Fields": "Name"},
        )


def test_live_base_url_ssrf_safeguards() -> None:
    with pytest.raises(ExecutionSecurityError, match="Oracle documentation URL"):
        _validate_live_base_url("https://docs.oracle.com/cd/F37125_01/rest_api")

    with pytest.raises(ExecutionSecurityError, match="disallowed IP"):
        _validate_live_base_url("http://169.254.169.254/latest/meta-data")

    assert (
        _validate_live_base_url("http://192.168.43.164:8206/p6ws/restapi/")
        == "http://192.168.43.164:8206/p6ws/restapi"
    )


@pytest.mark.asyncio
async def test_mock_execution_and_unregistered_operation_guard() -> None:
    with SessionLocal() as db:
        with pytest.raises(ExecutionSecurityError, match="not registered"):
            await execute_registered_operation(
                db,
                operation_id="nonExistentHallucinatedOp",
                system_name="primavera_p6",
            )

        # Test against real ingested operation if available
        from app.services.registry import get_operation_by_id

        op = get_operation_by_id(db, operation_id="getProjects", system_name="primavera_p6") or get_operation_by_id(
            db, operation_id="getProject", system_name="primavera_p6"
        )
        if op is None:
            pytest.skip("No primavera_p6 project GET operation in DB")

        result = await execute_registered_operation(
            db,
            operation_id=op.operation_id,
            system_name="primavera_p6",
            query_params={"Fields": "ObjectId,Name"},
            requested_mode="mock",
        )
        assert result.is_simulated is True
        assert result.execution_mode == "mock"
        assert result.status_code == 200
        assert isinstance(result.response_data, list)
        assert len(result.response_data) > 0
        assert set(result.response_data[0].keys()) == {"ObjectId", "Name"}


@pytest.mark.asyncio
async def test_p6_session_cookie_auth_token_encoding_and_cookie_refresh(monkeypatch) -> None:
    import base64
    from types import SimpleNamespace
    import httpx
    from app.services import execution

    fake_settings = SimpleNamespace(
        p6_auth_type="session_cookie",
        p6_auth_token="",
        p6_username="admin",
        p6_password="secret_pw",
        p6_database_name="orcl",
        p6_login_path="/login",
        p6_verify_ssl=True,
        http_timeout_seconds=10.0,
    )
    monkeypatch.setattr(execution, "get_settings", lambda: fake_settings)

    token = execution._resolve_p6_auth_token()
    assert token == base64.b64encode(b"admin:secret_pw").decode("ascii")

    captured: dict = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None):
            captured["url"] = url
            captured["params"] = params
            captured["headers"] = headers
            req = httpx.Request("POST", url)
            return httpx.Response(
                200,
                text="Login successful",
                headers={"Set-Cookie": "JSESSIONID=test_cookie_val; Path=/; HttpOnly"},
                request=req,
            )

    monkeypatch.setattr(execution.httpx, "AsyncClient", FakeAsyncClient)
    execution._p6_session_manager.invalidate()
    cookies = await execution._p6_session_manager.get_cookies("http://192.168.43.164:8206/p6ws/restapi")
    assert captured["url"] == "http://192.168.43.164:8206/p6ws/restapi/login"
    assert captured["params"] == {"DatabaseName": "orcl"}
    assert captured["headers"]["authToken"] == token
    assert cookies["JSESSIONID"] == "test_cookie_val"


def test_resolve_live_base_url_derives_context_path_from_ingested_source() -> None:
    import uuid
    from app.db.models import ApiSource
    from app.services.execution import _resolve_live_base_url

    with SessionLocal() as db:
        temp_src = ApiSource(
            id=uuid.uuid4(),
            system_name="temp_p6_ctx_test",
            display_name="Temp P6",
            version="1.0",
            source_type="url",
            source_url="http://192.168.43.164:8206/p6ws/restapi/openapi.json",
            spec_hash="testhash",
            raw_spec={},
            operation_count=0,
            is_active=True,
        )
        db.add(temp_src)
        db.commit()
        try:
            resolved = _resolve_live_base_url(
                "http://192.168.43.164:8206",
                db=db,
                system_name="temp_p6_ctx_test",
            )
            assert resolved == "http://192.168.43.164:8206/p6ws/restapi"
        finally:
            db.delete(temp_src)
            db.commit()

    assert (
        _resolve_live_base_url("http://192.168.43.164:8206/p6ws/restapi/openapi.json")
        == "http://192.168.43.164:8206/p6ws/restapi"
    )


def test_parse_live_response_body_handles_p6_fields_csv_and_empty_body() -> None:
    import httpx
    from app.services.execution import _parse_live_response_body

    req = httpx.Request("GET", "http://192.168.43.164:8206/p6ws/restapi/projectIssue/fields")
    csv_resp = httpx.Response(
        200,
        text="ActivityId,ActivityName,ActivityObjectId,ObjectId,Name",
        headers={"Content-Type": "application/json"},
        request=req,
    )
    parsed = _parse_live_response_body(csv_resp, "/projectIssue/fields")
    assert parsed == {
        "fields": ["ActivityId", "ActivityName", "ActivityObjectId", "ObjectId", "Name"],
        "count": 5,
    }

    empty_resp = httpx.Response(
        200,
        text="   ",
        headers={"Content-Type": "application/json"},
        request=req,
    )
    assert _parse_live_response_body(empty_resp, "/projectIssue/fields") == {"fields": []}
    assert _parse_live_response_body(empty_resp, "/projectIssue") == []


def test_validation_normalizes_p6_in_filter_and_catches_field_type_mismatches() -> None:
    op = ApiOperation(
        id=uuid.uuid4(),
        source_id=uuid.uuid4(),
        system_name="primavera_p6",
        operation_id="getActivities",
        http_method="GET",
        endpoint_path="/activity",
        summary="Read Activities",
        description="Read activities.",
        parameters=[
            {
                "name": "Filter",
                "in": "query",
                "required": False,
                "schema": {"type": "string"},
                "description": "Supported Filter Operators - :gt:, :lt:, :eq:, :gte:, :lte:, :and:, :or:",
            },
            {"name": "Fields", "in": "query", "required": True, "schema": {"type": "string"}},
        ],
        request_schema=None,
        response_schema={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ObjectId": {"type": "integer"},
                    "Id": {"type": "string"},
                    "Name": {"type": "string"},
                    "Type": {"type": "string"},
                    "Status": {"type": "string"},
                    "ProjectId": {"type": "string"},
                    "ProjectObjectId": {"type": "integer"},
                },
            },
        },
        security={},
        tags=["Activity"],
        raw_definition={},
    )

    plan = validate_operation_and_args(
        op,
        query_params={
            "Fields": "Id,Name,Type",
            "Filter": "ProjectId :eq: 'MFG00772' :and: Type :in: 'Start Milestone','Finish Milestone'",
        },
    )
    assert (
        plan.query_params["Filter"]
        == "ProjectId :eq: 'MFG00772' :and: (Type :eq: 'Start Milestone' :or: Type :eq: 'Finish Milestone')"
    )

    with pytest.raises(ValidationError, match="expects an unquoted integer"):
        validate_operation_and_args(
            op,
            query_params={"Fields": "Id,Name", "Filter": "ProjectObjectId :eq: 'MFG00772'"},
        )

    with pytest.raises(ValidationError, match="ProjectObjectId"):
        validate_operation_and_args(
            op,
            query_params={"Fields": "Name,ObjectId", "Filter": "ProjectId :eq: 3578"},
        )

    with pytest.raises(ValidationError, match="Unknown Fields"):
        validate_operation_and_args(
            op,
            query_params={"Fields": "Id,InventedColumn"},
        )

    # Also verify stray leading `(:or: ...)` produced by small local models is cleaned deterministically
    leading_or_plan = validate_operation_and_args(
        op,
        query_params={
            "Fields": "ObjectId,Name,Status",
            "Filter": "ProjectId :eq: 'MFG00772' :and: (:or: Status :eq: 'Open' :or: Status :eq: 'Active')",
        },
    )
    assert (
        leading_or_plan.query_params["Filter"]
        == "ProjectId :eq: 'MFG00772' :and: (Status :eq: 'Open' :or: Status :eq: 'Active')"
    )

    from app.services.execution import build_execution_response_summary

    fields_summary = build_execution_response_summary({"fields": ["ObjectId", "Name", "Status"], "count": 3})
    assert fields_summary["kind"] == "fields_list"
    assert fields_summary["fields"] == ["ObjectId", "Name", "Status"]
    assert fields_summary["record_count"] == 3

    # Trivial empty-string `:ne: ''` filters (which crash P6 with HTTP 500) are stripped cleanly
    all_rows_plan = validate_operation_and_args(
        op,
        query_params={"Fields": ["Id", "Name"], "Filter": "(Id :ne: '')"},
    )
    assert all_rows_plan.query_params["Fields"] == "Id,Name"
    assert "Filter" not in all_rows_plan.query_params
    assert any("empty-string" in w for w in all_rows_plan.warnings)
    assert any("Normalized 'Fields'" in w for w in all_rows_plan.warnings)

    with pytest.raises(ValidationError, match="empty string literals"):
        validate_operation_and_args(
            op,
            query_params={"Fields": "Id,Name", "Filter": "Status :eq: ''"},
        )

    # ISO 'T' / timezone dates in Filter normalize to Oracle P6 wall-clock format
    op_with_date = ApiOperation(
        id=op.id,
        source_id=op.source_id,
        system_name=op.system_name,
        operation_id=op.operation_id,
        http_method=op.http_method,
        endpoint_path=op.endpoint_path,
        summary=op.summary,
        description=op.description,
        parameters=op.parameters,
        request_schema=None,
        response_schema={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    **(op.response_schema["items"]["properties"]),
                    "StartDate": {"type": "string"},
                },
            },
        },
        learned_fields={"source": "/activity/fields", "fields": ["ObjectId", "Id", "CustomP6Col"]},
        security={},
        tags=["Activity"],
        raw_definition={},
    )
    dt_plan = validate_operation_and_args(
        op_with_date,
        query_params={"Fields": "Id,CustomP6Col", "Filter": "StartDate :gte: '2025-01-01T08:30:00Z'"},
    )
    assert dt_plan.query_params["Filter"] == "StartDate :gte: '2025-01-01 08:30:00'"
    assert "CustomP6Col" in dt_plan.query_params["Fields"]

    with pytest.raises(ValidationError, match="Did you mean:.*ObjectId"):
        validate_operation_and_args(
            op_with_date,
            query_params={"Fields": "Id,ObjctId"},
        )


@pytest.mark.asyncio
async def test_p6_html_error_sanitization_wrapped_list_and_lockout_hint(monkeypatch) -> None:
    import httpx
    from app.services import execution
    from app.services.execution import (
        ExecutionSecurityError,
        _extract_http_error_detail,
        _parse_live_response_body,
        perform_p6_login_handshake,
    )

    req = httpx.Request("GET", "http://192.168.43.164:8206/p6ws/restapi/activity")
    html_err = httpx.Response(
        500,
        text="<html><body><h1>Error 500</h1><p>Bad &amp; broken</p><pre>Stack trace: java.lang.NullPointerException at com.primavera...</pre></body></html>",
        request=req,
    )
    cleaned = _extract_http_error_detail(html_err)
    assert "<html>" not in cleaned
    assert "Stack trace" not in cleaned
    assert "Bad & broken" in cleaned

    wrapped = httpx.Response(
        200,
        json={"activity": [{"ObjectId": 1, "Id": "A100"}]},
        request=req,
    )
    assert _parse_live_response_body(wrapped, "/activity") == [{"ObjectId": 1, "Id": "A100"}]

    single_obj = httpx.Response(
        200,
        json={"ObjectId": 1, "Id": "A100", "UDFs": [{"Name": "U1"}]},
        request=req,
    )
    assert isinstance(_parse_live_response_body(single_obj, "/activity"), dict)

    class LockoutClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None):
            return httpx.Response(
                500,
                text="<html><body><h1>Request failed</h1></body></html>",
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(execution.httpx, "AsyncClient", LockoutClient)
    with pytest.raises(ExecutionSecurityError, match="locks accounts after 5 failed sign-ins"):
        await perform_p6_login_handshake(
            base_url="http://192.168.43.164:8206/p6ws/restapi",
            auth_token="c2VjcmV0OnRva2Vu",
            database_name="p6db",
        )
