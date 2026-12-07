from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_settings_status() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    status_resp = client.get("/api/settings/status")
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["ai_provider"] == "groq"
    assert body["ai_model"] == "openai/gpt-oss-120b"
    assert body["execution_mode"] in ("mock", "live")
    if body["live_p6_ready"]:
        assert body["execution_mode"] == "live"
    else:
        assert body["execution_mode"] == "mock"
    assert body["database_connected"] is True
    # Ensure no secret fields leak in status response
    assert "api_key" not in body
    assert "p6_bearer_token" not in body
    assert "p6_password" not in body


def test_ingest_file_and_query_registry() -> None:
    client = TestClient(app)
    sample_spec = {
        "openapi": "3.0",
        "info": {"title": "Test Spec", "version": "1.0.0"},
        "paths": {
            "/sampleProject": {
                "get": {
                    "operationId": "getSampleProject",
                    "tags": ["Sample"],
                    "summary": "Read sample projects",
                    "description": "Returns sample projects.",
                    "parameters": [
                        {
                            "name": "Fields",
                            "in": "query",
                            "required": True,
                            "schema": {"type": "string"},
                        },
                        {
                            "name": "Authorization",
                            "in": "header",
                            "schema": {"type": "string"},
                        },
                    ],
                    "responses": {"200": {"description": "OK"}},
                }
            }
        },
    }

    resp = client.post(
        "/api/sources/ingest-file",
        data={"system_name": "test_registry_spec", "display_name": "Test Registry Spec"},
        files={"file": ("spec.json", json.dumps(sample_spec).encode("utf-8"), "application/json")},
    )
    assert resp.status_code == 201
    source = resp.json()
    assert source["operation_count"] == 1
    assert source["system_name"] == "test_registry_spec"

    ops_resp = client.get("/api/operations", params={"system_name": "test_registry_spec", "q": "sample"})
    assert ops_resp.status_code == 200
    ops_data = ops_resp.json()
    assert ops_data["total"] == 1
    op_summary = ops_data["items"][0]
    assert op_summary["operation_id"] == "getSampleProject"
    assert op_summary["has_auth_header"] is True
    assert op_summary["parameter_count"] == 1

    detail_resp = client.get(f"/api/operations/{op_summary['id']}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["parameters"][0]["name"] == "Fields"
    assert detail["security"]["auth_headers"][0]["name"] == "Authorization"

    # Clean up test source so dev DB stays clean
    from sqlalchemy import delete
    from app.db.models import ApiSource
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        db.execute(delete(ApiSource).where(ApiSource.system_name == "test_registry_spec"))
        db.commit()
