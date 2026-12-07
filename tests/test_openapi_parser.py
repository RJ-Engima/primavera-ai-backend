from __future__ import annotations

import pytest

from app.services.openapi_parser import (
    OpenAPIParseError,
    build_operation_search_text,
    parse_openapi_spec,
)


def test_normalizes_p6_openapi_3_0_and_resolves_refs() -> None:
    spec = {
        "openapi": "3.0",
        "info": {"title": "P6 EPPM Rest API", "version": "2022.12.12"},
        "paths": {
            "/project": {
                "parameters": [
                    {"name": "Authorization", "in": "header", "schema": {"type": "string"}}
                ],
                "get": {
                    "operationId": "getProject",
                    "tags": ["Project"],
                    "summary": "Read Projects",
                    "description": "Reads Project objects.",
                    "parameters": [
                        {
                            "name": "Fields",
                            "in": "query",
                            "required": True,
                            "schema": {"type": "string"},
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "OK",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/ProjectList"}
                                }
                            },
                        }
                    },
                },
            }
        },
        "components": {
            "schemas": {
                "Project": {
                    "type": "object",
                    "properties": {"Name": {"type": "string"}, "ObjectId": {"type": "integer"}},
                },
                "ProjectList": {
                    "type": "array",
                    "items": {"$ref": "#/components/schemas/Project"},
                },
            }
        },
    }

    parsed = parse_openapi_spec(spec)
    assert parsed.openapi_version == "3.0.0"
    assert parsed.version == "2022.12.12"
    assert len(parsed.operations) == 1

    op = parsed.operations[0]
    assert op.operation_id == "getProject"
    assert op.http_method == "GET"
    assert op.endpoint_path == "/project"
    # Authorization header must be stripped from LLM-facing parameters and recorded in security
    assert [p["name"] for p in op.parameters] == ["Fields"]
    assert len(op.security["auth_headers"]) == 1
    assert op.security["auth_headers"][0]["name"] == "Authorization"
    # $ref chain resolved
    assert op.response_schema is not None
    assert op.response_schema["type"] == "array"
    assert op.response_schema["items"]["properties"]["Name"]["type"] == "string"


def test_disambiguates_duplicate_operation_ids() -> None:
    spec = {
        "openapi": "3.0",
        "info": {"title": "Dup Test", "version": "1.0"},
        "paths": {
            "/globalProfile": {
                "post": {
                    "operationId": "createGlobalProfile",
                    "summary": "Create global profile",
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/jobService": {
                "post": {
                    "operationId": "createGlobalProfile",
                    "summary": "Create job service",
                    "responses": {"200": {"description": "OK"}},
                }
            },
        },
    }

    parsed = parse_openapi_spec(spec)
    op_ids = [op.operation_id for op in parsed.operations]
    assert len(op_ids) == 2
    assert len(set(op_ids)) == 2
    assert op_ids[0] == "createGlobalProfile"
    assert op_ids[1] == "createGlobalProfile__post_jobService"
    assert parsed.operations[1].raw_definition["_originalOperationId"] == "createGlobalProfile"


def test_circular_ref_does_not_loop() -> None:
    spec = {
        "openapi": "3.0.1",
        "info": {"title": "Cycle Test", "version": "1.0"},
        "paths": {
            "/node": {
                "get": {
                    "operationId": "getNode",
                    "responses": {
                        "200": {
                            "description": "OK",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Node"}
                                }
                            },
                        }
                    },
                }
            }
        },
        "components": {
            "schemas": {
                "Node": {
                    "type": "object",
                    "properties": {"parent": {"$ref": "#/components/schemas/Node"}},
                }
            }
        },
    }

    parsed = parse_openapi_spec(spec)
    schema = parsed.operations[0].response_schema
    assert schema is not None
    assert schema["properties"]["parent"]["_circular"] is True


def test_rejects_invalid_spec() -> None:
    with pytest.raises(OpenAPIParseError):
        parse_openapi_spec({"swagger": "2.0", "paths": {}})


def test_search_doc_excludes_credentials() -> None:
    doc = build_operation_search_text(
        system_name="primavera_p6",
        operation_id="getProject",
        http_method="GET",
        endpoint_path="/project",
        summary="Read Projects",
        description="Reads Project objects",
        tags=["Project"],
        parameters=[{"name": "Fields", "in": "query", "required": True, "description": "Fields to load"}],
    )
    assert "getProject" in doc
    assert "Fields" in doc
    assert "Authorization" not in doc


def test_slim_json_schema_removes_titles_and_nullable_unions() -> None:
    from app.services.openapi_parser import slim_json_schema

    raw = {
        "title": "Activity",
        "type": "object",
        "properties": {
            "title": {
                "title": "TitleField",
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "description": "Activity display title",
            },
            "ObjectId": {"title": "ObjectId", "type": "integer"},
        },
    }
    slimmed = slim_json_schema(raw)
    assert "title" not in slimmed
    assert "title" in slimmed["properties"]  # preserves actual property named "title"
    title_prop = slimmed["properties"]["title"]
    assert title_prop == {"type": "string", "description": "Activity display title"}
    assert slimmed["properties"]["ObjectId"] == {"type": "integer"}
