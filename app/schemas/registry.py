from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class IngestUrlRequest(BaseModel):
    url: str | None = Field(
        default=None,
        description="OpenAPI JSON URL. Defaults to DEFAULT_OPENAPI_URL if omitted.",
    )
    system_name: str = Field(default="primavera_p6", min_length=1, max_length=80)
    display_name: str | None = Field(default=None, max_length=160)


class ApiSourceOut(BaseModel):
    id: uuid.UUID
    system_name: str
    display_name: str
    version: str
    source_type: str
    source_url: str | None
    spec_hash: str
    operation_count: int
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ApiOperationSummaryOut(BaseModel):
    id: uuid.UUID
    source_id: uuid.UUID
    system_name: str
    operation_id: str
    http_method: str
    endpoint_path: str
    summary: str | None
    description: str | None
    tags: list[str]
    parameter_count: int = 0
    has_auth_header: bool = False


class ApiOperationDetailOut(BaseModel):
    id: uuid.UUID
    source_id: uuid.UUID
    system_name: str
    operation_id: str
    http_method: str
    endpoint_path: str
    summary: str | None
    description: str | None
    parameters: list[dict[str, Any]]
    request_schema: dict[str, Any] | None
    response_schema: dict[str, Any] | None
    security: dict[str, Any]
    tags: list[str]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class OperationsListResponse(BaseModel):
    items: list[ApiOperationSummaryOut]
    total: int
    limit: int
    offset: int


class TagCountOut(BaseModel):
    name: str
    count: int


class RegistryStatsOut(BaseModel):
    total_operations: int
    method_counts: dict[str, int]
    tags: list[TagCountOut]


class RuntimeStatusOut(BaseModel):
    ai_provider: str
    ai_model: str
    ai_key_configured: bool
    default_ai_profile: str = "local"
    ai_third_party_enabled: bool = False
    cloud_ai_configured: bool = False
    local_ai_configured: bool = True
    ollama_model: str = "qwen3.5:9b"
    ai_auto_fallback_local: bool = True
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    execution_mode: str
    live_p6_enabled: bool
    live_p6_ready: bool
    p6_base_url_configured: bool
    p6_auth_type: str
    p6_database_configured: bool = False
    p6_credentials_configured: bool = False
    user_authenticated: bool = False
    auth_mode: str = "unauthenticated"
    auth_username: str | None = None
    auth_database_name: str | None = None
    default_openapi_url: str
    database_connected: bool
