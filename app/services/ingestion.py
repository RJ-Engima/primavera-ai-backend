from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiOperation, ApiSource
from app.services.openapi_parser import build_operation_search_text, parse_openapi_spec


class IngestionError(RuntimeError):
    """Raised when fetching or storing an OpenAPI specification fails."""


async def fetch_openapi_json(url: str) -> dict[str, Any]:
    settings = get_settings()
    if not url.startswith(("http://", "https://")):
        raise IngestionError("OpenAPI URL must start with http:// or https://")

    timeout = httpx.Timeout(max(settings.http_timeout_seconds, 45.0))
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        try:
            response = await client.get(url, headers={"Accept": "application/json"})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise IngestionError(f"Failed to fetch OpenAPI JSON from URL: {exc}") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise IngestionError("Fetched resource is not valid JSON.") from exc

    if not isinstance(data, dict):
        raise IngestionError("OpenAPI JSON root must be an object.")
    return data


def ingest_spec(
    db: Session,
    *,
    raw_spec: dict[str, Any],
    system_name: str,
    display_name: str | None = None,
    source_type: str = "upload",
    source_url: str | None = None,
) -> ApiSource:
    """Parse an OpenAPI JSON document and upsert its source + structured operations."""
    parsed = parse_openapi_spec(raw_spec)
    canonical_bytes = json.dumps(raw_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    spec_hash = hashlib.sha256(canonical_bytes).hexdigest()

    clean_system = system_name.strip().lower().replace(" ", "_")
    resolved_display = (display_name or parsed.title or clean_system).strip()

    # Check if an active source already exists for this system_name + source_url (or system_name for re-ingestion)
    existing_source = db.scalar(
        select(ApiSource).where(
            ApiSource.system_name == clean_system,
            ApiSource.is_active.is_(True),
        )
    )

    if existing_source is not None:
        source = existing_source
        source.display_name = resolved_display
        source.version = parsed.version
        source.source_type = source_type
        source.source_url = source_url
        source.spec_hash = spec_hash
        source.raw_spec = raw_spec
        source.operation_count = len(parsed.operations)
        db.flush()

        # Replace operations cleanly on re-ingestion without transient operation_id collisions
        existing_ops = {
            (op.http_method, op.endpoint_path): op
            for op in db.scalars(select(ApiOperation).where(ApiOperation.source_id == source.id))
        }
        incoming_keys = {(op.http_method, op.endpoint_path) for op in parsed.operations}
        for key, old_op in list(existing_ops.items()):
            if key not in incoming_keys:
                db.delete(old_op)
                del existing_ops[key]
        db.flush()

        # Pass 1: assign temporary unique operation_ids to surviving rows whose operation_id changed
        # or could collide with another incoming operation_id during update.
        for record in existing_ops.values():
            record.operation_id = f"__reingest_tmp_{record.id}"
        db.flush()

        for op_data in parsed.operations:
            search_doc = build_operation_search_text(
                system_name=clean_system,
                operation_id=op_data.operation_id,
                http_method=op_data.http_method,
                endpoint_path=op_data.endpoint_path,
                summary=op_data.summary,
                description=op_data.description,
                tags=op_data.tags,
                parameters=op_data.parameters,
                response_schema=op_data.response_schema,
            )
            key = (op_data.http_method, op_data.endpoint_path)
            if key in existing_ops:
                record = existing_ops[key]
                record.system_name = clean_system
                record.operation_id = op_data.operation_id
                record.summary = op_data.summary
                record.description = op_data.description
                record.parameters = op_data.parameters
                record.request_schema = op_data.request_schema
                record.response_schema = op_data.response_schema
                record.security = op_data.security
                record.tags = op_data.tags
                record.raw_definition = op_data.raw_definition
                record.search_vector = func.to_tsvector("english", search_doc)
            else:
                db.add(
                    ApiOperation(
                        id=uuid.uuid4(),
                        source_id=source.id,
                        system_name=clean_system,
                        operation_id=op_data.operation_id,
                        http_method=op_data.http_method,
                        endpoint_path=op_data.endpoint_path,
                        summary=op_data.summary,
                        description=op_data.description,
                        parameters=op_data.parameters,
                        request_schema=op_data.request_schema,
                        response_schema=op_data.response_schema,
                        security=op_data.security,
                        tags=op_data.tags,
                        raw_definition=op_data.raw_definition,
                        search_vector=func.to_tsvector("english", search_doc),
                    )
                )
    else:
        source = ApiSource(
            id=uuid.uuid4(),
            system_name=clean_system,
            display_name=resolved_display,
            version=parsed.version,
            source_type=source_type,
            source_url=source_url,
            spec_hash=spec_hash,
            raw_spec=raw_spec,
            operation_count=len(parsed.operations),
            is_active=True,
        )
        db.add(source)
        db.flush()

        for op_data in parsed.operations:
            search_doc = build_operation_search_text(
                system_name=clean_system,
                operation_id=op_data.operation_id,
                http_method=op_data.http_method,
                endpoint_path=op_data.endpoint_path,
                summary=op_data.summary,
                description=op_data.description,
                tags=op_data.tags,
                parameters=op_data.parameters,
                response_schema=op_data.response_schema,
            )
            db.add(
                ApiOperation(
                    id=uuid.uuid4(),
                    source_id=source.id,
                    system_name=clean_system,
                    operation_id=op_data.operation_id,
                    http_method=op_data.http_method,
                    endpoint_path=op_data.endpoint_path,
                    summary=op_data.summary,
                    description=op_data.description,
                    parameters=op_data.parameters,
                    request_schema=op_data.request_schema,
                    response_schema=op_data.response_schema,
                    security=op_data.security,
                    tags=op_data.tags,
                    raw_definition=op_data.raw_definition,
                    search_vector=func.to_tsvector("english", search_doc),
                )
            )

    db.commit()
    db.refresh(source)
    return source
