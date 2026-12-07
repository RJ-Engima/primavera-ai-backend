from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiSource
from app.db.session import get_db
from app.schemas.registry import ApiSourceOut, IngestUrlRequest
from app.services.ingestion import IngestionError, fetch_openapi_json, ingest_spec
from app.services.openapi_parser import OpenAPIParseError
from app.services.registry import list_sources

router = APIRouter(prefix="/api/sources", tags=["sources"])


@router.get("", response_model=list[ApiSourceOut])
def get_sources(db: Session = Depends(get_db)) -> list[ApiSourceOut]:
    return [ApiSourceOut.model_validate(s) for s in list_sources(db)]


@router.post("/ingest-url", response_model=ApiSourceOut, status_code=status.HTTP_201_CREATED)
async def ingest_from_url(
    payload: IngestUrlRequest,
    db: Session = Depends(get_db),
) -> ApiSourceOut:
    settings = get_settings()
    target_url = (payload.url or settings.default_openapi_url).strip()
    try:
        raw_spec = await fetch_openapi_json(target_url)
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    try:
        source = ingest_spec(
            db,
            raw_spec=raw_spec,
            system_name=payload.system_name,
            display_name=payload.display_name,
            source_type="url",
            source_url=target_url,
        )
    except OpenAPIParseError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return ApiSourceOut.model_validate(source)


@router.post("/ingest-file", response_model=ApiSourceOut, status_code=status.HTTP_201_CREATED)
async def ingest_from_file(
    file: UploadFile = File(...),
    system_name: str = Form(default="primavera_p6"),
    display_name: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> ApiSourceOut:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    try:
        raw_spec = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file is not valid UTF-8 JSON: {exc}",
        ) from exc

    try:
        source = ingest_spec(
            db,
            raw_spec=raw_spec,
            system_name=system_name,
            display_name=display_name,
            source_type="upload",
            source_url=None,
        )
    except OpenAPIParseError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return ApiSourceOut.model_validate(source)


@router.get("/{source_id}/raw-spec")
def get_raw_spec_metadata(source_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    source = db.get(ApiSource, source_id)
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API source not found.")
    return {
        "id": str(source.id),
        "system_name": source.system_name,
        "version": source.version,
        "spec_hash": source.spec_hash,
        "openapi": source.raw_spec.get("openapi"),
        "info": source.raw_spec.get("info"),
        "path_count": len(source.raw_spec.get("paths") or {}),
    }
