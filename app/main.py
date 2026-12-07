from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.execution import router as execution_router
from app.api.operations import router as operations_router
from app.api.retrieval import router as retrieval_router
from app.api.settings import router as settings_router
from app.api.sources import router as sources_router
from app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Enterprise API Discovery & AI Execution POC",
        version="0.1.0",
        description="Dynamic OpenAPI ingestion, hybrid pgvector registry, and AI execution backend.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(auth_router)
    app.include_router(sources_router)
    app.include_router(operations_router)
    app.include_router(retrieval_router)
    app.include_router(chat_router)
    app.include_router(execution_router)
    app.include_router(settings_router)
    return app


app = create_app()
