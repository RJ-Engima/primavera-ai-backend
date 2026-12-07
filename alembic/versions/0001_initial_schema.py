"""Initial schema for OpenAPI registry, pgvector embeddings, chat, and execution logs.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-05
"""

from alembic import op
import pgvector.sqlalchemy
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

    op.create_table(
        "api_sources",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("system_name", sa.Text(), nullable=False),
        sa.Column("display_name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False, server_default="1.0.0"),
        sa.Column("source_type", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("raw_spec", postgresql.JSONB(), nullable=False),
        sa.Column("operation_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_api_sources_system_name", "api_sources", ["system_name"])

    op.create_table(
        "api_operations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "source_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_sources.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("system_name", sa.Text(), nullable=False),
        sa.Column("operation_id", sa.Text(), nullable=False),
        sa.Column("http_method", sa.Text(), nullable=False),
        sa.Column("endpoint_path", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("parameters", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("request_schema", postgresql.JSONB(), nullable=True),
        sa.Column("response_schema", postgresql.JSONB(), nullable=True),
        sa.Column("security", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("tags", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("raw_definition", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("search_vector", postgresql.TSVECTOR(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("source_id", "operation_id", name="uq_api_operations_source_opid"),
        sa.UniqueConstraint("source_id", "http_method", "endpoint_path", name="uq_api_operations_source_method_path"),
    )
    op.create_index("ix_api_operations_source_id", "api_operations", ["source_id"])
    op.create_index("ix_api_operations_system_name", "api_operations", ["system_name"])
    op.create_index("ix_api_operations_operation_id", "api_operations", ["operation_id"])
    op.create_index("ix_api_operations_http_method", "api_operations", ["http_method"])
    op.create_index("ix_api_operations_search_vector", "api_operations", ["search_vector"], postgresql_using="gin")

    op.create_table(
        "api_embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "operation_pk",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_operations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("system_name", sa.Text(), nullable=False),
        sa.Column("operation_id", sa.Text(), nullable=False),
        sa.Column("model_name", sa.Text(), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("document_text", sa.Text(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.Vector(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("operation_pk", "model_name", name="uq_api_embeddings_op_model"),
    )
    op.create_index("ix_api_embeddings_operation_pk", "api_embeddings", ["operation_pk"])
    op.create_index("ix_api_embeddings_system_name", "api_embeddings", ["system_name"])
    op.create_index("ix_api_embeddings_operation_id", "api_embeddings", ["operation_id"])

    op.create_table(
        "conversations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("title", sa.Text(), nullable=False, server_default="New conversation"),
        sa.Column("system_name", sa.Text(), nullable=False, server_default="primavera_p6"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "messages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("metadata_json", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_messages_conversation_id", "messages", ["conversation_id"])

    op.create_table(
        "api_execution_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("conversations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "operation_pk",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_operations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("system_name", sa.Text(), nullable=False),
        sa.Column("operation_id", sa.Text(), nullable=False),
        sa.Column("http_method", sa.Text(), nullable=False),
        sa.Column("endpoint_path", sa.Text(), nullable=False),
        sa.Column("execution_mode", sa.Text(), nullable=False, server_default="mock"),
        sa.Column("request_params", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("is_simulated", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("success", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("response_preview", postgresql.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_api_execution_logs_conversation_id", "api_execution_logs", ["conversation_id"])
    op.create_index("ix_api_execution_logs_operation_pk", "api_execution_logs", ["operation_pk"])
    op.create_index("ix_api_execution_logs_system_name", "api_execution_logs", ["system_name"])
    op.create_index("ix_api_execution_logs_operation_id", "api_execution_logs", ["operation_id"])


def downgrade() -> None:
    op.drop_table("api_execution_logs")
    op.drop_table("messages")
    op.drop_table("conversations")
    op.drop_table("api_embeddings")
    op.drop_table("api_operations")
    op.drop_table("api_sources")
