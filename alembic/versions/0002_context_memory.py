"""Add rolling conversation summary, execution response_summary, and llm_call_logs.

Revision ID: 0002_context_memory
Revises: 0001_initial_schema
Create Date: 2026-12-05
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_context_memory"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("summary_json", postgresql.JSONB(), nullable=False, server_default="{}"),
    )
    op.add_column(
        "conversations",
        sa.Column("summary_version", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "conversations",
        sa.Column("summarized_message_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.add_column(
        "api_execution_logs",
        sa.Column("response_summary", postgresql.JSONB(), nullable=True),
    )

    op.create_table(
        "llm_call_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("conversations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("message_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("summary_version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("tool_calls", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("tool_status", sa.Text(), nullable=False, server_default="none"),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_llm_call_logs_conversation_id", "llm_call_logs", ["conversation_id"])


def downgrade() -> None:
    op.drop_index("ix_llm_call_logs_conversation_id", table_name="llm_call_logs")
    op.drop_table("llm_call_logs")
    op.drop_column("api_execution_logs", "response_summary")
    op.drop_column("conversations", "summarized_message_count")
    op.drop_column("conversations", "summary_version")
    op.drop_column("conversations", "summary_json")
