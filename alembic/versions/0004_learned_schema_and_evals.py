"""Add api_operations.learned_fields and eval_runs benchmark table.

Revision ID: 0004_learned_schema_and_evals
Revises: 0003_user_p6_sessions
Create Date: 2026-12-06
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_learned_schema_and_evals"
down_revision = "0003_user_p6_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "api_operations",
        sa.Column("learned_fields", postgresql.JSONB(), nullable=True),
    )
    op.create_table(
        "eval_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("system_name", sa.Text(), nullable=False, server_default="primavera_p6"),
        sa.Column("eval_mode", sa.Text(), nullable=False, server_default="deterministic"),
        sa.Column("profile", sa.Text(), nullable=False, server_default="local"),
        sa.Column("model_name", sa.Text(), nullable=False, server_default=""),
        sa.Column("total_cases", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("passed_cases", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("pass_rate", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("avg_tokens_per_case", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("avg_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("results_json", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_eval_runs_created_at", "eval_runs", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_eval_runs_created_at", table_name="eval_runs")
    op.drop_table("eval_runs")
    op.drop_column("api_operations", "learned_fields")
