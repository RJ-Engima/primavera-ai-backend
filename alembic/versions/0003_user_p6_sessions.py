"""Add encrypted user_p6_sessions table for server-restart-persistent Primavera login sessions.

Revision ID: 0003_user_p6_sessions
Revises: 0002_context_memory
Create Date: 2026-12-05
"""

from alembic import op
import sqlalchemy as sa

revision = "0003_user_p6_sessions"
down_revision = "0002_context_memory"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "user_p6_sessions",
        sa.Column("session_hash", sa.Text(), primary_key=True),
        sa.Column("username", sa.Text(), nullable=False),
        sa.Column("database_name", sa.Text(), nullable=False, server_default=""),
        sa.Column("base_url", sa.Text(), nullable=False),
        sa.Column("encrypted_cookies", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_user_p6_sessions_expires_at", "user_p6_sessions", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_user_p6_sessions_expires_at", table_name="user_p6_sessions")
    op.drop_table("user_p6_sessions")
