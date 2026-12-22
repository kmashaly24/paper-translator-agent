"""Create Supabase job, bucket asset, HITL, glossary, and worker tables.

Revision ID: 0001_phase3_schema
Revises:
Create Date: 2026-12-21
"""

from pathlib import Path
from typing import Sequence, Union

from alembic import op

revision: str = "0001_phase3_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _statements() -> list[str]:
    sql_path = Path(__file__).resolve().parents[6] / "sql" / "phase3_supabase.sql"
    chunks: list[str] = []
    current: list[str] = []
    for raw_line in sql_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("--"):
            continue
        current.append(raw_line)
        if line.endswith(";"):
            chunks.append("\n".join(current).strip())
            current = []
    if current:
        chunks.append("\n".join(current).strip())
    return chunks


def upgrade() -> None:
    for statement in _statements():
        op.execute(statement)


def downgrade() -> None:
    op.execute("drop table if exists public.worker_tasks cascade")
    op.execute("drop table if exists public.glossary_audit_logs cascade")
    op.execute("drop table if exists public.glossary_entries cascade")
    op.execute("drop table if exists public.hitl_decisions cascade")
    op.execute("drop table if exists public.job_assets cascade")
    op.execute("drop table if exists public.jobs cascade")
