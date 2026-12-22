from langgraph.checkpoint.memory import InMemorySaver

from helpers.config import Settings, get_settings
from helpers.db import normalize_database_url


def build_checkpointer(settings: Settings | None = None):
    """Build the LangGraph checkpointer for tests or Supabase Postgres."""
    cfg = settings or get_settings()
    backend = (cfg.checkpointer_backend or "postgres").strip().lower()
    if backend == "memory":
        return InMemorySaver()
    if backend != "postgres":
        raise ValueError(f"Unsupported checkpointer backend: {backend}")

    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    conn = psycopg.connect(
        normalize_database_url(cfg),
        autocommit=True,
        row_factory=dict_row,
        prepare_threshold=None,
    )
    saver = PostgresSaver(conn)
    saver.setup()
    return saver
