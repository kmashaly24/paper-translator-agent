import logging

from langgraph.checkpoint.memory import InMemorySaver

from helpers.config import Settings, get_settings
from helpers.db import normalize_database_url

logger = logging.getLogger(__name__)


def build_checkpointer(settings: Settings | None = None):
    """Build the LangGraph checkpointer for tests or Supabase Postgres."""
    cfg = settings or get_settings()
    backend = (cfg.checkpointer_backend or "postgres").strip().lower()
    if backend == "memory":
        return InMemorySaver()
    if backend != "postgres":
        raise ValueError(f"Unsupported checkpointer backend: {backend}")

    from typing import Any

    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg import Connection
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool: ConnectionPool[Connection[dict[str, Any]]] = ConnectionPool(
        conninfo=normalize_database_url(cfg),
        min_size=max(1, cfg.db_pool_min_size),
        max_size=max(2, cfg.db_pool_max_size),
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": None,
        },
        check=ConnectionPool.check_connection,
        open=True,
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def close_checkpointer(checkpointer: object | None) -> None:
    """Close the underlying Postgres connection pool if present."""
    if checkpointer is None:
        return
    conn = getattr(checkpointer, "conn", None)
    closer = getattr(conn, "close", None)
    if callable(closer):
        try:
            closer()
        except Exception:
            logger.warning("Failed to close checkpointer pool", exc_info=True)
