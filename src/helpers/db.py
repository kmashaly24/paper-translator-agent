from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from helpers.config import Settings


def normalize_database_url(settings: Settings) -> str:
    """Make a Supabase Postgres URL SSL-safe and pooler-friendly."""
    raw = (settings.database_url or "").strip()
    if not raw:
        raise RuntimeError("DATABASE_URL is required for the Supabase Postgres backend")
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]

    parsed = urlparse(raw)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    host = parsed.hostname or ""
    if "supabase.co" in host or "supabase.com" in host:
        query.setdefault("sslmode", settings.supabase_db_sslmode or "require")
    # Transaction poolers on port 6543 do not support prepared statements well.
    if parsed.port == 6543:
        query.setdefault("prepare_threshold", "0")
    return urlunparse(parsed._replace(query=urlencode(query)))


def is_transaction_pooler(database_url: str) -> bool:
    parsed = urlparse(database_url)
    return parsed.port == 6543 or "pooler.supabase.com" in (parsed.hostname or "")
