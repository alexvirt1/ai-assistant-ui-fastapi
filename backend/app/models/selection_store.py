"""Where the chosen chat model is kept, so it survives a backend restart.

Seen 2026-12-04: an unattended upgrade on ai-2 restarted the backend at 06:43,
and the in-memory choice (qwen3.6) fell back to the default (qwen3:8b) for the
rest of the day without anyone noticing. One row in Postgres, beside the chat
tables; without DATABASE_URL the choice is in memory only, as before.
"""

import logging
import os

from psycopg import AsyncConnection

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_settings (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""
KEY = "chat_model"


def database_url() -> str | None:
    return os.environ.get("DATABASE_URL")


async def setup() -> None:
    url = database_url()
    if not url:
        return
    async with await AsyncConnection.connect(url) as conn:
        await conn.execute(SCHEMA)
        await conn.commit()


async def load() -> str | None:
    url = database_url()
    if not url:
        return None
    try:
        async with await AsyncConnection.connect(url) as conn:
            row = await (await conn.execute(
                "SELECT value FROM app_settings WHERE key = %s", (KEY,))).fetchone()
    except Exception:
        logger.exception("could not read the saved chat model")
        return None
    return row[0] if row and row[0] else None


async def save(tag: str | None) -> None:
    """Keep the choice; None (the default) removes it."""
    url = database_url()
    if not url:
        return
    try:
        async with await AsyncConnection.connect(url) as conn:
            if tag:
                await conn.execute(
                    "INSERT INTO app_settings (key, value) VALUES (%s, %s) ON CONFLICT (key)"
                    " DO UPDATE SET value = EXCLUDED.value, updated_at = now()", (KEY, tag))
            else:
                await conn.execute("DELETE FROM app_settings WHERE key = %s", (KEY,))
            await conn.commit()
    except Exception:
        logger.exception("could not save the chat model %s", tag)
