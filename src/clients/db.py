"""
Postgres client for reading ADEPT training data and writing back the trained model name.

Uses synchronous psycopg2 — Celery workers are sync processes.
The schema (templates + conversations tables) is owned by the LiteLLM ADEPT router.
"""
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras

from src.config import settings


def _connect():
    return psycopg2.connect(settings.DB_URL)


def fetch_conversations(template_id: str) -> List[Dict[str, Any]]:
    """Return all stored conversations for a template, ordered oldest-first."""
    with _connect() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT prompt, response, additional_information
            FROM conversations
            WHERE template_id = %s
            ORDER BY created_at ASC
            """,
            (template_id,),
        )
        return [dict(row) for row in cur.fetchall()]


def fetch_template(template_id: str) -> Optional[Dict[str, Any]]:
    """Return template metadata, including system_prompt stored in additional_information."""
    with _connect() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            "SELECT id, template, additional_information FROM templates WHERE id = %s",
            (template_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None


def update_target_model(template_id: str, model_name: str) -> None:
    """
    Write the trained model name back to the templates table.
    ADEPT reads this on the next routing request — no restart needed.
    """
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE templates SET target_model = %s WHERE id = %s",
            (model_name, template_id),
        )
        conn.commit()
