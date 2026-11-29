from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from api.config import database_connection_kwargs

logger = logging.getLogger(__name__)


def _connect():
    return psycopg.connect(**database_connection_kwargs())


def initialize_history_tables() -> None:
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS finance_agent_runs (
                job_id UUID PRIMARY KEY,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                progress TEXT NOT NULL DEFAULT '',
                error_message TEXT,
                result_json JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS finance_agent_reports (
                job_id UUID PRIMARY KEY REFERENCES finance_agent_runs(job_id)
                    ON DELETE CASCADE,
                content TEXT NOT NULL,
                format TEXT NOT NULL DEFAULT 'markdown',
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def check_history_database() -> bool:
    try:
        with _connect() as connection:
            connection.execute("SELECT 1")
        return True
    except Exception:
        logger.exception("History database health check failed.")
        return False


def create_run(job_id: UUID, kind: str, summary: str) -> None:
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO finance_agent_runs (job_id, kind, status, summary, progress)
            VALUES (%s, %s, 'queued', %s, 'Waiting to start')
            """,
            (job_id, kind, summary),
        )


def update_run(
    job_id: UUID,
    status: str,
    progress: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE finance_agent_runs
            SET status = %s,
                progress = %s,
                result_json = %s,
                error_message = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE job_id = %s
            """,
            (status, progress, Jsonb(result) if result is not None else None, error, job_id),
        )
        report = (
            (result.get("report") or result.get("answer"))
            if result
            else None
        )
        if isinstance(report, str) and report:
            cursor.execute(
                """
                INSERT INTO finance_agent_reports (job_id, content)
                VALUES (%s, %s)
                ON CONFLICT (job_id) DO UPDATE
                SET content = EXCLUDED.content, created_at = CURRENT_TIMESTAMP
                """,
                (job_id, report),
            )


def list_runs(limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT job_id, kind, status, summary, progress, error_message,
                   result_json, created_at, updated_at
            FROM finance_agent_runs
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (limit,),
        )
        rows = cursor.fetchall()
    return [
        {
            "job_id": str(row[0]),
            "kind": row[1],
            "status": row[2],
            "summary": row[3],
            "progress": row[4],
            "error": row[5],
            "result": row[6],
            "created_at": row[7],
            "updated_at": row[8],
        }
        for row in rows
    ]


def get_run(job_id: UUID) -> dict[str, Any] | None:
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT job_id, kind, status, summary, progress, error_message,
                   result_json, created_at, updated_at
            FROM finance_agent_runs
            WHERE job_id = %s
            """,
            (job_id,),
        )
        row = cursor.fetchone()
    if not row:
        return None
    return {
        "job_id": str(row[0]),
        "kind": row[1],
        "status": row[2],
        "summary": row[3],
        "progress": row[4],
        "error": row[5],
        "result": row[6],
        "created_at": row[7],
        "updated_at": row[8],
    }


def get_report(job_id: UUID) -> dict[str, Any] | None:
    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT r.content, r.format, r.created_at
            FROM finance_agent_reports r
            WHERE r.job_id = %s
            """,
            (job_id,),
        )
        row = cursor.fetchone()
    if not row:
        return None
    return {"content": row[0], "format": row[1], "created_at": row[2]}
