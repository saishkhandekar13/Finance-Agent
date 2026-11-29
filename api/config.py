from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_TITLE = "Finance Agent API"
API_VERSION = "1.0.0"


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value and value.strip() else default


_DEFAULT_FRONTEND_ORIGINS = [
    "http://localhost:3001",
    "http://127.0.0.1:3001",
]
_FRONTEND_ORIGIN_VALUE = os.getenv("FRONTEND_ORIGIN", "")
FRONTEND_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in _FRONTEND_ORIGIN_VALUE.split(",")
    if origin.strip().rstrip("/")
]
if not FRONTEND_ORIGINS:
    FRONTEND_ORIGINS = _DEFAULT_FRONTEND_ORIGINS.copy()

MAX_REQUEST_BYTES = _env_int("MAX_REQUEST_BYTES", 52_428_800)
MAX_PDF_BYTES = _env_int("MAX_PDF_BYTES", MAX_REQUEST_BYTES)
RATE_LIMIT_REQUESTS = _env_int("RATE_LIMIT_REQUESTS", 120)
RATE_LIMIT_WINDOW_SECONDS = _env_int("RATE_LIMIT_WINDOW_SECONDS", 60)
RAG_TABLE_NAME = os.getenv("RAG_TABLE_NAME", "documents")


def database_connection_kwargs() -> dict[str, str | int]:
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": _env_int("DB_PORT", 5432),
        "dbname": os.getenv("DB_NAME", "finance_agent"),
        "user": os.getenv("DB_USER", "finance_agent"),
        "password": os.getenv("DB_PASSWORD", ""),
        "connect_timeout": 5,
    }
