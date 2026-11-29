from __future__ import annotations

import importlib
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from starlette.middleware.cors import CORSMiddleware

import api.config as config
from api.main import app
from api.services import rag_service


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("api.main.initialize_history_tables", lambda: None)
    cors = next(item for item in app.user_middleware if item.cls is CORSMiddleware)
    original_origins = cors.kwargs["allow_origins"]
    cors.kwargs["allow_origins"] = [
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ]
    app.middleware_stack = None
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        cors.kwargs["allow_origins"] = original_origins
        app.middleware_stack = None


@pytest.mark.parametrize(
    "path",
    [
        "/api/research",
        "/api/stock/analyze",
        "/api/evaluate",
        "/api/rag/query",
        "/api/rag/ingest/upload",
    ],
)
def test_frontend_cors_preflight_allows_post(client, path):
    origin = "http://localhost:3001"
    response = client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/research", {"query": "A test research question"}),
        ("/api/stock/analyze", {"query": "A test company"}),
        (
            "/api/evaluate",
            {"query": "A test question", "response": "A test response", "context": "Test context"},
        ),
        (
            "/api/rag/query",
            {"query": "A test document question", "document_id": "isolated-document"},
        ),
    ],
)
def test_post_routes_accept_requests_with_cors_without_running_agents(
    client, monkeypatch, path, payload
):
    module = "api.routers.rag" if path == "/api/rag/query" else "api.routers.agents"

    async def accept_without_execution(*_args):
        return "8f931a6e-920b-4059-8929-990bf271c158"

    monkeypatch.setattr(f"{module}.submit", accept_without_execution)
    response = client.post(
        path,
        json=payload,
        headers={"Origin": "http://localhost:3001"},
    )

    assert response.status_code == 202
    assert response.headers["access-control-allow-origin"] == "http://localhost:3001"


def test_upload_post_is_accepted_with_cors_without_running_ingestion(client, monkeypatch):
    async def accept_without_execution(*_args):
        return "8f931a6e-920b-4059-8929-990bf271c158"

    monkeypatch.setattr("api.routers.rag.submit", accept_without_execution)
    response = client.post(
        "/api/rag/ingest/upload",
        files={"file": ("fixture.pdf", b"%PDF-1.4 fixture", "application/pdf")},
        headers={"Origin": "http://localhost:3001"},
    )

    assert response.status_code == 202
    assert response.headers["access-control-allow-origin"] == "http://localhost:3001"


def test_disallowed_origin_is_not_allowed(client):
    response = client.options(
        "/api/research",
        headers={
            "Origin": "http://untrusted.invalid",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert "access-control-allow-origin" not in response.headers


def test_limit_responses_keep_cors_headers(client, monkeypatch):
    import api.middleware.limits as limits

    monkeypatch.setattr(limits, "MAX_REQUEST_BYTES", 1)
    too_large = client.post(
        "/api/research",
        content=b"xx",
        headers={"Origin": "http://localhost:3001"},
    )
    assert too_large.status_code == 413
    assert too_large.headers["access-control-allow-origin"] == "http://localhost:3001"

    monkeypatch.setattr(limits, "RATE_LIMIT_REQUESTS", 0)
    rate_limited = client.get(
        "/api/health",
        headers={"Origin": "http://localhost:3001"},
    )
    assert rate_limited.status_code == 429
    assert rate_limited.headers["access-control-allow-origin"] == "http://localhost:3001"


def test_empty_numeric_environment_values_use_defaults(monkeypatch):
    variables = (
        "FRONTEND_ORIGIN",
        "DB_PORT",
        "MAX_REQUEST_BYTES",
        "MAX_PDF_BYTES",
        "RATE_LIMIT_REQUESTS",
        "RATE_LIMIT_WINDOW_SECONDS",
    )
    try:
        for variable in variables:
            monkeypatch.setenv(variable, "")
        reloaded = importlib.reload(config)

        assert reloaded.FRONTEND_ORIGINS == [
            "http://localhost:3001",
            "http://127.0.0.1:3001",
        ]
        assert reloaded.database_connection_kwargs()["port"] == 5432
        assert reloaded.MAX_REQUEST_BYTES == 52_428_800
        assert reloaded.MAX_PDF_BYTES == 52_428_800
        assert reloaded.RATE_LIMIT_REQUESTS == 120
        assert reloaded.RATE_LIMIT_WINDOW_SECONDS == 60
    finally:
        importlib.reload(config)


def test_frontend_origins_are_trimmed_and_trailing_slashes_removed(monkeypatch):
    try:
        monkeypatch.setenv(
            "FRONTEND_ORIGIN",
            " https://app.example/, http://localhost:3001/// ",
        )
        reloaded = importlib.reload(config)

        assert reloaded.FRONTEND_ORIGINS == [
            "https://app.example",
            "http://localhost:3001",
        ]
    finally:
        importlib.reload(config)


def test_rag_query_returns_mocked_answer_without_running_agent(client, monkeypatch):
    job_id = "8f931a6e-920b-4059-8929-990bf271c158"
    monkeypatch.setattr(
        rag_service,
        "resolve_document_source",
        lambda _document_id: {
            "source": "fixture.pdf",
            "title": "Fixture report",
        },
    )
    monkeypatch.setattr(
        rag_service,
        "run_rag_pipeline",
        lambda **_: {
            "answer": "The report states the verified result. [page 1]",
            "retrieved_docs": [
                {
                    "id": 1,
                    "content": "Verified source passage.",
                    "metadata": {"page": 1},
                }
            ],
        },
    )
    completed_job = {}

    async def fake_submit(kind, _summary, operation):
        assert kind == "document_query"
        result = operation(lambda _: None)
        completed_job.update(
            {
                "job_id": job_id,
                "kind": kind,
                "status": "completed",
                "progress": "Complete",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:01+00:00",
                "result": result,
                "error": None,
            }
        )
        return job_id

    async def get_completed_job(requested_id):
        return completed_job if requested_id == job_id else None

    monkeypatch.setattr("api.routers.rag.submit", fake_submit)
    monkeypatch.setattr("api.routers.jobs.get_job", get_completed_job)

    accepted = client.post(
        "/api/rag/query",
        json={"query": "What result is reported?", "document_id": "fixture-id"},
    )

    assert accepted.status_code == 202
    assert accepted.json()["job_id"] == job_id
    result = client.get(f"/api/jobs/{UUID(job_id)}")
    assert result.status_code == 200
    assert "kind" not in result.json()
    assert result.json()["result"]["answer"] == "The report states the verified result. [page 1]"
    assert result.json()["result"]["retrieved_chunks"][0]["content"] == "Verified source passage."
