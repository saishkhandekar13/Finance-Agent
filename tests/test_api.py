from __future__ import annotations

from contextlib import contextmanager
import io
import socket
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from api.main import app
from api.schemas.agents import QueryRequest
from api.services import agent_service, health_service, rag_service, stock_service
from api.errors import PublicAPIError
import main


def _pdf_with_text(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 40 250 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream
        + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode())
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(output)


class _Response:
    def __init__(self, content: bytes, headers=None, status_code=200):
        self.content = content
        self.headers = headers or {"Content-Type": "application/pdf"}
        self.status_code = status_code
        self.is_redirect = status_code in {301, 302, 303, 307, 308}
        self.closed = False

    def iter_content(self, chunk_size):
        yield self.content

    def close(self):
        self.closed = True


@pytest.fixture
def isolated_vector_store(monkeypatch):
    class FakeVectorStore:
        indexed = {}
        ingestions = 0

        def __init__(self, table_name="documents"):
            self.table_name = table_name

        def find_source_by_hash(self, digest):
            return self.indexed.get(digest, {}).get("source")

        def get_document_info_by_hash(self, digest):
            document = self.indexed.get(digest)
            if document is None:
                return {"source": None, "pages": None, "chunks": None}
            return document

        def ingest_pdf_bytes(self, pdf_bytes, source, embedder):
            digest = rag_service.hashlib.sha256(pdf_bytes).hexdigest()
            type(self).ingestions += 1
            type(self).indexed[digest] = {
                "source": source,
                "pages": 1,
                "chunks": 1,
            }
            return {
                "source": source,
                "document_hash": digest,
                "pages": 1,
                "chunks": 1,
                "reused": False,
            }

    FakeVectorStore.indexed = {}
    FakeVectorStore.ingestions = 0
    monkeypatch.setattr(rag_service, "VectorStore", FakeVectorStore)
    monkeypatch.setattr(rag_service, "EmbeddingModel", lambda: object())

    @contextmanager
    def no_database_lock(_digest):
        yield

    monkeypatch.setattr(rag_service, "_database_hash_lock", no_database_lock)
    return FakeVectorStore


def test_upload_pdf_validation_covers_valid_invalid_oversize_and_scanned(monkeypatch):
    data = _pdf_with_text("Annual report provides verified operating results")
    assert rag_service.validate_pdf(data, "fixture.pdf")["pages"] == 1

    with pytest.raises(rag_service.PublicAPIError, match="Choose a PDF"):
        rag_service.validate_pdf(data, "fixture.txt")
    with pytest.raises(rag_service.PublicAPIError, match="empty"):
        rag_service.validate_pdf(b"", "empty.pdf")
    with pytest.raises(rag_service.PublicAPIError, match="valid PDF"):
        rag_service.validate_pdf(b"not a pdf", "renamed.pdf")

    monkeypatch.setattr(rag_service, "MAX_PDF_BYTES", len(data) - 1)
    with pytest.raises(rag_service.PublicAPIError, match="size limit"):
        rag_service.validate_pdf(data, "oversize.pdf")
    monkeypatch.setattr(rag_service, "MAX_PDF_BYTES", 50_000_000)

    blank = PdfWriter()
    blank.add_blank_page(width=300, height=300)
    blank_bytes = io.BytesIO()
    blank.write(blank_bytes)
    with pytest.raises(rag_service.PublicAPIError, match="scanned"):
        rag_service.validate_pdf(blank_bytes.getvalue(), "scanned.pdf")


def test_upload_pdf_validation_rejects_encrypted_and_corrupted_documents():
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.encrypt("fixture-password")
    encrypted = io.BytesIO()
    writer.write(encrypted)
    with pytest.raises(rag_service.PublicAPIError, match="Password-protected"):
        rag_service.validate_pdf(encrypted.getvalue(), "encrypted.pdf")

    with pytest.raises(rag_service.PublicAPIError, match="damaged"):
        rag_service.validate_pdf(b"%PDF-1.4\ntruncated object", "corrupt.pdf")


def test_public_url_validation_blocks_internal_and_non_http_addresses(monkeypatch):
    monkeypatch.setattr(
        rag_service.socket,
        "getaddrinfo",
        lambda host, port: [(socket.AF_INET, 0, 0, "", ("127.0.0.1", 0))],
    )
    with pytest.raises(rag_service.PublicAPIError, match="Private and internal"):
        rag_service._validated_url("http://internal.example/report.pdf")
    with pytest.raises(rag_service.PublicAPIError, match="HTTP or HTTPS"):
        rag_service._validated_url("ftp://example.com/report.pdf")


def test_redirect_to_private_network_is_blocked_before_following(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _Response(
            b"",
            {"Location": "http://127.0.0.1/private.pdf"},
            status_code=302,
        )

    monkeypatch.setattr(rag_service.requests, "get", fake_get)
    monkeypatch.setattr(
        rag_service.socket,
        "getaddrinfo",
        lambda host, port: [(socket.AF_INET, 0, 0, "", ("8.8.8.8", 0))],
    )
    with pytest.raises(rag_service.PublicAPIError, match="not allowed|Private"):
        rag_service.download_pdf("https://public.example/report.pdf")
    assert calls == ["https://public.example/report.pdf"]


def test_all_pdf_ingestion_sources_share_sha256_dedup(isolated_vector_store, monkeypatch):
    monkeypatch.setattr(
        rag_service.socket,
        "getaddrinfo",
        lambda host, port: [(socket.AF_INET, 0, 0, "", ("8.8.8.8", 0))],
    )

    current_pdf = {"bytes": b""}

    def fake_get(url, **kwargs):
        return _Response(current_pdf["bytes"])

    monkeypatch.setattr(rag_service.requests, "get", fake_get)

    def url_ingest(url, pdf):
        current_pdf["bytes"] = pdf
        return rag_service.ingest_url_pdf(url)

    pdf_upload_twice = _pdf_with_text("Unique alpha upload fixture with several useful words")
    first_upload = rag_service.ingest_uploaded_pdf(pdf_upload_twice, "alpha.pdf")
    second_upload = rag_service.ingest_uploaded_pdf(pdf_upload_twice, "alpha.pdf")
    assert first_upload["reused"] is False
    assert second_upload["reused"] is True

    pdf_url_twice = _pdf_with_text("Unique beta repeated URL fixture with enough readable text")
    first_url = url_ingest("https://finance.example/beta.pdf", pdf_url_twice)
    second_url = url_ingest("https://finance.example/beta.pdf", pdf_url_twice)
    assert first_url["reused"] is False
    assert second_url["reused"] is True

    pdf_same_across_urls = _pdf_with_text("Unique gamma same bytes across two URL fixtures")
    url_a = url_ingest("https://finance.example/a.pdf", pdf_same_across_urls)
    url_b = url_ingest("https://reports.example/b.pdf", pdf_same_across_urls)
    assert url_a["reused"] is False
    assert url_b["reused"] is True
    assert url_b["document_id"] == url_a["document_id"]

    pdf_shared = _pdf_with_text("Unique delta upload and URL shared bytes fixture")
    upload_first = rag_service.ingest_uploaded_pdf(pdf_shared, "delta.pdf")
    url_second = url_ingest("https://finance.example/delta.pdf", pdf_shared)
    assert upload_first["reused"] is False
    assert url_second["reused"] is True

    assert isolated_vector_store.ingestions == 4
    assert len(isolated_vector_store.indexed) == 4


def test_metric_display_formatting():
    assert rag_service.format_metric("recall@5", 0.507142857) == "50.7%"
    assert rag_service.format_metric("mrr", 0.6694444) == "0.669"
    assert rag_service.format_metric("ndcg@10", 0.700305) == "0.700"


def test_evaluation_omits_fallback_scores_when_judge_fails(monkeypatch):
    monkeypatch.setattr(
        agent_service,
        "evaluate_rag_output",
        lambda **_: {
            "scores": {"faithfulness": 1},
            "overall_score": 5,
            "errors": ["Judge evaluation failed: internal provider details"],
            "evaluation_json": {"summary": "Fallback summary"},
            "report": "Raw diagnostic report",
        },
    )
    with pytest.raises(PublicAPIError, match="could not be evaluated"):
        agent_service.run_evaluation_job("Question", "Response", "Context")


def test_evaluation_report_uses_actual_dimensions_without_internal_diagnostics(monkeypatch):
    monkeypatch.setattr(
        agent_service,
        "evaluate_rag_output",
        lambda **_: {
            "scores": {"faithfulness": 4},
            "overall_score": 20,
            "errors": [],
            "evaluation_json": {
                "metrics": {
                    "faithfulness": {
                        "justification": "The answer matches the provided evidence.",
                    }
                },
                "summary": "The answer is supported.",
                "key_recommendations": ["Retain the source references."],
            },
            "report": "Raw report includes the judge model name.",
        },
    )
    result = agent_service.run_evaluation_job("Question", "Response", "Context")
    assert result["scores"] == {"faithfulness": 4}
    assert result["overall_score"] == 20
    assert "The answer is supported." in result["report"]
    assert "judge model" not in result["report"].lower()


def test_stock_result_normalizes_provider_numbers_and_extracts_real_summary(monkeypatch):
    from decimal import Decimal

    class FakeGraph:
        def invoke(self, _state):
            return {
                "stock_data": {
                    "TST": {
                        "company_info": {"longName": "Test Company"},
                        "stock_price": {
                            "last_price": Decimal("12.5"),
                            "previous_close": Decimal("12.0"),
                            "currency": "USD",
                        },
                        "historical_prices": [
                            {"Date": "2025-01-01", "Close": Decimal("12.0")}
                        ],
                    }
                },
                "report": (
                    "# Stock Market Analysis Report\n\n"
                    "## 1. Executive Summary\nVerified summary from the analysis.\n\n"
                    "## 2. Market Overview\nDetails."
                ),
            }

    monkeypatch.setattr(stock_service, "create_stock_agent", lambda: FakeGraph())
    result = stock_service.analyze_stock("Test Company")
    assert result["companies"][0]["latest_price"] == 12.5
    assert result["companies"][0]["history"][0]["close"] == 12.0
    assert result["key_takeaways"] == "Verified summary from the analysis."


def test_stock_input_validation_and_safe_validation_response(monkeypatch):
    with pytest.raises(ValueError):
        QueryRequest(query="   ")

    monkeypatch.setattr("api.main.initialize_history_tables", lambda: None)
    monkeypatch.setattr(health_service, "check_history_database", lambda: True)
    with TestClient(app) as client:
        response = client.post("/api/stock/analyze", json={"query": ""})
    assert response.status_code == 422
    assert "detail" in response.json()
    assert "traceback" not in response.text.lower()


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:3000", "http://127.0.0.1:3000"],
)
def test_research_and_stock_cors_preflight(origin):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("api.main.initialize_history_tables", lambda: None)
    with TestClient(app) as client:
        for path in ("research", "stock/analyze"):
            response = client.options(
                f"/api/{path}",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin
    monkeypatch.undo()


def test_existing_orchestrator_preserves_default_and_runs_sequential_mode(monkeypatch):
    calls = []

    monkeypatch.setattr(main, "route_query_node", lambda state: {"route": "research"})
    monkeypatch.setattr(
        main,
        "run_research",
        lambda query: calls.append("research") or "Verified research report",
    )
    monkeypatch.setattr(
        main,
        "run_rag_pipeline",
        lambda **kwargs: calls.append("rag")
        or {
            "answer": "Grounded answer",
            "retrieved_docs": [{"id": 8, "content": "Evidence", "metadata": {"page": 1}}],
            "evaluation": None,
        },
    )
    monkeypatch.setattr(
        main,
        "run_stock_analysis",
        lambda query: calls.append("stock") or "Stock report",
    )
    monkeypatch.setattr(
        main,
        "evaluate_rag_output",
        lambda **kwargs: calls.append("evaluation")
        or {
            "scores": {"faithfulness": 4},
            "overall_score": 4,
            "evaluation_json": {"summary": "Evaluated the answer."},
            "report": "Evaluation report",
        },
    )

    default_result = main.create_orchestrator().invoke(
        {
            "query": "broad financial outlook",
            "errors": [],
            "stage_outputs": {},
        }
    )
    assert calls == ["research"]
    assert default_result["output"] == "Verified research report"

    calls.clear()
    full_result = main.create_orchestrator().invoke(
        {
            "query": "Analyze this company and its report",
            "source": "fixture",
            "workflow_mode": "sequential",
            "errors": [],
            "stage_outputs": {},
            "retrieved_docs": [],
        }
    )
    assert calls == ["research", "rag", "stock", "evaluation"]
    assert list(full_result["stage_outputs"]) == [
        "Research",
        "Document analysis",
        "Stock analysis",
        "Report evaluation",
    ]
    assert "Grounded answer" in full_result["output"]
