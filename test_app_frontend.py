import io
import sys

from streamlit.testing.v1 import AppTest

import app
import main
from ui import document_ingestion
from ui.document_ingestion import ingest_or_reuse, validate_upload


def test_app_navigation_uses_top_navigation():
    test_app = AppTest.from_file("app.py", default_timeout=20)
    test_app.run()

    button_labels = [button.label for button in test_app.button]
    assert "Overview" in button_labels
    assert "Research" in button_labels
    assert "RAG Documents" in button_labels
    assert "Stock Analysis" in button_labels
    assert "Evaluation" in button_labels
    assert "Navigation" not in button_labels


def test_pdf_url_validation():
    assert app.validate_pdf_url("") is not None
    assert app.validate_pdf_url("ftp://example.com/report.pdf") is not None
    assert app.validate_pdf_url("http://127.0.0.1/report.pdf") is not None
    assert app.validate_pdf_url("https://user:password@example.com/report.pdf") is not None
    assert app.validate_pdf_url("https://example.com/report.pdf") is None


def test_document_hash_is_stable():
    data = b"%PDF-1.7 identical document bytes"
    assert app.document_hash(data) == app.document_hash(data)
    assert len(app.document_hash(data)) == 64
    assert app.document_hash(data + b"\n") != app.document_hash(data)


def test_evaluation_formatting():
    assert app.format_recall(0.9255555555) == "92.6%"
    assert app.format_ranking(0.6694444444) == "0.669"
    assert app.format_ranking("not available") == "N/A"


def test_session_document_identity_can_deduplicate():
    digest = app.document_hash(b"%PDF-1.7 test")
    document_sources = {}
    document_sources[digest] = "https://example.com/a.pdf"

    assert document_sources.get(digest) == "https://example.com/a.pdf"
    assert document_sources.get(app.document_hash(b"%PDF-1.7 different")) is None


def test_upload_validation_accepts_valid_pdf_and_rejects_common_errors(monkeypatch):
    class Page:
        def extract_text(self):
            return "Annual report revenue and operating income."

    class Reader:
        is_encrypted = False
        pages = [Page()]

    monkeypatch.setattr(document_ingestion, "PdfReader", lambda _: Reader())

    assert validate_upload("report.pdf", b"%PDF-1.7 test") is None
    assert validate_upload("report.txt", b"%PDF-1.7 test") is not None
    assert validate_upload("report.pdf", b"not a pdf") is not None
    assert validate_upload("report.pdf", b"") is not None
    assert validate_upload("report.pdf", b"%PDF" + b"x" * 50_000_001) is not None


def test_upload_validation_rejects_encrypted_pdf(monkeypatch):
    class Reader:
        is_encrypted = True

    monkeypatch.setattr(document_ingestion, "PdfReader", lambda _: Reader())
    assert validate_upload("encrypted.pdf", b"%PDF-1.7 test") == "The PDF is password-protected."


def test_upload_validation_rejects_empty_or_scanned_pdf(monkeypatch):
    class EmptyPage:
        def extract_text(self):
            return ""

    class EmptyReader:
        is_encrypted = False
        pages = [EmptyPage()]

    monkeypatch.setattr(document_ingestion, "PdfReader", lambda _: EmptyReader())
    assert validate_upload("scan.pdf", b"%PDF-1.7 test") == (
        "The PDF contains no readable text. Scanned PDFs are not supported."
    )


def test_upload_validation_rejects_corrupted_pdf(monkeypatch):
    def raise_corruption(_):
        raise ValueError("damaged xref table")

    monkeypatch.setattr(document_ingestion, "PdfReader", raise_corruption)
    error = validate_upload("corrupt.pdf", b"%PDF-1.7 corrupt")
    assert error is not None
    assert "could not be read" in error


def test_unreachable_pdf_url_is_reported_as_a_reachability_error(monkeypatch):
    def raise_request_error(*args, **kwargs):
        raise app.requests.RequestException("connection refused")

    monkeypatch.setattr(app.requests, "get", raise_request_error)
    try:
        app.download_pdf_safely("https://example.com/report.pdf")
    except ValueError as exc:
        assert str(exc) == "The document URL could not be reached."
    else:
        raise AssertionError("Expected URL download to fail gracefully")


def test_rag_answer_with_narrow_no_break_space_does_not_break_cp1252_stdout(monkeypatch):
    class FakeWorkflow:
        def __init__(self, **kwargs):
            self.graph = self

        def invoke(self, state):
            return {
                "answer": "Revenue\u202fwas reported in the filing.",
                "retrieved_docs": [],
            }

    monkeypatch.setattr(main, "VectorStore", lambda **kwargs: object())
    monkeypatch.setattr(main, "EmbeddingModel", lambda: object())
    monkeypatch.setattr(main, "resolve_rag_source", lambda *args, **kwargs: "fixture.pdf")
    monkeypatch.setattr(main, "RAGWorkflow", FakeWorkflow)
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)

    result = main.run_rag_pipeline(
        question="What was revenue?",
        source="fixture.pdf",
    )
    assert "\u202f" in result["answer"]
    stdout.flush()
    assert stdout.buffer.getvalue() == b""


def test_byte_dedup_is_shared_across_upload_and_url_paths(monkeypatch):
    pdf_bytes = b"%PDF-1.7 identical fixture"

    class StateStore:
        def __init__(self, table_name="documents"):
            self.indexed = {}
            self.ingest_calls = 0

        def find_source_by_hash(self, digest):
            return self.indexed.get(digest)

        def get_document_info_by_hash(self, digest):
            source = self.indexed.get(digest)
            if not source:
                return {"source": None, "chunks": None, "pages": None}
            return {"source": source, "chunks": 3, "pages": 2}

        def ingest_pdf_bytes(self, pdf_bytes, source, embedder):
            digest = app.document_hash(pdf_bytes)
            self.ingest_calls += 1
            self.indexed[digest] = source
            return {
                "source": source,
                "document_hash": digest,
                "reused": False,
                "pages": 2,
                "chunks": 3,
            }

    stores = []

    def store_factory(table_name="documents"):
        if not stores:
            stores.append(StateStore(table_name))
        return stores[0]

    monkeypatch.setattr(document_ingestion, "VectorStore", store_factory)
    monkeypatch.setattr(document_ingestion, "EmbeddingModel", lambda: object())

    first = ingest_or_reuse(pdf_bytes, "upload://report.pdf", table_name="test_documents")
    second = ingest_or_reuse(pdf_bytes, "upload://report-copy.pdf", table_name="test_documents")
    url_one = ingest_or_reuse(pdf_bytes, "https://example.com/report-a.pdf", table_name="test_documents")
    url_two = ingest_or_reuse(pdf_bytes, "https://example.com/report-b.pdf", table_name="test_documents")

    assert first["reused"] is False
    assert all(result["reused"] for result in (second, url_one, url_two))
    assert stores[0].ingest_calls == 1


def test_rag_input_mode_switches_state():
    test_app = AppTest.from_file("app.py", default_timeout=20)
    test_app.run()
    test_app.button(key="nav_RAG Documents").click().run()

    radios = [radio for radio in test_app.radio if radio.key == "rag_input_mode"]
    assert len(radios) == 1
    radios[0].set_value("Paste URL").run()
