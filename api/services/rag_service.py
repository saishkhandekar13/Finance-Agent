from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import socket
import threading
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
import psycopg
from pypdf import PdfReader

from agents.rag_agent import EmbeddingModel, VectorStore
from main import run_rag_pipeline

from api.config import (
    MAX_PDF_BYTES,
    PROJECT_ROOT,
    RAG_TABLE_NAME,
    database_connection_kwargs,
)
from api.errors import PublicAPIError
from api.services.presentation import safe_report

logger = logging.getLogger(__name__)
_hash_locks: dict[str, threading.Lock] = {}
_hash_locks_guard = threading.Lock()
_ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}


def format_metric(name: str, value: float) -> str:
    if name.startswith("recall@"):
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def validate_pdf(data: bytes, filename: str) -> dict[str, Any]:
    if not filename.lower().endswith(".pdf"):
        raise PublicAPIError("Choose a PDF file.")
    if not data:
        raise PublicAPIError("The PDF file is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise PublicAPIError("The PDF exceeds the configured file size limit.", 413)
    if not data.startswith(b"%PDF-"):
        raise PublicAPIError("This file is not a valid PDF.")
    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise PublicAPIError("Password-protected PDFs are not supported.")
        pages = len(reader.pages)
        if not pages:
            raise PublicAPIError("The PDF has no pages.")
        readable_pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]
    except PublicAPIError:
        raise
    except Exception as exc:
        logger.info("PDF validation failed: %s", type(exc).__name__)
        raise PublicAPIError("The PDF is damaged or could not be opened.") from exc
    if not any(text.strip() for text in readable_pages):
        raise PublicAPIError(
            "This PDF contains no selectable text. It may be scanned; OCR is not available."
        )
    metadata = reader.metadata
    title = str(metadata.title).strip() if metadata and metadata.title else ""
    return {"pages": pages, "title": title}


def _validate_public_host(host: str) -> None:
    if not host or host.casefold() in {"localhost", "localhost.localdomain"}:
        raise PublicAPIError("This document address is not allowed.")
    try:
        literal = ipaddress.ip_address(host.split("%", 1)[0])
        addresses = {str(literal)}
    except ValueError:
        try:
            addresses = {entry[4][0] for entry in socket.getaddrinfo(host, None)}
        except socket.gaierror as exc:
            raise PublicAPIError("The document host could not be reached.") from exc
    if not addresses:
        raise PublicAPIError("The document host could not be reached.")
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        if not ip.is_global:
            raise PublicAPIError("Private and internal network addresses are not allowed.")


def _validated_url(url: str) -> tuple[str, str]:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise PublicAPIError("Enter a valid HTTP or HTTPS document link.")
    if parsed.username or parsed.password:
        raise PublicAPIError("Links containing sign-in credentials are not supported.")
    _validate_public_host(parsed.hostname)
    return url, parsed.hostname


def download_pdf(url: str) -> tuple[bytes, str, str]:
    current_url = url
    for _ in range(6):
        _validated_url(current_url)
        try:
            response = requests.get(
                current_url,
                timeout=(5, 20),
                allow_redirects=False,
                stream=True,
                headers={"User-Agent": "Finance-Agent/1.0"},
            )
        except requests.RequestException as exc:
            raise PublicAPIError("The document link could not be reached.") from exc
        try:
            if response.is_redirect:
                location = response.headers.get("Location")
                if not location:
                    raise PublicAPIError("The document link returned an invalid redirect.")
                current_url = urljoin(current_url, location)
                continue
            if response.status_code >= 400:
                raise PublicAPIError("The document link could not be reached.")
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type not in _ALLOWED_CONTENT_TYPES:
                raise PublicAPIError("The link did not return a supported PDF content type.")
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_PDF_BYTES:
                        raise PublicAPIError("The PDF exceeds the configured file size limit.", 413)
                except ValueError as exc:
                    raise PublicAPIError("The document link returned invalid size information.") from exc
            chunks = []
            total = 0
            for chunk in response.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_PDF_BYTES:
                    raise PublicAPIError("The PDF exceeds the configured file size limit.", 413)
                chunks.append(chunk)
            data = b"".join(chunks)
            clean_source = urlsplit(current_url)
            source = urlunsplit(
                (clean_source.scheme, clean_source.netloc, clean_source.path, "", "")
            )
            filename = Path(clean_source.path).name or "online-document.pdf"
            if not filename.lower().endswith(".pdf"):
                filename = "online-document.pdf"
            return data, source, filename
        except requests.RequestException as exc:
            raise PublicAPIError("The document link could not be reached.") from exc
        finally:
            response.close()
    raise PublicAPIError("The document link has too many redirects.")


def _lock_for_hash(digest: str) -> threading.Lock:
    with _hash_locks_guard:
        return _hash_locks.setdefault(digest, threading.Lock())


@contextmanager
def _database_hash_lock(digest: str):
    with psycopg.connect(**database_connection_kwargs()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (digest,),
            )
        yield


def ingest_pdf_bytes(data: bytes, filename: str, source: str) -> dict[str, Any]:
    validated = validate_pdf(data, filename)
    digest = hashlib.sha256(data).hexdigest()
    vector_store = VectorStore(table_name=RAG_TABLE_NAME)
    with _lock_for_hash(digest), _database_hash_lock(digest):
        existing_source = vector_store.find_source_by_hash(digest)
        if existing_source:
            info = vector_store.get_document_info_by_hash(digest)
            return {
                "title": validated["title"] or filename,
                "document_id": digest,
                "document_hash": digest,
                "pages": info.get("pages") or validated["pages"],
                "chunks": info.get("chunks"),
                "reused": True,
            }
        try:
            result = vector_store.ingest_pdf_bytes(
                pdf_bytes=data,
                source=source,
                embedder=EmbeddingModel(),
            )
        except Exception:
            logger.exception("PDF ingestion failed.")
            raise PublicAPIError("The PDF could not be indexed. Please try again.") from None
        return {
            "title": validated["title"] or filename,
            "document_id": digest,
            "document_hash": digest,
            "pages": result.get("pages") or validated["pages"],
            "chunks": result.get("chunks"),
            "reused": bool(result.get("reused", False)),
        }


def ingest_uploaded_pdf(data: bytes, filename: str, progress=None) -> dict[str, Any]:
    if progress:
        progress("Validating your PDF")
    digest = hashlib.sha256(data).hexdigest()
    source = f"upload://{digest}/{Path(filename).name}"
    if progress:
        progress("Checking for an existing document")
    result = ingest_pdf_bytes(data, filename, source)
    if progress:
        progress("Document is ready")
    return result


def ingest_url_pdf(url: str, progress=None) -> dict[str, Any]:
    if progress:
        progress("Checking the document link")
    data, source, filename = download_pdf(url)
    if progress:
        progress("Validating your PDF")
    result = ingest_pdf_bytes(data, filename, source)
    if progress:
        progress("Document is ready")
    return result


def _document_rows() -> list[dict[str, Any]]:
    try:
        store = VectorStore(table_name=RAG_TABLE_NAME)
        with store._get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT metadata->>'source',
                       COUNT(id),
                       MAX(CAST(metadata->>'page_count' AS INTEGER)),
                       MAX(metadata->>'document_hash')
                FROM {store.table_name}
                WHERE metadata->>'source' IS NOT NULL
                  AND metadata->>'source' <> ''
                GROUP BY metadata->>'source'
                ORDER BY metadata->>'source'
                """
            )
            rows = cursor.fetchall()
        documents = []
        for source, chunks, pages, document_hash in rows:
            identity = document_hash or hashlib.sha256(source.encode("utf-8")).hexdigest()
            source_path = urlsplit(source).path if source.startswith(("http://", "https://")) else source
            filename = Path(source_path.replace("\\", "/")).name
            if source.startswith("upload://") and "/" in source:
                filename = source.rsplit("/", 1)[-1]
            documents.append(
                {
                    "document_id": identity,
                    "title": filename or "Indexed document",
                    "source": source,
                    "chunks": int(chunks),
                    "pages": int(pages) if pages is not None else None,
                }
            )
        return documents
    except Exception:
        logger.exception("Unable to list indexed documents.")
        raise PublicAPIError("Indexed documents are temporarily unavailable.", 503) from None


def list_documents() -> list[dict[str, Any]]:
    return [
        {
            "document_id": item["document_id"],
            "title": item["title"],
            "chunks": item["chunks"],
            "pages": item["pages"],
        }
        for item in _document_rows()
    ]


def resolve_document_source(document_id: str) -> dict[str, str]:
    document = next(
        (item for item in _document_rows() if item["document_id"] == document_id),
        None,
    )
    if not document:
        raise PublicAPIError("Choose an indexed document.", 404)
    return {"source": document["source"], "title": document["title"]}


def query_document(query: str, document_id: str, progress=None) -> dict[str, Any]:
    document = resolve_document_source(document_id)
    source = document["source"]
    if progress:
        progress("Searching the selected document")
    try:
        result = run_rag_pipeline(
            question=query,
            source=source,
            evaluate=False,
            table_name=RAG_TABLE_NAME,
        )
    except Exception:
        logger.exception("Document question could not be answered.")
        raise PublicAPIError("The document search could not be completed.", 500) from None
    chunks = []
    for doc in result.get("retrieved_docs") or []:
        metadata = doc.get("metadata") or {}
        chunks.append(
            {
                "content": doc.get("content", ""),
                "page": metadata.get("page"),
                "chunk_id": doc.get("id"),
                "rank_score": doc.get("rrf_score"),
                "document_title": document["title"],
            }
        )
    if progress:
        progress("Preparing the answer and source notes")
    return {
        "answer": safe_report(result.get("answer", "")),
        "document_title": document["title"],
        "retrieved_chunks": chunks,
        "evaluation": result.get("evaluation"),
    }


def evaluation_results() -> dict[str, Any]:
    evaluation_dir = PROJECT_ROOT / "evaluation"
    try:
        benchmark = json.loads(
            (evaluation_dir / "benchmark_results.json").read_text(encoding="utf-8")
        )
        ablation = json.loads(
            (evaluation_dir / "ablation_results.json").read_text(encoding="utf-8")
        )
        benchmark_metrics = benchmark.get("aggregate_metrics") or {}
        hybrid = benchmark_metrics.get("hybrid_rrf") or {}
        if not hybrid:
            hybrid = (ablation.get("aggregate_metrics") or {}).get("hybrid_rrf") or {}
        if not hybrid:
            return {
                "benchmark_question_count": 0,
                "metrics": {},
                "display_metrics": {},
                "ablation": {},
            }
        raw_ablation = ablation.get("aggregate_metrics") or {}
        metrics = {
            key: float(hybrid[key])
            for key in ("recall@5", "recall@10", "recall@20", "mrr", "ndcg@10")
            if key in hybrid
        }
        return {
            "benchmark_question_count": int(
                (benchmark.get("configuration") or {}).get(
                    "question_count",
                    (ablation.get("configuration") or {}).get("question_count", 0),
                )
            ),
            "metrics": metrics,
            "display_metrics": {
                key: format_metric(key, value) for key, value in metrics.items()
            },
            "ablation": {
                method: {
                    key: float(value)
                    for key, value in metrics.items()
                    if key in {"recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"}
                }
                for method, metrics in raw_ablation.items()
                if isinstance(metrics, dict)
            },
        }
    except FileNotFoundError:
        logger.info("Evaluation benchmark artifacts are not available.")
        return {
            "benchmark_question_count": 0,
            "metrics": {},
            "display_metrics": {},
            "ablation": {},
        }
    except Exception:
        logger.exception("Could not read existing evaluation artifacts.")
        raise PublicAPIError("Evaluation results are temporarily unavailable.", 503) from None
