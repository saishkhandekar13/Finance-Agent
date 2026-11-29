from __future__ import annotations

import hashlib
from io import BytesIO
from typing import Any

from pypdf import PdfReader

from agents.rag_agent import EmbeddingModel, VectorStore


MAX_PDF_BYTES = 50_000_000


def validate_upload(file_name: str, pdf_bytes: bytes, max_bytes: int = MAX_PDF_BYTES) -> str | None:
    if not file_name or not file_name.lower().endswith(".pdf"):
        return "Upload a file with a .pdf extension."
    if not pdf_bytes:
        return "The uploaded PDF is empty."
    if len(pdf_bytes) > max_bytes:
        limit_mb = max(1, round(max_bytes / 1_000_000))
        return f"The uploaded PDF exceeds the {limit_mb} MB size limit."
    if not pdf_bytes.startswith(b"%PDF"):
        return "The uploaded file is not a valid PDF."
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            return "The PDF is password-protected."
        if len(reader.pages) == 0:
            return "The PDF contains no pages."
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        if not text.strip():
            return "The PDF contains no readable text. Scanned PDFs are not supported."
    except Exception as exc:
        return f"The PDF could not be read: {exc}"
    return None


def pdf_metadata(pdf_bytes: bytes) -> dict[str, Any]:
    reader = PdfReader(BytesIO(pdf_bytes))
    return {
        "page_count": len(reader.pages),
        "document_hash": hashlib.sha256(pdf_bytes).hexdigest(),
    }


def ingest_or_reuse(
    pdf_bytes: bytes,
    source: str,
    table_name: str = "documents",
) -> dict[str, Any]:
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    vector_store = VectorStore(table_name=table_name)
    existing_source = vector_store.find_source_by_hash(digest)
    if existing_source:
        existing_info = vector_store.get_document_info_by_hash(digest)
        return {
            "source": existing_source,
            "document_hash": digest,
            "reused": True,
            "pages": existing_info.get("pages"),
            "chunks": existing_info.get("chunks"),
        }

    ingest_info = vector_store.ingest_pdf_bytes(
        pdf_bytes=pdf_bytes,
        source=source,
        embedder=EmbeddingModel(),
    )
    ingest_info["reused"] = False
    return ingest_info
