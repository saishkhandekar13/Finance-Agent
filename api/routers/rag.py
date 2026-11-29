from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.config import MAX_PDF_BYTES
from api.jobs.manager import submit
from api.schemas.common import JobAccepted
from api.schemas.rag import (
    DocumentRecord,
    IngestURLRequest,
    RAGQueryRequest,
    RetrievalEvaluation,
)
from api.services import rag_service

router = APIRouter(prefix="/rag", tags=["documents"])


@router.get("/documents", response_model=list[DocumentRecord])
async def documents():
    return await asyncio.to_thread(rag_service.list_documents)


@router.post("/ingest/upload", response_model=JobAccepted, status_code=202)
async def upload_document(
    file: Annotated[UploadFile, File()],
):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1][:200]
    if not filename:
        raise HTTPException(status_code=400, detail="Choose a PDF file.")
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="The PDF exceeds the configured file size limit.")
    await file.close()
    job_id = await submit(
        "document_upload",
        f"PDF upload: {filename}",
        lambda progress: rag_service.ingest_uploaded_pdf(content, filename, progress),
    )
    return {"job_id": job_id}


@router.post("/ingest/url", response_model=JobAccepted, status_code=202)
async def ingest_url(request: IngestURLRequest):
    url = str(request.url)
    job_id = await submit(
        "document_url",
        "PDF link ingestion",
        lambda progress: rag_service.ingest_url_pdf(url, progress),
    )
    return {"job_id": job_id}


@router.post("/query", response_model=JobAccepted, status_code=202)
async def query_document(request: RAGQueryRequest):
    job_id = await submit(
        "document_query",
        request.query,
        lambda progress: rag_service.query_document(
            request.query,
            request.document_id,
            progress,
        ),
    )
    return {"job_id": job_id}


@router.get("/evaluation-results", response_model=RetrievalEvaluation)
async def retrieval_evaluation():
    return await asyncio.to_thread(rag_service.evaluation_results)
