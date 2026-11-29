from __future__ import annotations

import asyncio
import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from api.jobs.manager import submit
from api.schemas.agents import EvaluationRequest, QueryRequest, WorkflowRequest
from api.schemas.common import JobAccepted, RunRecord
from api.services import agent_service, history_service

router = APIRouter(tags=["agents"])
logger = logging.getLogger(__name__)


@router.post("/research", response_model=JobAccepted, status_code=202)
async def start_research(request: QueryRequest):
    job_id = await submit(
        "research",
        request.query,
        lambda progress: agent_service.run_research_job(request.query, progress),
    )
    return {"job_id": job_id}


@router.post("/stock/analyze", response_model=JobAccepted, status_code=202)
async def start_stock_analysis(request: QueryRequest):
    job_id = await submit(
        "stock",
        request.query,
        lambda progress: agent_service.run_stock_job(request.query, progress),
    )
    return {"job_id": job_id}


@router.post("/evaluate", response_model=JobAccepted, status_code=202)
async def start_evaluation(request: EvaluationRequest):
    job_id = await submit(
        "evaluation",
        request.query,
        lambda progress: agent_service.run_evaluation_job(
            request.query,
            request.response,
            request.context,
            progress,
        ),
    )
    return {"job_id": job_id}


@router.post("/workflow/run", response_model=JobAccepted, status_code=202)
async def start_workflow(request: WorkflowRequest):
    job_id = await submit(
        "workflow",
        request.query,
        lambda progress: agent_service.run_workflow_job(
            request.query,
            request.document_id,
            progress,
        ),
    )
    return {"job_id": job_id}


@router.get("/runs", response_model=list[RunRecord])
async def run_history(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
):
    try:
        records = await asyncio.to_thread(history_service.list_runs, limit)
    except Exception:
        logger.exception("Could not retrieve run history.")
        raise HTTPException(status_code=503, detail="Run history is temporarily unavailable.")
    return [
        {
            "job_id": record["job_id"],
            "kind": record["kind"],
            "status": record["status"],
            "summary": record["summary"],
            "report": (record.get("result") or {}).get("report"),
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
        }
        for record in records
    ]


@router.get("/runs/{job_id}/report")
async def download_report(job_id: UUID):
    try:
        report = await asyncio.to_thread(history_service.get_report, job_id)
    except Exception:
        logger.exception("Could not retrieve a saved report.")
        raise HTTPException(status_code=503, detail="The report is temporarily unavailable.")
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return Response(
        content=report["content"],
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="finance-agent-{job_id}.md"'},
    )
