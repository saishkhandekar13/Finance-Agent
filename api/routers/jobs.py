from __future__ import annotations

import json
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from api.jobs.manager import get_job, get_job_events
from api.schemas.common import JobStatus

router = APIRouter(tags=["jobs"])


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def job_status(job_id: UUID):
    job = await get_job(str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {key: value for key, value in job.items() if key != "kind"}


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: UUID, request: Request):
    job = await get_job(str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    try:
        after_id = int(request.headers.get("last-event-id", "0"))
    except ValueError:
        after_id = 0

    async def event_stream():
        async for event in get_job_events(str(job_id), after_id):
            payload = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['type']}\ndata: {payload}\n\n"
        yield ": stream-complete\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
