from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import UUID, uuid4

from api.errors import PublicAPIError
from api.schemas.results import JOB_RESULT_MODELS
from api.services import history_service
from pydantic import ValidationError

logger = logging.getLogger(__name__)
_jobs: dict[str, dict[str, Any]] = {}
_tasks: set[asyncio.Task] = set()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _append_event(job: dict[str, Any], event_type: str, data: dict[str, Any]) -> None:
    job["events"].append(
        {
            "id": len(job["events"]) + 1,
            "type": event_type,
            "data": data,
            "created_at": _now().isoformat(),
        }
    )


async def submit(
    kind: str,
    summary: str,
    operation: Callable[[Callable[[str], None]], dict[str, Any]],
) -> str:
    job_id = uuid4()
    await asyncio.to_thread(history_service.create_run, job_id, kind, summary[:500])
    job = {
        "job_id": str(job_id),
        "kind": kind,
        "status": "queued",
        "progress": "Waiting to start",
        "created_at": _now(),
        "updated_at": _now(),
        "result": None,
        "error": None,
        "events": [],
    }
    _append_event(job, "status", {"status": "queued", "progress": job["progress"]})
    _jobs[str(job_id)] = job
    task = asyncio.create_task(_execute(job, operation))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return str(job_id)


async def _update(job: dict[str, Any], **fields: Any) -> None:
    job.update(fields)
    job["updated_at"] = _now()
    await asyncio.to_thread(
        history_service.update_run,
        UUID(job["job_id"]),
        job["status"],
        job["progress"],
        job["result"],
        job["error"],
    )


async def _execute(
    job: dict[str, Any],
    operation: Callable[[Callable[[str], None]], dict[str, Any]],
) -> None:
    loop = asyncio.get_running_loop()
    try:
        await _update(job, status="running", progress="Starting")
        _append_event(job, "status", {"status": "running", "progress": job["progress"]})

        def progress(message: str) -> None:
            if not isinstance(message, str):
                return

            def publish() -> None:
                job["progress"] = message[:160]
                job["updated_at"] = _now()
                _append_event(
                    job,
                    "progress",
                    {"status": job["status"], "progress": job["progress"]},
                )
                asyncio.create_task(
                    asyncio.to_thread(
                        history_service.update_run,
                        UUID(job["job_id"]),
                        job["status"],
                        job["progress"],
                        job["result"],
                        job["error"],
                    )
                )

            loop.call_soon_threadsafe(publish)

        result = await asyncio.to_thread(operation, progress)
        result_model = JOB_RESULT_MODELS[job["kind"]]
        try:
            validated_result = result_model.model_validate(result)
        except ValidationError:
            logger.exception("Agent job %s returned an invalid result.", job["job_id"])
            raise PublicAPIError(
                "The analysis returned an incomplete result. Please try again."
            ) from None
        safe_result = json.loads(validated_result.model_dump_json())
        await _update(
            job,
            status="completed",
            progress="Complete",
            result=safe_result,
            error=None,
        )
        _append_event(job, "completed", {"result": safe_result})
    except PublicAPIError as exc:
        await _update(
            job,
            status="failed",
            progress="Unable to complete",
            error=exc.message,
        )
        _append_event(job, "failed", {"message": exc.message})
    except Exception:
        logger.exception("Agent job %s failed.", job["job_id"])
        message = "The analysis could not be completed. Please try again."
        await _update(
            job,
            status="failed",
            progress="Unable to complete",
            error=message,
        )
        _append_event(job, "failed", {"message": message})


async def get_job(job_id: str) -> dict[str, Any] | None:
    job = _jobs.get(job_id)
    if job is not None:
        return {key: value for key, value in job.items() if key != "events"}
    try:
        return await asyncio.to_thread(history_service.get_run, UUID(job_id))
    except ValueError:
        return None


async def get_job_events(job_id: str, after_id: int = 0):
    while True:
        job = _jobs.get(job_id)
        if job is None:
            return
        pending = [event for event in job["events"] if event["id"] > after_id]
        for event in pending:
            after_id = event["id"]
            yield event
        if job["status"] in {"completed", "failed"} and after_id >= len(job["events"]):
            return
        await asyncio.sleep(0.35)
