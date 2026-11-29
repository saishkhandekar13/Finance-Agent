from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobAccepted(APIModel):
    job_id: str
    status: Literal["queued"] = "queued"


class JobStatus(APIModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: str
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    error: str | None = None


class RunRecord(APIModel):
    job_id: str
    kind: str
    status: str
    summary: str
    report: str | None = None
    created_at: datetime
    updated_at: datetime
