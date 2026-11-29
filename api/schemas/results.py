from __future__ import annotations

from pydantic import Field

from api.schemas.common import APIModel
from api.schemas.rag import IngestResult, RAGResult


class SourceReference(APIModel):
    title: str
    url: str
    domain: str
    type: str | None = None


class ResearchResult(APIModel):
    report: str
    sources: list[SourceReference] = Field(default_factory=list)


class PricePoint(APIModel):
    date: str
    close: float


class CompanySummary(APIModel):
    name: str
    ticker: str
    sector: str | None = None
    currency: str | None = None
    latest_price: float | None = None
    previous_close: float | None = None
    history: list[PricePoint] = Field(default_factory=list)


class StockResult(APIModel):
    report: str
    key_takeaways: str | None = None
    companies: list[CompanySummary] = Field(default_factory=list)
    retrieved_at: str | None = None
    disclaimer: str


class EvaluationResult(APIModel):
    report: str
    scores: dict[str, float] = Field(default_factory=dict)
    overall_score: float | None = None
    summary: str | None = None
    recommendations: list[str] = Field(default_factory=list)


class WorkflowEvaluation(APIModel):
    scores: dict[str, float] = Field(default_factory=dict)
    overall_score: float | None = None
    summary: str | None = None


class WorkflowStage(APIModel):
    title: str
    report: str


class WorkflowResult(APIModel):
    report: str
    stages: list[WorkflowStage] = Field(default_factory=list)
    evaluation: WorkflowEvaluation | None = None
    disclaimer: str


JOB_RESULT_MODELS: dict[str, type[APIModel]] = {
    "research": ResearchResult,
    "stock": StockResult,
    "document_upload": IngestResult,
    "document_url": IngestResult,
    "document_query": RAGResult,
    "evaluation": EvaluationResult,
    "workflow": WorkflowResult,
}
