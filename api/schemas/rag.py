from typing import Any

from pydantic import Field, HttpUrl, field_validator

from api.schemas.common import APIModel


class IngestURLRequest(APIModel):
    url: HttpUrl


class RAGQueryRequest(APIModel):
    query: str = Field(min_length=1, max_length=4000)
    document_id: str = Field(min_length=1, max_length=128)

    @field_validator("query", "document_id")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field must not be blank.")
        return value.strip()


class DocumentRecord(APIModel):
    document_id: str
    title: str
    chunks: int
    pages: int | None = None
    document_hash: str | None = None


class IngestResult(APIModel):
    title: str
    document_id: str
    document_hash: str
    pages: int | None = None
    chunks: int | None = None
    reused: bool


class RetrievedChunk(APIModel):
    content: str
    page: int | str | None = None
    chunk_id: int | str | None = None
    rank_score: float | None = None
    document_title: str | None = None


class RAGResult(APIModel):
    answer: str
    document_title: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    evaluation: dict[str, Any] | None = None


class RetrievalEvaluation(APIModel):
    benchmark_question_count: int
    metrics: dict[str, float]
    display_metrics: dict[str, str]
    ablation: dict[str, dict[str, float]]
