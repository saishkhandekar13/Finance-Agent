from typing import Any

from pydantic import Field, field_validator

from api.schemas.common import APIModel


class QueryRequest(APIModel):
    query: str = Field(min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A query is required.")
        return value.strip()


class EvaluationRequest(APIModel):
    query: str = Field(min_length=1, max_length=4000)
    response: str = Field(min_length=1, max_length=30000)
    context: str | list[dict[str, Any]] = Field(default="", max_length=30000)

    @field_validator("query", "response")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field must not be blank.")
        return value.strip()


class WorkflowRequest(QueryRequest):
    document_id: str | None = Field(default=None, max_length=128)

    @field_validator("document_id")
    @classmethod
    def document_id_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Choose a document or leave this field empty.")
        return value.strip() if value else None
