from __future__ import annotations

import logging
from typing import Any

from api.config import RAG_TABLE_NAME
from api.errors import PublicAPIError
from agents.evaluation_agent import evaluate_rag_output
from agents.research_agent import create_research_agent
from main import create_orchestrator

from api.services.presentation import safe_report, safe_source_url, source_domain
from api.services.rag_service import resolve_document_source
from api.services.stock_service import analyze_stock

logger = logging.getLogger(__name__)
_EVALUATION_LABELS = {
    "faithfulness": "Faithfulness",
    "context_relevance": "Context relevance",
    "answer_completeness": "Answer completeness",
    "source_attribution": "Source attribution",
    "response_coherence": "Response coherence",
}


def _evaluation_result(result: dict[str, Any]) -> dict[str, Any] | None:
    errors = result.get("errors") or []
    judge_error = next(
        (str(error) for error in errors if str(error).startswith("Judge evaluation failed:")),
        None,
    )
    if judge_error:
        logger.error("The evaluation judge failed: %s", judge_error)
        return None

    scores = result.get("scores") or {}
    if not scores:
        return None
    evaluation_json = result.get("evaluation_json") or {}
    metric_details = evaluation_json.get("metrics") or {}
    lines = ["## Report quality"]
    for key, score in scores.items():
        label = _EVALUATION_LABELS.get(key, "Evaluation dimension")
        lines.extend(["", f"### {label}: {score}/5"])
        detail = metric_details.get(key) or {}
        for field, heading in (
            ("justification", "Assessment"),
            ("examples", "Evidence"),
            ("areas_for_improvement", "Areas for improvement"),
        ):
            value = detail.get(field)
            if value:
                lines.extend(["", f"**{heading}:** {value}"])
    summary = evaluation_json.get("summary")
    if summary:
        lines.extend(["", "## Summary", str(summary)])

    return {
        "report": safe_report("\n".join(lines)),
        "scores": scores,
        "overall_score": result.get("overall_score"),
        "summary": summary,
        "recommendations": evaluation_json.get("key_recommendations") or [],
    }


def run_research_job(query: str, progress=None) -> dict[str, Any]:
    if progress:
        progress("Searching current sources")
    graph = create_research_agent()
    result = graph.invoke(
        {"query": query, "search_results": [], "articles": [], "errors": []}
    )
    results = result.get("search_results") or []
    sources = []
    seen = set()
    for item in results:
        url = item.get("url") or item.get("href")
        public_url = safe_source_url(url)
        if not public_url or public_url in seen:
            continue
        seen.add(public_url)
        sources.append(
            {
                "title": item.get("title") or source_domain(public_url) or "Source",
                "url": public_url,
                "domain": source_domain(public_url),
                "type": item.get("source_type"),
            }
        )
    report = safe_report(result.get("report", ""))
    if not sources:
        report = (
            "## Research update\n\n"
            "No verifiable sources were returned for this search. Try a more specific query."
        )
    return {"report": report, "sources": sources}


def run_stock_job(query: str, progress=None) -> dict[str, Any]:
    return analyze_stock(query, progress)


def run_evaluation_job(
    query: str,
    response: str,
    context: str | list[dict[str, Any]],
    progress=None,
) -> dict[str, Any]:
    if progress:
        progress("Evaluating the report")
    result = evaluate_rag_output(query=query, response=response, context=context)
    evaluated = _evaluation_result(result)
    if evaluated is None:
        raise PublicAPIError("The response could not be evaluated. Please try again.")
    return evaluated


def run_workflow_job(query: str, document_id: str | None, progress=None) -> dict[str, Any]:
    if progress:
        progress("Routing the request through the existing Finance Agent workflow")
    source = (
        resolve_document_source(document_id)["source"]
        if document_id
        else None
    )
    workflow = create_orchestrator()
    result = workflow.invoke(
        {
            "query": query,
            "source": source,
            "pdf_path": None,
            "pdf_url": None,
            "evaluate": False,
            "table_name": RAG_TABLE_NAME,
            "errors": [],
            "workflow_mode": "sequential",
            "stage_outputs": {},
            "retrieved_docs": [],
        }
    )
    stage_outputs = result.get("stage_outputs") or {}
    raw_evaluation = result.get("workflow_evaluation") or {}
    evaluation = _evaluation_result(raw_evaluation) if raw_evaluation else None
    visible_stages = [
        (title, safe_report(report))
        for title, report in stage_outputs.items()
        if title != "Report evaluation" and isinstance(report, str) and report.strip()
    ]
    if evaluation:
        visible_stages.append(("Report evaluation", evaluation["report"]))
    report = "\n\n---\n\n".join(
        f"## {title}\n\n{content}" for title, content in visible_stages
    )
    return {
        "report": report,
        "stages": [
            {"title": title, "report": content}
            for title, content in visible_stages
        ],
        "evaluation": (
            {
                "scores": evaluation["scores"],
                "overall_score": evaluation["overall_score"],
                "summary": evaluation["summary"],
            }
            if evaluation is not None
            else None
        ),
        "disclaimer": "For informational purposes only; not personalized investment advice.",
    }
