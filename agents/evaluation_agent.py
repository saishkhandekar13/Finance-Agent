import json
import os
import re
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, TypedDict, Union

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

JUDGE_MODEL_NAME = "openai/gpt-oss-20b"
MAX_CONTEXT_CHARS = 12000
MAX_RESPONSE_CHARS = 6000

METRICS = [
    ("faithfulness", "Faithfulness"),
    ("context_relevance", "Context Relevance"),
    ("answer_completeness", "Answer Completeness"),
    ("source_attribution", "Source Attribution"),
    ("response_coherence", "Response Coherence"),
]


# --------------------------------------------------
# EVALUATION PROMPTS (FROM NOTEBOOK AGENT 4)
# --------------------------------------------------

DESCRIPTION = dedent("""\
    You are an expert RAG system evaluator with deep expertise in:
    - Information retrieval quality assessment
    - Response accuracy evaluation
    - Source attribution verification
    - Context relevance analysis
    - Natural language generation evaluation
""")

INSTRUCTIONS = dedent("""\
    Evaluate the RAG system output based on these key metrics (each scored 1 to 5):

    1. Faithfulness (1-5):
       - How accurately does the response reflect the source documents?
       - Are there any hallucinations or incorrect statements?
       - Does it maintain factual consistency?

    2. Context Relevance (1-5):
       - Are the retrieved passages relevant to the query?
       - Is important context missing?
       - Is irrelevant information included?

    3. Answer Completeness (1-5):
       - Does the response fully address the query?
       - Are all key aspects covered?
       - Is the level of detail appropriate?

    4. Source Attribution (1-5):
       - Are sources properly cited?
       - Is it clear which information comes from where?
       - Can claims be traced back to sources?

    5. Response Coherence (1-5):
       - Is the response well-structured?
       - Does it flow logically?
       - Is it easy to understand?

    Provide specific examples and explanations grounded ONLY in the supplied
    query, retrieved context, and response. Do not invent claims or citations.
""")


# --------------------------------------------------
# LANGGRAPH STATE
# --------------------------------------------------

class EvaluationState(TypedDict, total=False):
    query: str
    response: str
    context: Union[List[Any], str]
    formatted_context: str
    n_chars: int
    evaluation_json: Dict[str, Any]
    scores: Dict[str, int]
    overall_score: int
    report: str
    errors: List[str]


# --------------------------------------------------
# GROQ JUDGE MODEL
# --------------------------------------------------

def create_judge_llm(max_tokens: int = 2500) -> ChatGroq:
    """Initialize the Groq LLM-as-a-judge model."""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    return ChatGroq(
        model=JUDGE_MODEL_NAME,
        api_key=api_key,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=4,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def format_context(context: Union[List[Any], str, None]) -> str:
    """Normalize string, list[str], or RAGWorkflow retrieved_docs into text."""

    if not context:
        return ""

    if isinstance(context, str):
        return context.strip()[:MAX_CONTEXT_CHARS]

    parts = []
    for idx, item in enumerate(context, start=1):
        if isinstance(item, dict):
            metadata = item.get("metadata") or {}
            chunk_id = item.get("id", idx)
            page = metadata.get("page", "unknown")
            content = str(item.get("content", "")).strip()
            if content:
                parts.append(f"[Chunk {chunk_id} | Page {page}]\n{content}")
        else:
            text = str(item).strip()
            if text:
                parts.append(f"[Passage {idx}]\n{text}")

    joined = "\n\n".join(parts)
    if len(joined) > MAX_CONTEXT_CHARS:
        return joined[:MAX_CONTEXT_CHARS] + "\n\n[Context truncated for token budget]"
    return joined


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from LLM output, stripping optional markdown fences."""

    cleaned = str(raw_text).strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```",
        cleaned,
        re.DOTALL,
    )
    if fence_match:
        cleaned = fence_match.group(1)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not obj_match:
            raise ValueError("Judge LLM did not return valid JSON.")
        return json.loads(obj_match.group())


def _clamp_score(value: Any) -> int:
    """Convert a raw score into an integer between 1 and 5."""

    try:
        numeric = int(round(float(value)))
    except (TypeError, ValueError):
        return 1
    return max(1, min(5, numeric))


# --------------------------------------------------
# NODE 1: PREPARE EVALUATION INPUTS
# --------------------------------------------------

def prepare_evaluation_node(state: EvaluationState) -> Dict[str, Any]:
    """Validate and format query, response, and retrieved context."""

    query = (state.get("query") or "").strip()
    response = (state.get("response") or "").strip()
    errors = list(state.get("errors", []))

    if not query:
        errors.append("Evaluation query is empty.")
    if not response:
        errors.append("RAG response is empty.")

    formatted_context = format_context(state.get("context"))
    if not formatted_context:
        errors.append("Retrieved context is empty.")

    return {
        "query": query,
        "response": response,
        "formatted_context": formatted_context,
        "n_chars": len(response),
        "errors": errors,
    }


# --------------------------------------------------
# NODE 2: LLM-AS-A-JUDGE SCORING
# --------------------------------------------------

def judge_response_node(state: EvaluationState) -> Dict[str, Any]:
    """Score the RAG response across the 5 evaluation dimensions."""

    query = state.get("query", "")
    response = state.get("response", "")
    formatted_context = state.get("formatted_context", "")
    errors = list(state.get("errors", []))

    if not query or not response:
        fallback_metrics = {
            key: {
                "score": 1,
                "justification": "Cannot evaluate because query or response is empty.",
                "examples": "None available.",
                "areas_for_improvement": "Provide a non-empty query and generated response.",
            }
            for key, _ in METRICS
        }
        return {
            "evaluation_json": {
                "metrics": fallback_metrics,
                "key_recommendations": [
                    "Ensure the user query is non-empty.",
                    "Ensure the RAG workflow returns a generated response.",
                    "Ensure relevant document chunks are retrieved before judging.",
                ],
                "summary": "Evaluation could not be completed because required inputs were missing.",
            },
            "scores": {key: 1 for key, _ in METRICS},
            "overall_score": len(METRICS),
            "errors": errors,
        }

    system_prompt = dedent(f"""\
        {DESCRIPTION}

        {INSTRUCTIONS}

        Return ONLY valid JSON (no markdown fences) matching this exact schema:
        {{
            "metrics": {{
                "faithfulness": {{
                    "score": 4,
                    "justification": "...",
                    "examples": "...",
                    "areas_for_improvement": "..."
                }},
                "context_relevance": {{
                    "score": 4,
                    "justification": "...",
                    "examples": "...",
                    "areas_for_improvement": "..."
                }},
                "answer_completeness": {{
                    "score": 4,
                    "justification": "...",
                    "examples": "...",
                    "areas_for_improvement": "..."
                }},
                "source_attribution": {{
                    "score": 4,
                    "justification": "...",
                    "examples": "...",
                    "areas_for_improvement": "..."
                }},
                "response_coherence": {{
                    "score": 4,
                    "justification": "...",
                    "examples": "...",
                    "areas_for_improvement": "..."
                }}
            }},
            "key_recommendations": [
                "Recommendation 1",
                "Recommendation 2",
                "Recommendation 3"
            ],
            "summary": "Concise overall assessment."
        }}

        Strict grounding rules:
        - Base every justification and example strictly on the supplied QUERY, RETRIEVED CONTEXT, and RESPONSE.
        - If RETRIEVED CONTEXT is empty, score Faithfulness, Context Relevance, and Source Attribution as 1.
        - Scores must be integers from 1 to 5.
    """)

    bounded_response = (
        response[:MAX_RESPONSE_CHARS] + "\n[Response truncated]"
        if len(response) > MAX_RESPONSE_CHARS
        else response
    )
    context_block = formatted_context or "[No context retrieved]"

    human_prompt = dedent(f"""\
        Please evaluate this RAG system output:

        QUERY:
        {query}

        RETRIEVED CONTEXT:
        {context_block}

        RESPONSE:
        {bounded_response}
    """)

    llm = create_judge_llm(max_tokens=2500)

    try:
        llm_response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ])
        parsed = _extract_json_object(llm_response.content)
    except Exception as exc:
        errors.append(f"Judge evaluation failed: {exc}")
        parsed = {
            "metrics": {
                key: {
                    "score": 1,
                    "justification": f"Evaluation failed: {exc}",
                    "examples": "Unavailable.",
                    "areas_for_improvement": "Re-run evaluation once judge output is available.",
                }
                for key, _ in METRICS
            },
            "key_recommendations": [
                "Verify Groq API connectivity and judge model availability.",
                "Ensure retrieved context size stays within token limits.",
                "Re-run evaluation on the RAG response.",
            ],
            "summary": f"Evaluation could not be completed due to an error: {exc}",
        }

    raw_metrics = parsed.get("metrics") or {}
    normalized_metrics: Dict[str, Dict[str, Any]] = {}
    scores: Dict[str, int] = {}

    for key, _ in METRICS:
        entry = raw_metrics.get(key) or {}
        score = _clamp_score(entry.get("score"))
        scores[key] = score
        normalized_metrics[key] = {
            "score": score,
            "justification": str(entry.get("justification") or "Not provided.").strip(),
            "examples": str(entry.get("examples") or "None cited.").strip(),
            "areas_for_improvement": str(
                entry.get("areas_for_improvement") or "None noted."
            ).strip(),
        }

    overall_score = sum(scores.values())
    recommendations = [
        str(rec).strip()
        for rec in (parsed.get("key_recommendations") or [])
        if str(rec).strip()
    ]
    while len(recommendations) < 3:
        recommendations.append("No additional recommendation provided.")

    return {
        "evaluation_json": {
            "metrics": normalized_metrics,
            "key_recommendations": recommendations[:3],
            "summary": str(parsed.get("summary") or "No summary provided.").strip(),
        },
        "scores": scores,
        "overall_score": overall_score,
        "errors": errors,
    }


# --------------------------------------------------
# NODE 3: FORMAT EVALUATION REPORT
# --------------------------------------------------

def format_report_node(state: EvaluationState) -> Dict[str, Any]:
    """Render the structured RAG Evaluation Report."""

    eval_data = state.get("evaluation_json") or {}
    metrics_data = eval_data.get("metrics") or {}
    recommendations = eval_data.get("key_recommendations") or []
    summary = eval_data.get("summary", "")

    lines = [
        "# RAG Evaluation Report",
        "",
        "## Overview",
        f"- **Query:** {state.get('query', '')}",
        f"- **Response Length:** {state.get('n_chars', 0)} characters",
        f"- **Judge Model:** {JUDGE_MODEL_NAME}",
        "",
        "## Metric Scores",
        "",
    ]

    for key, label in METRICS:
        m = metrics_data.get(key, {})
        score = m.get("score", 1)
        lines.extend([
            f"### {label}: {score}/5",
            f"- **Justification:** {m.get('justification', 'Not provided.')}",
            f"- **Examples:** {m.get('examples', 'None cited.')}",
            f"- **Areas for Improvement:** {m.get('areas_for_improvement', 'None noted.')}",
            "",
        ])

    lines.extend([
        f"## Overall Score: {state.get('overall_score', 0)}/25",
        "",
        "## Key Recommendations",
    ])
    for idx, rec in enumerate(recommendations[:3], start=1):
        lines.append(f"{idx}. {rec}")

    lines.extend([
        "",
        "## Summary",
        summary,
    ])

    errors = state.get("errors") or []
    if errors:
        lines.extend(["", "## Processing Warnings"])
        for err in errors:
            lines.append(f"- {err}")

    return {"report": "\n".join(lines)}


# --------------------------------------------------
# LANGGRAPH CONSTRUCTION
# --------------------------------------------------

def create_evaluation_agent():
    """Build and compile the LangGraph Evaluation Agent."""

    workflow = StateGraph(EvaluationState)

    workflow.add_node("prepare_evaluation", prepare_evaluation_node)
    workflow.add_node("judge_response", judge_response_node)
    workflow.add_node("format_report", format_report_node)

    workflow.add_edge(START, "prepare_evaluation")
    workflow.add_edge("prepare_evaluation", "judge_response")
    workflow.add_edge("judge_response", "format_report")
    workflow.add_edge("format_report", END)

    return workflow.compile()


# --------------------------------------------------
# PUBLIC EVALUATION INTERFACES
# --------------------------------------------------

def evaluate_rag_output(
    query: str,
    response: str,
    context: Union[List[Any], str],
) -> Dict[str, Any]:
    """Run the evaluation graph and return scores, report, and warnings."""

    agent = create_evaluation_agent()
    return agent.invoke({
        "query": query,
        "response": response,
        "context": context,
        "errors": [],
    })


def run_evaluation(
    query: str,
    response: str,
    context: Union[List[Any], str],
) -> str:
    """Execute the Evaluation Agent, print the report, and return it."""

    result = evaluate_rag_output(query=query, response=response, context=context)
    report = result.get("report", "")

    print("\n" + "=" * 70)
    print("RAG EVALUATION REPORT")
    print("=" * 70 + "\n")
    print(report)

    return report


class RAGEvaluator:
    """Notebook-compatible wrapper for evaluating RAG system responses."""

    def __init__(self):
        self.agent = create_evaluation_agent()
        print("LLM-as-a-Judge Evaluator initialized successfully!")

    def evaluate(
        self,
        query: str,
        response: str,
        context: Union[List[Any], str],
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a RAG response against its query and retrieved context."""

        result = self.agent.invoke({
            "query": query,
            "response": response,
            "context": context,
            "errors": [],
        })
        print(result.get("report", ""))
        return result


# --------------------------------------------------
# MAIN EXECUTION (LIVE RAG + JUDGE TEST)
# --------------------------------------------------

if __name__ == "__main__":
    import sys

    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from agents.rag_agent import EmbeddingModel, RAGWorkflow, VectorStore

    sample_query = "What was Microsoft total revenue in FY2024?"
    source_path = str(
        (
            Path(__file__).resolve().parent.parent
            / "data"
            / "documents"
            / "microsoft-annual-report-2024.pdf"
        ).resolve()
    )

    vector_store = VectorStore(table_name="documents")
    embedder = EmbeddingModel()
    rag = RAGWorkflow(vector_store=vector_store, embedder=embedder, source=source_path)

    rag_result = rag.graph.invoke({
        "question": sample_query,
        "search_queries": [],
        "phrase_queries": [],
        "initial_docs": [],
        "retrieved_docs": [],
        "answer": "",
    })

    print("\n" + "=" * 70)
    print("RAG ANSWER BEING EVALUATED")
    print("=" * 70 + "\n")
    print(rag_result["answer"])

    run_evaluation(
        query=sample_query,
        response=rag_result["answer"],
        context=rag_result["retrieved_docs"],
    )
