import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from agents.evaluation_agent import evaluate_rag_output
from agents.rag_agent import EmbeddingModel, RAGWorkflow, VectorStore
from agents.research_agent import run_research
from agents.stock_agent import run_stock_analysis

ROUTER_MODEL_NAME = "openai/gpt-oss-20b"


# --------------------------------------------------
# RAG HELPERS
# --------------------------------------------------

def list_ingested_sources(table_name: str = "documents") -> List[Dict[str, Any]]:
    """Return available document sources and chunk counts from PostgreSQL."""

    store = VectorStore(table_name=table_name)
    with store._get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT metadata->>'source' AS source, COUNT(id) AS chunk_count
                FROM {store.table_name}
                WHERE metadata->>'source' IS NOT NULL
                  AND metadata->>'source' <> ''
                GROUP BY 1
                ORDER BY 1
                """
            )
            rows = cur.fetchall()

    return [{"source": row[0], "chunks": int(row[1])} for row in rows]


def resolve_rag_source(
    source_hint: Optional[str],
    table_name: str = "documents",
) -> str:
    """Match an explicit source or short name against ingested PostgreSQL sources."""

    sources = list_ingested_sources(table_name=table_name)
    if not sources:
        raise ValueError(
            f"No documents found in PostgreSQL table '{table_name}'. "
            "Pass --pdf or --url to ingest a document first."
        )

    if not source_hint:
        if len(sources) == 1:
            return sources[0]["source"]
        available = "\n".join(
            f"  - {item['source']} ({item['chunks']} chunks)"
            for item in sources
        )
        raise ValueError(
            "Multiple documents are ingested; specify --source, --pdf, or --url.\n"
            f"Available sources:\n{available}"
        )

    hint = source_hint.strip()
    for item in sources:
        if item["source"] == hint:
            return item["source"]

    matches = [
        item["source"]
        for item in sources
        if hint.lower() in item["source"].lower()
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Source filter '{hint}' matched multiple documents: {matches}"
        )

    available = "\n".join(
        f"  - {item['source']} ({item['chunks']} chunks)"
        for item in sources
    )
    raise ValueError(
        f"No ingested document matched '{hint}'.\nAvailable sources:\n{available}"
    )


def run_rag_pipeline(
    question: str,
    source: Optional[str] = None,
    pdf_path: Optional[str] = None,
    pdf_url: Optional[str] = None,
    evaluate: bool = False,
    table_name: str = "documents",
) -> Dict[str, Any]:
    """Run RAG document QA and optionally evaluate the output with LLM-as-a-judge."""

    if not question or not question.strip():
        raise ValueError("RAG question cannot be empty.")

    clean_question = question.strip()
    vector_store = VectorStore(table_name=table_name)
    embedder = EmbeddingModel()

    if pdf_path:
        ingest_info = vector_store.ingest_pdf_file(
            file_path=pdf_path,
            embedder=embedder,
        )
        resolved_source = ingest_info["source"]
    elif pdf_url:
        ingest_info = vector_store.ingest_pdf(
            url=pdf_url,
            embedder=embedder,
        )
        resolved_source = ingest_info["source"]
    else:
        resolved_source = resolve_rag_source(source, table_name=table_name)

    workflow = RAGWorkflow(
        vector_store=vector_store,
        embedder=embedder,
        source=resolved_source,
    )
    rag_result = workflow.graph.invoke({
        "question": clean_question,
        "search_queries": [],
        "phrase_queries": [],
        "initial_docs": [],
        "retrieved_docs": [],
        "answer": "",
    })

    answer = rag_result.get("answer", "")
    retrieved_docs = rag_result.get("retrieved_docs", [])

    eval_result = None
    if evaluate:
        eval_result = evaluate_rag_output(
            query=clean_question,
            response=answer,
            context=retrieved_docs,
        )

    return {
        "source": resolved_source,
        "answer": answer,
        "retrieved_docs": retrieved_docs,
        "evaluation": eval_result,
    }


# --------------------------------------------------
# LANGGRAPH AUTO-ROUTING ORCHESTRATOR
# --------------------------------------------------

class OrchestratorState(TypedDict, total=False):
    query: str
    route: str
    source: Optional[str]
    pdf_path: Optional[str]
    pdf_url: Optional[str]
    evaluate: bool
    table_name: str
    output: str
    evaluation_report: str
    errors: List[str]
    workflow_mode: str
    stage_outputs: Dict[str, str]
    retrieved_docs: List[Dict[str, Any]]
    workflow_evaluation: Dict[str, Any]


def _heuristic_route(query: str, has_doc_target: bool) -> str:
    """Deterministic fallback router when LLM classification is unavailable."""

    if has_doc_target:
        return "rag"

    q_lower = query.lower()
    stock_cues = (
        "stock", "ticker", "share price", "p/e", "pe ratio", "eps",
        "market cap", "52-week", "52 week", "analyst recommendation",
        "nvda", "nvidia", "amd", "intc", "intel", "tsm", "aapl", "apple",
        "msft", "microsoft", "tsla", "tesla", "googl", "amzn", "meta",
    )
    rag_cues = (
        "uploaded pdf", "annual report", "impact report",
        "environmental progress report", "in the report", "in the document",
        "according to the pdf", "chunk",
    )

    if any(cue in q_lower for cue in rag_cues):
        return "rag"
    if any(cue in q_lower for cue in stock_cues) or re.search(r"\b[A-Z]{2,5}\b", query):
        return "stock"
    return "research"


def route_query_node(state: OrchestratorState) -> Dict[str, Any]:
    """Classify the query into 'stock', 'rag', or 'research'."""

    if state.get("workflow_mode") == "sequential":
        return {"route": "full_workflow"}

    query = state["query"]
    has_doc_target = bool(
        state.get("source") or state.get("pdf_path") or state.get("pdf_url")
    )
    if has_doc_target:
        return {"route": "rag"}

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {"route": _heuristic_route(query, has_doc_target=False)}

    try:
        llm = ChatGroq(
            model=ROUTER_MODEL_NAME,
            api_key=api_key,
            temperature=0.0,
            max_tokens=128,
            max_retries=2,
            model_kwargs={"response_format": {"type": "json_object"}},
        )
        res = llm.invoke([
            SystemMessage(
                content=(
                    "Classify the user's financial query into exactly one agent:\n"
                    '- "stock": analyzing or comparing public company stock prices, tickers, '
                    "valuations, fundamentals, or analyst ratings via Yahoo Finance.\n"
                    '- "rag": asking questions about a specific ingested PDF report '
                    "(e.g., Apple Environmental Progress Report, Tesla Impact Report, "
                    "Microsoft Annual Report 2024).\n"
                    '- "research": broad financial/industry web research, trends, or news.\n'
                    'Return ONLY JSON: {"route": "stock" | "rag" | "research"}'
                )
            ),
            HumanMessage(content=query),
        ])
        parsed = json.loads(str(res.content))
        route = str(parsed.get("route", "")).strip().lower()
        if route in {"stock", "rag", "research"}:
            return {"route": route}
    except Exception:
        pass

    return {"route": _heuristic_route(query, has_doc_target=False)}


def execute_stock_node(state: OrchestratorState) -> Dict[str, Any]:
    report = run_stock_analysis(state["query"])
    stages = dict(state.get("stage_outputs", {}))
    stages["Stock analysis"] = report
    return {"output": report, "stage_outputs": stages}


def execute_research_node(state: OrchestratorState) -> Dict[str, Any]:
    report = run_research(state["query"])
    stages = dict(state.get("stage_outputs", {}))
    stages["Research"] = report
    return {"output": report, "stage_outputs": stages}


def execute_rag_node(state: OrchestratorState) -> Dict[str, Any]:
    errors = list(state.get("errors", []))
    source = state.get("source")
    pdf_path = state.get("pdf_path")
    pdf_url = state.get("pdf_url")

    # Infer known document source when auto-routed without --source.
    if not source and not pdf_path and not pdf_url:
        q_lower = state["query"].lower()
        for keyword in ("microsoft", "tesla", "apple"):
            if keyword in q_lower:
                source = keyword
                break

    try:
        res = run_rag_pipeline(
            question=state["query"],
            source=source,
            pdf_path=pdf_path,
            pdf_url=pdf_url,
            evaluate=bool(state.get("evaluate", False)),
            table_name=state.get("table_name", "documents"),
        )
        eval_report = (
            (res.get("evaluation") or {}).get("report", "")
            if res.get("evaluation")
            else ""
        )
        stages = dict(state.get("stage_outputs", {}))
        stages["Document analysis"] = res.get("answer", "")
        return {
            "output": res.get("answer", ""),
            "evaluation_report": eval_report,
            "stage_outputs": stages,
            "retrieved_docs": res.get("retrieved_docs", []),
        }
    except Exception as exc:
        errors.append(f"RAG execution failed: {exc}")
        stages = dict(state.get("stage_outputs", {}))
        error_output = (
            "The selected document could not be analyzed."
            if state.get("workflow_mode") == "sequential"
            else f"Error: {exc}"
        )
        stages["Document analysis"] = error_output
        return {
            "output": error_output,
            "errors": errors,
            "stage_outputs": stages,
        }


def execute_workflow_evaluation_node(state: OrchestratorState) -> Dict[str, Any]:
    """Evaluate the document-grounded answer produced by the existing RAG agent."""
    stages = dict(state.get("stage_outputs", {}))
    rag_answer = stages.get("Document analysis", "")
    retrieved_docs = state.get("retrieved_docs", [])
    evaluation = None
    evaluation_report = ""

    if rag_answer and retrieved_docs:
        evaluation = evaluate_rag_output(
            query=state["query"],
            response=rag_answer,
            context=retrieved_docs,
        )
        evaluation_report = evaluation.get("report", "")
        if evaluation_report:
            stages["Report evaluation"] = evaluation_report

    combined_report = "\n\n---\n\n".join(
        f"## {title}\n\n{content}"
        for title, content in stages.items()
        if content.strip()
    )
    return {
        "output": combined_report,
        "stage_outputs": stages,
        "workflow_evaluation": evaluation,
        "evaluation_report": evaluation_report,
    }


def _workflow_path(next_stage: str):
    def select_stage(state: OrchestratorState) -> str:
        return next_stage if state.get("workflow_mode") == "sequential" else "end"

    return select_stage


def create_orchestrator():
    """Build and compile the top-level Finance Report Analysis router graph."""

    workflow = StateGraph(OrchestratorState)
    workflow.add_node("route_query", route_query_node)
    workflow.add_node("stock", execute_stock_node)
    workflow.add_node("research", execute_research_node)
    workflow.add_node("rag", execute_rag_node)
    workflow.add_node("workflow_evaluation", execute_workflow_evaluation_node)

    workflow.add_edge(START, "route_query")
    workflow.add_conditional_edges(
        "route_query",
        lambda state: state.get("route", "research"),
        {
            "stock": "stock",
            "research": "research",
            "rag": "rag",
            "full_workflow": "research",
        },
    )
    workflow.add_conditional_edges(
        "research",
        _workflow_path("rag"),
        {"rag": "rag", "end": END},
    )
    workflow.add_conditional_edges(
        "rag",
        _workflow_path("stock"),
        {"stock": "stock", "end": END},
    )
    workflow.add_conditional_edges(
        "stock",
        _workflow_path("workflow_evaluation"),
        {"workflow_evaluation": "workflow_evaluation", "end": END},
    )
    workflow.add_edge("workflow_evaluation", END)

    return workflow.compile()


# --------------------------------------------------
# INTERACTIVE MODE & CLI
# --------------------------------------------------

def interactive_menu() -> None:
    """Interactive terminal menu for running any of the Finance agents."""

    print("\n" + "=" * 70)
    print("FINANCE REPORT ANALYSIS AGENT")
    print("=" * 70)
    print("Select mode:")
    print("  1. Auto-route query")
    print("  2. Stock Analysis Agent (Yahoo Finance)")
    print("  3. Web Research Agent (DuckDuckGo + Newspaper4k)")
    print("  4. RAG Document QA Agent (PostgreSQL + pgvector)")
    print("  5. List ingested RAG documents")
    print("  0. Exit")

    choice = input("\nEnter choice [0-5]: ").strip()
    if choice == "0":
        return

    if choice == "5":
        sources = list_ingested_sources()
        print("\nIngested documents:")
        for idx, item in enumerate(sources, start=1):
            print(f"  {idx}. {item['source']} ({item['chunks']} chunks)")
        return

    if choice == "1":
        query = input("\nEnter your financial query: ").strip()
        if not query:
            print("Query cannot be empty.")
            return
        orchestrator = create_orchestrator()
        result = orchestrator.invoke({"query": query, "errors": []})
        print(f"\n[Routed to: {result.get('route')}]")
        return

    if choice == "2":
        query = input("\nEnter stock analysis query (e.g., Compare NVDA and AMD): ").strip()
        run_stock_analysis(query)
        return

    if choice == "3":
        query = input("\nEnter research topic: ").strip()
        run_research(query)
        return

    if choice == "4":
        sources = list_ingested_sources()
        print("\nAvailable ingested documents:")
        for idx, item in enumerate(sources, start=1):
            print(f"  {idx}. {item['source']} ({item['chunks']} chunks)")
        print("  Or enter a local .pdf path / https:// URL.")
        selection = input("\nSelect document number, name filter, path, or URL: ").strip()

        pdf_path = None
        pdf_url = None
        source = None
        if selection.isdigit() and 1 <= int(selection) <= len(sources):
            source = sources[int(selection) - 1]["source"]
        elif selection.lower().startswith(("http://", "https://")):
            pdf_url = selection
        elif selection.lower().endswith(".pdf") and Path(selection).exists():
            pdf_path = selection
        else:
            source = selection or None

        question = input("Enter your question: ").strip()
        eval_choice = input("Run LLM-as-a-judge evaluation? [y/N]: ").strip().lower()
        run_rag_pipeline(
            question=question,
            source=source,
            pdf_path=pdf_path,
            pdf_url=pdf_url,
            evaluate=(eval_choice == "y"),
        )
        return

    print(f"Unknown option: {choice}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Finance Report Analysis Agent CLI",
    )
    subparsers = parser.add_subparsers(dest="command")

    # auto
    auto_p = subparsers.add_parser("auto", help="Auto-route a query via LangGraph")
    auto_p.add_argument("query", help="Financial query")
    auto_p.add_argument("--source", help="Optional ingested RAG source filter")
    auto_p.add_argument("--pdf", dest="pdf_path", help="Optional local PDF path")
    auto_p.add_argument("--url", dest="pdf_url", help="Optional PDF URL")
    auto_p.add_argument(
        "--evaluate",
        action="store_true",
        help="Run LLM-as-a-judge evaluation when routed to RAG",
    )
    auto_p.add_argument("--table", default="documents", help="PostgreSQL table name")

    # stock
    stock_p = subparsers.add_parser("stock", help="Run Stock Analysis Agent")
    stock_p.add_argument("query", help="Company/ticker analysis query")

    # research
    res_p = subparsers.add_parser("research", help="Run Web Research Agent")
    res_p.add_argument("query", help="Financial research topic")

    # rag
    rag_p = subparsers.add_parser("rag", help="Run RAG Document QA Agent")
    rag_p.add_argument("question", help="Question to answer from PDF")
    rag_p.add_argument("--source", help="Substring or exact source in PostgreSQL")
    rag_p.add_argument("--pdf", dest="pdf_path", help="Local PDF file to ingest")
    rag_p.add_argument("--url", dest="pdf_url", help="PDF URL to ingest")
    rag_p.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate the RAG answer with LLM-as-a-judge",
    )
    rag_p.add_argument("--table", default="documents", help="PostgreSQL table name")

    # sources
    src_p = subparsers.add_parser("sources", help="List ingested RAG documents")
    src_p.add_argument("--table", default="documents", help="PostgreSQL table name")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        interactive_menu()
        return 0

    if args.command == "sources":
        sources = list_ingested_sources(table_name=args.table)
        if not sources:
            print(f"No documents found in table '{args.table}'.")
            return 0
        print(f"Ingested documents in '{args.table}':")
        for item in sources:
            print(f"- {item['source']} ({item['chunks']} chunks)")
        return 0

    if args.command == "stock":
        run_stock_analysis(args.query)
        return 0

    if args.command == "research":
        run_research(args.query)
        return 0

    if args.command == "rag":
        run_rag_pipeline(
            question=args.question,
            source=args.source,
            pdf_path=args.pdf_path,
            pdf_url=args.pdf_url,
            evaluate=args.evaluate,
            table_name=args.table,
        )
        return 0

    if args.command == "auto":
        orchestrator = create_orchestrator()
        result = orchestrator.invoke({
            "query": args.query,
            "source": args.source,
            "pdf_path": args.pdf_path,
            "pdf_url": args.pdf_url,
            "evaluate": args.evaluate,
            "table_name": args.table,
            "errors": [],
        })
        print(f"\n[Auto-routed to: {result.get('route')}]")
        if result.get("errors"):
            for err in result["errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
