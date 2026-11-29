from __future__ import annotations

import json
import os
import time
import hashlib
import ipaddress
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable
from urllib.parse import urlparse

import requests

import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from agents.evaluation_agent import evaluate_rag_output
from agents.rag_agent import EmbeddingModel, RAGWorkflow, VectorStore
from agents.research_agent import create_research_agent
from agents.stock_agent import create_stock_agent
from main import create_orchestrator, list_ingested_sources, run_rag_pipeline
from ui.styles import FINANCE_AGENT_CSS
from ui.components import (
    FINANCE_PLOTLY_TEMPLATE,
    render_page_header,
    render_hero,
    render_metric_strip,
)
from ui.document_ingestion import (
    MAX_PDF_BYTES,
    ingest_or_reuse,
    pdf_metadata,
    validate_upload,
)


st.set_page_config(
    page_title="Finance Agent",
    page_icon="FI",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(FINANCE_AGENT_CSS, unsafe_allow_html=True)


def safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def validate_pdf_url(url: str) -> str | None:
    value = url.strip()
    if not value:
        return "Enter a document URL."
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Enter a valid HTTP or HTTPS URL."
    if parsed.username or parsed.password:
        return "URLs containing credentials are not supported."
    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return "Local and private-network document URLs are not supported."
    except socket.gaierror:
        return "The document host could not be resolved."
    return None


def download_pdf_safely(url: str, max_bytes: int = 50_000_000) -> tuple[bytes, str]:
    try:
        response = requests.get(
            url,
            timeout=30,
            allow_redirects=True,
            headers={"User-Agent": "Finance-Agent/1.0"},
            stream=True,
        )
    except requests.RequestException as exc:
        raise ValueError("The document URL could not be reached.") from exc
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    content_length = response.headers.get("Content-Length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise ValueError("The document exceeds the 50 MB size limit.")
        except ValueError as exc:
            if "50 MB" in str(exc):
                raise

    chunks = []
    downloaded = 0
    for chunk in response.iter_content(chunk_size=1024 * 256):
        downloaded += len(chunk)
        if downloaded > max_bytes:
            raise ValueError("The document exceeds the 50 MB size limit.")
        if chunk:
            chunks.append(chunk)
    pdf_bytes = b"".join(chunks)
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError(
            "The URL did not return a valid PDF"
            + (f" (content type: {content_type})." if content_type else ".")
        )
    return pdf_bytes, content_type


def document_hash(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def format_recall(value: Any) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_ranking(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "N/A"


def add_history(entry: Dict[str, Any]) -> None:
    st.session_state.history.insert(
        0,
        {
            "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            **entry,
        },
    )
    st.session_state.history = st.session_state.history[:20]


def render_header(kicker: str, title: str, description: str) -> None:
    render_page_header(kicker, title, description)


@st.cache_data(ttl=60)
def get_sources(table_name: str = "documents") -> tuple[list[Dict[str, Any]], str | None]:
    try:
        return list_ingested_sources(table_name), None
    except Exception as exc:
        return [], str(exc)


@st.cache_data(ttl=300)
def load_evaluation_artifact(filename: str) -> Dict[str, Any]:
    path = PROJECT_ROOT / "evaluation" / filename
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_statuses() -> Dict[str, Dict[str, str]]:
    db_sources, db_error = get_sources()
    groq_configured = bool(os.getenv("GROQ_API_KEY"))
    return {
        "Database": {
            "state": "ok" if db_error is None else "off",
            "detail": "Connected" if db_error is None else "Check failed",
        },
        "LLM": {
            "state": "ok" if groq_configured else "off",
            "detail": "Configured" if groq_configured else "Key missing",
        },
        "Agents": {
            "state": "ok",
            "detail": "Callable",
        },
    }


def render_status_sidebar() -> None:
    st.markdown('<div class="brand">FINANCE INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">Multi-Agent Financial Research Platform</div>',
        unsafe_allow_html=True,
    )
    statuses = get_statuses()
    for label, status in statuses.items():
        dot = "status-ok" if status["state"] == "ok" else "status-off"
        st.markdown(
            f'<div class="status-row"><span><span class="status-dot {dot}"></span>{label}</span>'
            f'<span>{status["detail"]}</span></div>',
            unsafe_allow_html=True,
        )


def metric_row(metrics: Iterable[tuple[str, float, str]]) -> None:
    items = list(metrics)
    columns = st.columns(len(items))
    for column, (label, value, suffix) in zip(columns, items):
        column.metric(label, f"{value:.3f}{suffix}")


def evaluation_metric_row(metrics: Iterable[tuple[str, float, bool]]) -> None:
    items = list(metrics)
    columns = st.columns(len(items))
    for column, (label, value, is_percentage) in zip(columns, items):
        rendered = f"{value * 100:.1f}% " if is_percentage else f"{value:.3f}"
        column.metric(label, rendered)


def display_markdown_report(title: str, report: str, filename: str) -> None:
    if not report:
        st.info("No report output was returned.")
        return
    st.markdown('<div class="report-box">', unsafe_allow_html=True)
    st.markdown(report)
    st.markdown("</div>", unsafe_allow_html=True)
    st.download_button(
        f"Download {title}",
        data=report,
        file_name=filename,
        mime="text/markdown",
    )


if "history" not in st.session_state:
    st.session_state.history = []
if "last_report" not in st.session_state:
    st.session_state.last_report = None


nav_items = [
    ("Overview", "Overview"),
    ("Research", "Research"),
    ("RAG Documents", "RAG Documents"),
    ("Stock Analysis", "Stock Analysis"),
    ("Evaluation", "Evaluation"),
]
if "page" not in st.session_state:
    st.session_state.page = "Overview"

st.markdown('<div class="topbar">', unsafe_allow_html=True)
brand_column, nav_column = st.columns([1.4, 5])
with brand_column:
    st.markdown('<div class="brand">Finance Agent</div>', unsafe_allow_html=True)
with nav_column:
    st.markdown('<div class="topnav-wrap">', unsafe_allow_html=True)
    nav_columns = st.columns(5)
    for column, (label, value) in zip(nav_columns, nav_items):
        with column:
            if st.button(
                label,
                key=f"nav_{value}",
                type="primary" if st.session_state.page == value else "secondary",
            ):
                st.session_state.page = value
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

page = st.session_state.page


if page == "Overview":
    render_header(
        "Executive Overview",
        "Finance Agent",
        "Financial research, document intelligence, market analysis, and evaluation.",
    )

    completed = sum(
        1 for item in st.session_state.history
        if str(item.get("status", "")).startswith("Completed")
    )
    stats = []
    if st.session_state.history:
        stats.append(("completed executions", str(completed)))
        durations = [
            float(item["duration"]) for item in st.session_state.history
            if isinstance(item.get("duration"), (int, float))
        ]
        if durations:
            stats.append(("average duration", f"{sum(durations) / len(durations):.1f}s"))
    render_hero(
        "Finance Agent",
        "Research, retrieve, analyse, and evaluate in one working agent system.",
        stats,
    )

    st.markdown('<div class="section-label">Agent capabilities</div>', unsafe_allow_html=True)
    columns = st.columns(4)
    capabilities = [
        ("01", "Web Research"),
        ("02", "RAG Documents"),
        ("03", "Stock Analysis"),
        ("04", "Evaluation"),
    ]
    for column, (number, title) in zip(columns, capabilities):
        column.markdown(
            f'<div style="border-top:1px solid #DFE2D7;padding-top:12px">'
            f'<div class="metric-label">{number}</div>'
            f'<strong style="color:#263A2B">{title}</strong></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Integrated Auto-Routing")
    route_query = st.text_input(
        "Financial research topic or company",
        placeholder="Compare Microsoft and Apple fundamentals",
    )
    route_source = st.text_input(
        "Optional RAG source filter",
        placeholder="Microsoft, Tesla, or Apple",
    )
    route_evaluate = st.checkbox(
        "Evaluate RAG output when routed to RAG",
        value=True,
    )
    if st.button("Start Financial Analysis", type="primary"):
        if not route_query.strip():
            st.warning("Enter a financial query.")
        else:
            started = time.monotonic()
            with st.spinner("Routing and executing the appropriate agent..."):
                try:
                    result = create_orchestrator().invoke({
                        "query": route_query.strip(),
                        "source": route_source.strip() or None,
                        "pdf_path": None,
                        "pdf_url": None,
                        "evaluate": route_evaluate,
                        "table_name": "documents",
                        "errors": [],
                    })
                    duration = time.monotonic() - started
                    route = result.get("route", "unknown")
                    output = result.get("output", "")
                    add_history({
                        "agent": route.title(),
                        "query": route_query.strip(),
                        "duration": round(duration, 2),
                        "status": "Completed" if not result.get("errors") else "Completed with warnings",
                    })
                    st.session_state.last_report = {
                        "title": f"{route.title()} Agent Report",
                        "report": output,
                        "evaluation": result.get("evaluation_report", ""),
                    }
                    st.success(f"Auto-routed to: {route}")
                    display_markdown_report(
                        "Agent Report",
                        output,
                        f"{route}_report.md",
                    )
                    if result.get("evaluation_report"):
                        st.markdown("#### RAG Evaluation")
                        st.markdown(result["evaluation_report"])
                    if result.get("errors"):
                        st.warning("\n".join(result["errors"]))
                except Exception as exc:
                    duration = time.monotonic() - started
                    add_history({
                        "agent": "Router",
                        "query": route_query.strip(),
                        "duration": round(duration, 2),
                        "status": f"Failed: {exc}",
                    })
                    st.error(f"Execution failed: {exc}")

    st.markdown("### Recent Execution History")
    if st.session_state.history:
        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No executions in this session.")

    sources, source_error = get_sources()
    if source_error is None:
        st.markdown("### Ingested Sources")
        if sources:
            st.dataframe(pd.DataFrame(sources), use_container_width=True, hide_index=True)
        else:
            st.caption("No indexed documents found.")


elif page == "Research":
    render_header(
        "Web Intelligence",
        "Research",
        "Financial research workspace",
    )
    query = st.text_input("Research query", placeholder="Renewable energy policy impacts on Microsoft")
    if st.button("Run Research", type="primary"):
        if not query.strip():
            st.warning("Enter a research query.")
        else:
            started = time.monotonic()
            with st.spinner("Searching the web, extracting articles, and generating the report..."):
                try:
                    graph = create_research_agent()
                    result = graph.invoke({
                        "query": query.strip(),
                        "search_results": [],
                        "articles": [],
                        "errors": [],
                    })
                    duration = time.monotonic() - started
                    report = result.get("report", "")
                    add_history({
                        "agent": "Research",
                        "query": query.strip(),
                        "duration": round(duration, 2),
                        "status": "Completed",
                    })
                    st.session_state.last_report = {
                        "title": "Web Research Report",
                        "report": report,
                        "evaluation": "",
                    }
                    display_markdown_report("Research Report", report, "research_report.md")
                    st.caption(f"Execution duration: {duration:.2f} seconds")

                    search_results = result.get("search_results", [])
                    articles = result.get("articles", [])
                    if search_results:
                        st.markdown("### Source References")
                        reference_rows = [
                            {
                                "Title": item.get("title", ""),
                                "URL": item.get("url") or item.get("href", ""),
                                "Type": item.get("source_type", ""),
                            }
                            for item in search_results
                        ]
                        st.dataframe(pd.DataFrame(reference_rows), use_container_width=True, hide_index=True)
                    if articles:
                        st.markdown("### Extracted Articles")
                        for article in articles:
                            with st.expander(article.get("title") or "Extracted article"):
                                st.write(article.get("text", ""))
                                if article.get("url"):
                                    st.write(article["url"])
                    if result.get("errors"):
                        st.warning("Processing warnings:\n" + "\n".join(f"- {error}" for error in result["errors"]))
                except Exception as exc:
                    duration = time.monotonic() - started
                    add_history({
                        "agent": "Research",
                        "query": query.strip(),
                        "duration": round(duration, 2),
                        "status": f"Failed: {exc}",
                    })
                    st.error(f"Research failed: {exc}")


elif page == "RAG Documents":
    render_header(
        "Document Intelligence",
        "RAG Documents",
        "Retrieve and analyse financial documents",
    )

    question = st.text_area(
        "Financial question",
        placeholder="What environmental targets did Apple set for 2030?",
    )
    evaluate_answer = st.checkbox("Run LLM-as-a-judge evaluation", value=True)

    selected_mode = st.radio(
        "Document input",
        ["Upload PDF", "Paste URL", "Indexed Documents"],
        horizontal=True,
        key="rag_input_mode",
    )
    uploaded_bytes = None
    uploaded_name = None
    document_url = ""
    indexed_source = None

    if selected_mode == "Upload PDF":
        uploaded = st.file_uploader(
            "PDF document",
            type=["pdf"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            uploaded_bytes = uploaded.getvalue()
            uploaded_name = uploaded.name
            st.caption(uploaded_name)

    elif selected_mode == "Paste URL":
        document_url = st.text_input(
            "Document URL",
            placeholder="https://example.com/annual-report.pdf",
            key="rag_document_url",
        )

    else:
        sources, source_error = get_sources()
        source_options = [item["source"] for item in sources]
        if source_error:
            st.error(f"Database connection failed: {source_error}")
        indexed_source = st.selectbox(
            "Already indexed document",
            options=source_options,
            index=0 if source_options else None,
            placeholder="No indexed documents available",
        )

    if st.button("Retrieve and Analyze", type="primary"):
        if not question.strip():
            st.warning("Enter a financial question.")
        else:
            started = time.monotonic()
            with st.spinner("Loading document and retrieving evidence..."):
                try:
                    resolved_source = None
                    reused = False
                    document_title = ""
                    page_count = None
                    chunk_count = None

                    if selected_mode == "Upload PDF":
                        if uploaded is None:
                            st.warning("Choose a PDF to upload.")
                            st.stop()
                        upload_error = validate_upload(uploaded_name or "", uploaded_bytes or b"")
                        if upload_error:
                            st.warning(upload_error)
                            st.stop()
                        metadata = pdf_metadata(uploaded_bytes)
                        page_count = metadata["page_count"]
                        ingest_info = ingest_or_reuse(
                            uploaded_bytes,
                            f"upload://{uploaded_name}",
                        )
                        resolved_source = ingest_info["source"]
                        reused = ingest_info["reused"]
                        document_title = uploaded_name
                        chunk_count = ingest_info.get("chunks")

                    elif selected_mode == "Paste URL":
                        url_error = validate_pdf_url(document_url)
                        if url_error:
                            st.warning(url_error)
                            st.stop()
                        pdf_bytes, _ = download_pdf_safely(document_url)
                        pdf_error = validate_upload("document.pdf", pdf_bytes)
                        if pdf_error:
                            st.warning(pdf_error)
                            st.stop()
                        ingest_info = ingest_or_reuse(pdf_bytes, document_url.strip())
                        resolved_source = ingest_info["source"]
                        reused = ingest_info["reused"]
                        document_title = document_url.strip()
                        page_count = ingest_info.get("pages")
                        chunk_count = ingest_info.get("chunks")
                        if page_count is None:
                            page_count = pdf_metadata(pdf_bytes)["page_count"]
                    else:
                        if not indexed_source:
                            st.warning("Choose an already indexed document.")
                            st.stop()
                        resolved_source = indexed_source
                        reused = True
                        document_title = indexed_source

                    if page_count is None:
                        try:
                            sources, _ = get_sources()
                            chunk_count = next(
                                (item["chunks"] for item in sources if item["source"] == resolved_source),
                                None,
                            )
                        except Exception:
                            chunk_count = None

                    metadata_columns = st.columns(4)
                    metadata_columns[0].metric("Document", document_title or "Unnamed")
                    metadata_columns[1].metric("Pages", str(page_count) if page_count is not None else "N/A")
                    metadata_columns[2].metric("Chunks", str(chunk_count) if chunk_count is not None else "N/A")
                    metadata_columns[3].success("Previously indexed" if reused else "Indexed")

                    result = run_rag_pipeline(
                        question=question.strip(),
                        source=resolved_source,
                        evaluate=evaluate_answer,
                        table_name="documents",
                    )
                    duration = time.monotonic() - started
                    docs = result.get("retrieved_docs", [])
                    add_history({
                        "agent": "RAG",
                        "query": question.strip(),
                        "duration": round(duration, 2),
                        "status": "Completed",
                    })
                    st.caption(
                        ("Reused existing indexed document" if reused else "Document indexed")
                        + f" | {resolved_source} | {duration:.2f} seconds"
                    )
                    display_markdown_report("RAG Answer", result.get("answer", ""), "rag_answer.md")

                    st.markdown("### Retrieval Pipeline")
                    pipeline = st.columns(5)
                    stages = [
                        ("1", "Vector Search"),
                        ("2", "Keyword Search"),
                        ("3", "Phrase Search"),
                        ("4", "Weighted RRF"),
                        ("5", "Final Documents"),
                    ]
                    for column, (number, label) in zip(pipeline, stages):
                        note = "No phrase queries in current node" if number == "3" else ""
                        column.markdown(
                            f'<div class="card pipeline-card">'
                            f'<div class="metric-label">{number}</div><strong>{label}</strong>'
                            f'<div class="pipeline-card-note">{note}</div></div>',
                            unsafe_allow_html=True,
                        )

                    st.markdown("### Retrieved Document Chunks")
                    if docs:
                        for index, doc in enumerate(docs, start=1):
                            metadata = safe_dict(doc.get("metadata"))
                            with st.expander(
                                f"Rank {index} | Chunk {doc.get('id', 'unknown')} "
                                f"| RRF {float(doc.get('rrf_score', 0.0)):.5f}"
                            ):
                                st.write(doc.get("content", ""))
                                st.caption(
                                    f"Page: {metadata.get('page', 'unknown')} | "
                                    f"Vector rank: {doc.get('vector_rank')} | "
                                    f"Keyword rank: {doc.get('keyword_rank')} | "
                                    f"Phrase rank: {doc.get('phrase_rank')}"
                                )
                        ranking_rows = [
                            {
                                "Rank": index,
                                "Chunk ID": doc.get("id"),
                                "RRF Score": doc.get("rrf_score"),
                                "Vector Rank": doc.get("vector_rank"),
                                "Keyword Rank": doc.get("keyword_rank"),
                                "Phrase Rank": doc.get("phrase_rank"),
                                "Page": safe_dict(doc.get("metadata")).get("page"),
                            }
                            for index, doc in enumerate(docs, start=1)
                        ]
                        st.dataframe(pd.DataFrame(ranking_rows), use_container_width=True, hide_index=True)
                    else:
                        st.info("The retrieval step returned no document chunks.")

                    if result.get("evaluation"):
                        st.markdown("### RAG Answer Evaluation")
                        eval_result = result["evaluation"]
                        scores = safe_dict(eval_result.get("scores"))
                        if scores:
                            metric_row(
                                (label, float(score), "/5")
                                for label, score in scores.items()
                            )
                        st.markdown(eval_result.get("report", ""))
                        st.session_state.last_report = {
                            "title": "RAG Answer and Evaluation",
                            "report": result.get("answer", "")
                            + "\n\n"
                            + eval_result.get("report", ""),
                            "evaluation": eval_result,
                        }
                except Exception as exc:
                    duration = time.monotonic() - started
                    add_history({
                        "agent": "RAG",
                        "query": question.strip(),
                        "duration": round(duration, 2),
                        "status": f"Failed: {exc}",
                    })
                    st.error(f"RAG execution failed: {exc}")

    st.markdown("### Existing RAG Evaluation")
    artifact = load_evaluation_artifact("benchmark_results.json")
    aggregate = safe_dict(artifact.get("aggregate_metrics"))
    if aggregate:
        evaluation_metric_row([
            ("Recall@5", aggregate["recall@5"], True),
            ("Recall@10", aggregate["recall@10"], True),
            ("Recall@20", aggregate["recall@20"], True),
            ("MRR", aggregate["mrr"], False),
            ("nDCG@10", aggregate["ndcg@10"], False),
        ])
        st.caption(
            f"Based on {safe_dict(artifact.get('benchmark_configuration')).get('question_count', 'unknown')} "
            "document questions from the existing benchmark artifact."
        )
    else:
        st.caption("No benchmark evaluation artifact was available.")


elif page == "Stock Analysis":
    render_header(
        "Market Intelligence",
        "Stock Analysis",
        "Company data and comparative analysis",
    )
    query = st.text_input(
        "Company names or ticker symbols",
        placeholder="Microsoft, Apple",
    )
    if st.button("Run Stock Analysis", type="primary"):
        if not query.strip():
            st.warning("Enter one or more companies or ticker symbols.")
        else:
            started = time.monotonic()
            with st.spinner("Retrieving market data and generating the comparative report..."):
                try:
                    graph = create_stock_agent()
                    result = graph.invoke({
                        "query": query.strip(),
                        "companies": [],
                        "stock_data": {},
                        "analysis": "",
                        "report": "",
                        "errors": [],
                    })
                    duration = time.monotonic() - started
                    add_history({
                        "agent": "Stock",
                        "query": query.strip(),
                        "duration": round(duration, 2),
                        "status": "Completed",
                    })
                    report = result.get("report", "")
                    display_markdown_report("Stock Analysis Report", report, "stock_analysis_report.md")
                    st.caption(f"Execution duration: {duration:.2f} seconds")

                    stock_data = safe_dict(result.get("stock_data"))
                    if stock_data:
                        st.markdown("### Company Data")
                        overview_rows = []
                        for ticker, data in stock_data.items():
                            company_info = safe_dict(data.get("company_info"))
                            price = safe_dict(data.get("stock_price"))
                            fundamentals = safe_dict(data.get("fundamentals"))
                            overview_rows.append({
                                "Ticker": ticker,
                                "Company": company_info.get("longName") or company_info.get("shortName") or data.get("requested_name"),
                                "Sector": company_info.get("sector"),
                                "Industry": company_info.get("industry"),
                                "Currency": fundamentals.get("currency"),
                                "Latest Price": price.get("regularMarketPrice"),
                                "Market Cap": fundamentals.get("marketCap"),
                            })
                        st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

                        chart_rows = []
                        for ticker, data in stock_data.items():
                            for record in data.get("historical_prices") or []:
                                chart_rows.append({
                                    "Ticker": ticker,
                                    "Date": record.get("Date") or record.get("Datetime"),
                                    "Close": record.get("Close"),
                                })
                        chart_df = pd.DataFrame(chart_rows)
                        if not chart_df.empty and go is not None:
                            chart_df["Date"] = pd.to_datetime(chart_df["Date"], errors="coerce")
                            chart_df = chart_df.dropna(subset=["Date", "Close"])
                            fig = go.Figure()
                            for ticker in chart_df["Ticker"].dropna().unique():
                                series = chart_df[chart_df["Ticker"] == ticker]
                                fig.add_trace(go.Scatter(
                                    x=series["Date"],
                                    y=series["Close"],
                                    mode="lines",
                                    name=ticker,
                                ))
                            fig.update_layout(
                                title="Historical Daily Closing Prices",
                                xaxis_title="Date",
                                yaxis_title="Closing Price",
                                template=FINANCE_PLOTLY_TEMPLATE,
                                height=420,
                            )
                            st.plotly_chart(fig, use_container_width=True)

                        for ticker, data in stock_data.items():
                            with st.expander(f"{ticker} details"):
                                st.markdown("**Company Overview**")
                                st.json(safe_dict(data.get("company_info")))
                                st.markdown("**Stock Price**")
                                st.json(safe_dict(data.get("stock_price")))
                                st.markdown("**Financial Fundamentals**")
                                st.json(safe_dict(data.get("fundamentals")))
                                st.markdown("**Analyst Recommendations**")
                                st.dataframe(
                                    pd.DataFrame(data.get("analyst_recommendations") or []),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                                st.markdown("**Company News**")
                                news = data.get("company_news") or []
                                if news:
                                    for item in news:
                                        title = item.get("title") or "Untitled"
                                        publisher = item.get("publisher")
                                        published = item.get("published_date")
                                        st.write(f"- {title}" + (f" — {publisher}" if publisher else "") + (f" ({published})" if published else ""))
                                else:
                                    st.caption("No company news returned.")
                                if data.get("retrieval_errors"):
                                    st.warning("\n".join(f"- {error}" for error in data["retrieval_errors"]))
                    else:
                        st.info("No company stock data was returned.")
                    if result.get("errors"):
                        st.warning("Processing warnings:\n" + "\n".join(f"- {error}" for error in result["errors"]))
                    st.session_state.last_report = {
                        "title": "Stock Analysis Report",
                        "report": report,
                        "evaluation": "",
                    }
                except Exception as exc:
                    duration = time.monotonic() - started
                    add_history({
                        "agent": "Stock",
                        "query": query.strip(),
                        "duration": round(duration, 2),
                        "status": f"Failed: {exc}",
                    })
                    st.error(f"Stock analysis failed: {exc}")


elif page == "Evaluation":
    render_header(
        "Quality & Performance",
        "Evaluation",
        "Retrieval quality and report quality",
    )

    st.markdown('<div class="section-divider"></div><div class="section-label">Retrieval quality (RAG)</div>', unsafe_allow_html=True)
    st.markdown("### RAG Retrieval Evaluation")
    ablation = load_evaluation_artifact("ablation_results.json")
    aggregate = safe_dict(ablation.get("aggregate_metrics"))
    if aggregate:
        selected_methods = [
            method
            for method in ("vector_only", "hybrid_rrf", "keyword_or")
            if method in aggregate
        ]
        metric_names = ["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"]
        chart_df = pd.DataFrame([
            {"Method": method, "Metric": metric, "Score": aggregate[method].get(metric, 0)}
            for method in selected_methods
            for metric in metric_names
        ])
        if go is not None:
            fig = go.Figure()
            for method in selected_methods:
                values = [aggregate[method].get(metric, 0) for metric in metric_names]
                fig.add_trace(go.Bar(
                    x=["Recall@5", "Recall@10", "Recall@20", "MRR", "nDCG@10"],
                    y=values,
                    name=method,
                ))
            fig.update_layout(
                barmode="group",
                yaxis=dict(range=[0, 1]),
                template=FINANCE_PLOTLY_TEMPLATE,
                height=420,
                title="Retrieval Ablation Comparison",
            )
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            chart_df.pivot(index="Method", columns="Metric", values="Score").reset_index(),
            use_container_width=True,
            hide_index=True,
        )
        benchmark = load_evaluation_artifact("benchmark_results.json")
        benchmark_aggregate = safe_dict(safe_dict(benchmark).get("aggregate_metrics"))
        if benchmark_aggregate:
            st.markdown("#### Current Hybrid Benchmark")
            evaluation_metric_row([
                ("Recall@5", benchmark_aggregate["recall@5"], True),
                ("Recall@10", benchmark_aggregate["recall@10"], True),
                ("Recall@20", benchmark_aggregate["recall@20"], True),
                ("MRR", benchmark_aggregate["mrr"], False),
                ("nDCG@10", benchmark_aggregate["ndcg@10"], False),
            ])
        rerank = load_evaluation_artifact("rerank_results.json")
        rerank_aggregate = safe_dict(safe_dict(rerank).get("aggregate_metrics"))
        if rerank_aggregate:
            st.markdown("#### Reranking Ablation")
            rerank_df = pd.DataFrame([
                {"Configuration": name, **safe_dict(metrics)}
                for name, metrics in rerank_aggregate.items()
            ])
            st.dataframe(rerank_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No existing RAG ablation artifact was found.")

    st.markdown('<div class="section-divider"></div><div class="section-label">Report quality</div>', unsafe_allow_html=True)
    st.markdown("### Automated RAG Response Evaluation")
    eval_query = st.text_area("Query", key="evaluation_query")
    eval_response = st.text_area("Generated response", height=180, key="evaluation_response")
    eval_context = st.text_area(
        "Retrieved context",
        height=220,
        key="evaluation_context",
        placeholder="Paste retrieved chunk text or leave empty to test a missing-context case.",
    )
    if st.button("Run Evaluation Agent", type="primary"):
        if not eval_query.strip() or not eval_response.strip():
            st.warning("Query and generated response are required.")
        else:
            with st.spinner("Running the existing Groq LLM-as-a-judge graph..."):
                try:
                    evaluation = evaluate_rag_output(
                        query=eval_query.strip(),
                        response=eval_response.strip(),
                        context=eval_context.strip() or [],
                    )
                    scores = safe_dict(evaluation.get("scores"))
                    if scores:
                        st.markdown("#### Individual Scores")
                        metric_row(
                            (label, float(score), "/5")
                            for label, score in scores.items()
                        )
                    overall = evaluation.get("overall_score")
                    if overall is not None:
                        st.metric("Overall Score", f"{overall}/25")
                    evaluation_json = safe_dict(evaluation.get("evaluation_json"))
                    summary = evaluation_json.get("summary")
                    if summary:
                        st.markdown("#### Summary")
                        st.write(summary)
                    recommendations = evaluation_json.get("key_recommendations") or []
                    if recommendations:
                        st.markdown("#### Key Recommendations")
                        for recommendation in recommendations:
                            st.write(f"- {recommendation}")
                    metrics = safe_dict(evaluation_json.get("metrics"))
                    if metrics:
                        st.markdown("#### Evaluation Dimensions")
                        for label, metric in metrics.items():
                            with st.expander(label.replace("_", " ").title()):
                                st.metric("Score", f"{metric.get('score', 0)}/5")
                                st.write("**Justification:**", metric.get("justification", ""))
                                st.write("**Examples:**", metric.get("examples", ""))
                                st.write("**Areas for improvement:**", metric.get("areas_for_improvement", ""))
                    if evaluation.get("errors"):
                        st.warning("\n".join(f"- {error}" for error in evaluation["errors"]))
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")
