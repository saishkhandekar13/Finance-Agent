
import os
import json
from datetime import datetime, timezone
from typing import TypedDict, List, Dict, Any
from textwrap import dedent

from dotenv import load_dotenv
from ddgs import DDGS
from newspaper import Article

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"


# --------------------------------------------------
# ORIGINAL RESEARCH PROMPTS
# --------------------------------------------------

DESCRIPTION = dedent("""\
    You are an elite research analyst in the financial services domain.
    Your expertise encompasses:

    - Deep investigative financial research and analysis
    - fact-checking and source verification
    - Data-driven reporting and visualization
    - Expert interview synthesis
    - Trend analysis and future predictions
    - Complex topic simplification
    - Ethical practices
    - Balanced perspective presentation
    - Global context integration
""")

INSTRUCTIONS = dedent("""\
    1. Research Phase
       - Search for 5 authoritative sources on the topic
       - Prioritize recent publications and expert opinions
       - Identify key stakeholders and perspectives

    2. Analysis Phase
       - Extract and verify critical information
       - Cross-reference facts across multiple sources
       - Identify emerging patterns and trends
       - Evaluate conflicting viewpoints

    3. Writing Phase
       - Craft an attention-grabbing headline
       - Structure content in Financial Report style
       - Include relevant quotes and statistics
       - Maintain objectivity and balance
       - Explain complex concepts clearly

    4. Quality Control
       - Verify all facts and attributions
       - Ensure narrative flow and readability
       - Add context where necessary
       - Include future implications
""")

EXPECTED_OUTPUT = dedent("""\
    # {Compelling Headline}

    ## Executive Summary
    {Concise overview of key findings and significance}

    ## Background & Context
    {Historical context and importance}
    {Current landscape overview}

    ## Key Findings
    {Main discoveries and analysis}
    {Expert insights and quotes}
    {Statistical evidence}

    ## Impact Analysis
    {Current implications}
    {Stakeholder perspectives}
    {Industry/societal effects}

    ## Future Outlook
    {Emerging trends}
    {Expert predictions}
    {Potential challenges and opportunities}

    ## Expert Insights
    {Notable quotes and analysis from industry leaders}
    {Contrasting viewpoints}

    ## Sources & Methodology
    {List of primary sources with key contributions}
    {Research methodology overview}

    ---
    Research conducted by Financial Agent
    Credit Rating Style Report
    Published: {current_date}
    Last Updated: {current_time}
""")


# --------------------------------------------------
# LANGGRAPH STATE
# --------------------------------------------------

class ResearchState(TypedDict, total=False):
    query: str
    search_results: List[Dict[str, Any]]
    articles: List[Dict[str, str]]
    report: str
    errors: List[str]


# --------------------------------------------------
# GROQ MODEL
# --------------------------------------------------

def create_llm(max_tokens=3200):
    """Initialize the original Groq model."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    return ChatGroq(
        model=MODEL_NAME,
        api_key=api_key,
        temperature=0.2,
        max_tokens=max_tokens,
        max_retries=4
    )


# --------------------------------------------------
# NODE 1: RESEARCH
# --------------------------------------------------

def research_node(state: ResearchState) -> Dict[str, Any]:
    """Search the web and news using DuckDuckGo."""

    query = state["query"]
    results = []
    errors = []

    try:
        with DDGS(timeout=15) as ddgs:
            try:
                web_results = list(
                    ddgs.text(query, max_results=5)
                )
                for result in web_results:
                    url = result.get("url") or result.get("href") or ""
                    if "bing.com/aclick" in url:
                        continue
                    result["source_type"] = "web"
                    if not result.get("url") and url:
                        result["url"] = url
                    results.append(result)
            except Exception as exc:
                errors.append(f"DuckDuckGo web search failed: {exc}")

            try:
                news_results = list(
                    ddgs.news(query, max_results=5)
                )
                for result in news_results:
                    result["source_type"] = "news"
                    if not result.get("url") and result.get("href"):
                        result["url"] = result["href"]
                    results.append(result)
            except Exception as exc:
                errors.append(f"DuckDuckGo news search failed: {exc}")

    except Exception as exc:
        errors.append(f"DuckDuckGo search client failed: {exc}")

    return {
        "search_results": results,
        "errors": errors
    }


# --------------------------------------------------
# NODE 2: ARTICLE EXTRACTION
# --------------------------------------------------

def article_extraction_node(
    state: ResearchState
) -> Dict[str, Any]:
    """Extract article content using Newspaper4k."""

    articles = []
    errors = list(state.get("errors", []))

    seen_urls = set()

    for result in state.get("search_results", []):

        url = result.get("url") or result.get("href")

        if not url or url in seen_urls:
            continue

        seen_urls.add(url)

        try:
            article = Article(url, request_timeout=15)
            article.download()
            article.parse()

            if article.text.strip():
                articles.append({
                    "title": article.title or result.get("title", ""),
                    "url": url,
                    "text": article.text[:2000],
                    "source_type": result.get("source_type", "web")
                })

        except Exception as exc:
            errors.append(
                f"Article extraction failed for {url}: {exc}"
            )

        # Limit extraction to five articles.
        if len(articles) >= 5:
            break

    return {
        "articles": articles,
        "errors": errors
    }


# --------------------------------------------------
# NODE 3: REPORT GENERATION
# --------------------------------------------------

def report_generation_node(
    state: ResearchState
) -> Dict[str, Any]:
    """Generate the financial research report using Groq."""

    query = state["query"]
    search_results = state.get("search_results", [])
    articles = state.get("articles", [])
    errors = state.get("errors", [])

    if not search_results and not articles:
        error_lines = "\n".join(f"- {err}" for err in errors) if errors else "- No search results or articles retrieved."
        return {
            "report": (
                f"# Financial Research Report: {query}\n\n"
                "Unable to generate a grounded research report because no web or news sources were retrieved.\n\n"
                "## Errors\n"
                f"{error_lines}\n"
            )
        }

    llm = create_llm(max_tokens=3200)

    compact_search_results = [
        {
            "title": r.get("title"),
            "url": r.get("url") or r.get("href"),
            "snippet": (r.get("body") or "")[:300],
            "source_type": r.get("source_type"),
        }
        for r in search_results
    ]

    research_material = {
        "search_results": compact_search_results,
        "extracted_articles": articles,
        "research_errors": errors
    }

    now_utc = datetime.now(timezone.utc)
    current_date = now_utc.strftime("%Y-%m-%d")
    current_time = now_utc.strftime("%H:%M UTC")

    system_prompt = dedent(f"""\
        {DESCRIPTION}

        Follow these instructions carefully:

        {INSTRUCTIONS}

        Expected report structure:

        {EXPECTED_OUTPUT}

        Use the provided research material as evidence.
        Cite source titles and URLs in the report.
        Only state quantitative figures, percentages, dates, or quotations that explicitly appear in research_material.
        If a source failed extraction (e.g., listed in research_errors), do not fill in numbers or claims from memory for that source.
        Do not invent statistics, quotations, or facts.
        Clearly identify information that could not be verified.
        If sources disagree, explain the disagreement.
    """)

    human_prompt = dedent(f"""\
        Research topic:

        {query}

        Current UTC date: {current_date}
        Current UTC time: {current_time}

        Research material:

        {json.dumps(research_material, indent=2, ensure_ascii=False)}

        Prepare a comprehensive financial research report.
    """)

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ])

    return {
        "report": response.content
    }


# --------------------------------------------------
# LANGGRAPH CONSTRUCTION
# --------------------------------------------------

def create_research_agent():
    """Build and compile the LangGraph Research Agent."""

    workflow = StateGraph(ResearchState)

    workflow.add_node("research", research_node)
    workflow.add_node("article_extraction", article_extraction_node)
    workflow.add_node("report_generation", report_generation_node)

    workflow.add_edge(START, "research")
    workflow.add_edge("research", "article_extraction")
    workflow.add_edge("article_extraction", "report_generation")
    workflow.add_edge("report_generation", END)

    return workflow.compile()


# --------------------------------------------------
# RUN RESEARCH
# --------------------------------------------------

def run_research(query: str) -> str:
    """Execute the Research Agent and return its report."""

    if not query or not query.strip():
        raise ValueError("Research query cannot be empty.")

    agent = create_research_agent()

    result = agent.invoke({
        "query": query.strip(),
        "search_results": [],
        "articles": [],
        "errors": []
    })

    report = result.get("report", "")

    print("\n" + "=" * 70)
    print("FINANCIAL RESEARCH REPORT")
    print("=" * 70 + "\n")
    print(report)

    if result.get("errors"):
        print("\nPROCESSING WARNINGS:")
        for error in result["errors"]:
            print("-", error)

    return report


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    run_research(
        "Analyze the current state and future implications "
        "of artificial intelligence in Finance"
    )
