
import os
import re
import json
import math
from datetime import datetime, timezone
from textwrap import dedent
from typing import TypedDict, List, Dict, Any

import yfinance as yf
import pandas as pd

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"

HISTORY_PERIOD = "1y"
MAX_NEWS_ITEMS = 3

COMPANY_STOPWORDS = {
    "A", "I", "AI", "PE", "EPS", "US", "UK", "EU", "USD", "EUR",
    "CEO", "CFO", "CTO", "GDP", "IPO", "ETF", "SEC", "ROI", "ROE",
    "EV", "YOY", "QOQ", "TTM", "FY", "IT", "VS", "AND", "OR", "THE",
    "FOR", "IN", "ON", "OF", "TO", "BY", "AT", "IS", "ARE",
}

# Common company-name aliases.
COMPANY_ALIASES = {
    "apple": "AAPL",
    "apple inc": "AAPL",
    "microsoft": "MSFT",
    "microsoft corporation": "MSFT",
    "nvidia": "NVDA",
    "amd": "AMD",
    "advanced micro devices": "AMD",
    "intel": "INTC",
    "tsmc": "TSM",
    "taiwan semiconductor": "TSM",
    "taiwan semiconductor manufacturing company": "TSM",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "meta platforms": "META",
    "tesla": "TSLA",
}


# --------------------------------------------------
# ORIGINAL STOCK ANALYSIS PROMPTS
# --------------------------------------------------

DESCRIPTION = dedent("""\
    You are a seasoned credit rating analyst with deep expertise
    in financial markets, company fundamentals and stock analysis.

    Your responsibilities include:

    - Financial statement and fundamental analysis
    - Equity market research
    - Comparative company analysis
    - Industry and competitive positioning
    - Market sentiment evaluation
    - Risk identification
    - Evidence-based financial reporting
    - Explaining complex financial terminology
""")

INSTRUCTIONS = dedent("""\
    Follow these steps for comprehensive financial analysis:

    1. Market Overview
       - Latest available stock price
       - 52-week high and low
       - Historical price movements
       - Recent company news

    2. Financial Deep Dive
       - P/E ratio
       - Market capitalization
       - Earnings per share (EPS)
       - Other available financial fundamentals
       - Analyst recommendations

    3. Market Context
       - Industry trends and positioning
       - Competitive analysis
       - Market sentiment indicators
       - Comparison of companies where applicable

    Reporting style:
       - Begin with an executive summary
       - Use tables for financial data
       - Include clear section headers
       - Highlight key insights with bullet points
       - Compare metrics to industry averages only when
         reliable comparison data is available
       - Explain technical financial terminology
       - End with a forward-looking analysis

    Risk Disclosure:
       - Highlight potential risk factors
       - Note market uncertainties
       - Mention relevant regulatory concerns
       - Distinguish historical performance from future expectations

    Evidence requirements:
       - Use retrieved Yahoo Finance data as factual evidence
       - Never invent missing financial metrics
       - Identify unavailable information explicitly
       - Distinguish reported facts from analytical interpretation
       - Do not present analyst opinions as guaranteed outcomes
       - Do not fabricate industry averages or competitor statistics
       - Mention data retrieval dates and currencies where available
""")


EXPECTED_OUTPUT = dedent("""\
    # Stock Market Analysis Report

    ## 1. Executive Summary
    Overall findings and major observations.

    ## 2. Market Overview
    Current stock prices and 52-week trading ranges.

    ## 3. Financial Deep Dive
    Financial fundamentals and analyst recommendations.

    ## 4. Historical Performance
    Historical price movements and observed trends.

    ## 5. Comparative Company Analysis
    Comparison of market capitalization, P/E, EPS,
    analyst sentiment and historical performance.

    ## 6. Market Context
    Industry positioning, competitive advantages
    and market sentiment.

    ## 7. Company News
    Relevant recent news and potential implications.

    ## 8. Key Insights
    Major findings and important observations.

    ## 9. Risks and Uncertainties
    Financial, operational, market and regulatory risks.

    ## 10. Forward-Looking Analysis
    Opportunities, challenges and possible future developments.

    ## 11. Methodology and Data Limitations
    Data sources, retrieval date and unavailable metrics.

    ## Risk Disclosure
    This report is informational and is not personalized
    investment advice.
""")


# --------------------------------------------------
# LANGGRAPH STATE
# --------------------------------------------------

class StockAnalysisState(TypedDict, total=False):
    query: str
    companies: List[Dict[str, str]]
    stock_data: Dict[str, Dict[str, Any]]
    analysis: str
    report: str
    errors: List[str]


# --------------------------------------------------
# JSON SERIALIZATION
# --------------------------------------------------

def make_serializable(value):
    """Convert pandas, numpy and datetime values into JSON-safe data."""

    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(k): make_serializable(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_serializable(v) for v in value]

    if isinstance(value, pd.DataFrame):
        return make_serializable(
            value.reset_index().to_dict(orient="records")
        )

    if isinstance(value, pd.Series):
        return make_serializable(value.to_dict())

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if hasattr(value, "item"):
        try:
            return make_serializable(value.item())
        except (ValueError, TypeError):
            pass

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


# --------------------------------------------------
# GROQ MODEL
# --------------------------------------------------

def create_llm(max_tokens=2048):
    """Initialize the existing Groq model."""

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
# TICKER IDENTIFICATION
# --------------------------------------------------

def identify_companies_node(
    state: StockAnalysisState
) -> Dict[str, Any]:
    """Identify company names and ticker symbols from the query."""

    query = state["query"]
    errors = list(state.get("errors", []))

    system_prompt = dedent("""\
        You identify publicly traded companies from financial queries.

        Extract every company that the user wants analyzed or compared.

        Return ONLY valid JSON in this exact format:

        {
            "companies": [
                {
                    "name": "Apple",
                    "ticker": "AAPL"
                }
            ]
        }

        Rules:
        - Resolve company names to their likely stock ticker.
        - Preserve explicitly supplied ticker symbols.
        - Do not invent companies.
        - Do not include companies mentioned only as unrelated examples.
        - If no company can be identified, return an empty list.
        - Do not include markdown fences.
    """)

    try:
        response = create_llm(max_tokens=512).invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ])

        content = response.content

        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", item))
                if isinstance(item, dict) else str(item)
                for item in content
            )

        raw_text = str(content).strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw_text, re.DOTALL)
        if fence_match:
            raw_text = fence_match.group(1)

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            match = re.search(
                r'\{\s*"companies"\s*:\s*\[.*?\]\s*\}',
                raw_text,
                re.DOTALL
            )
            if not match:
                raise ValueError("Invalid company identification response.")
            parsed = json.loads(match.group())

        companies = parsed.get("companies", [])

    except Exception as exc:
        errors.append(f"Company identification failed: {exc}")
        companies = []

    # Add common aliases when the LLM did not identify them.
    if not companies:
        normalized_query = query.lower()

        for alias, ticker in COMPANY_ALIASES.items():
            if re.search(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                normalized_query
            ):
                companies.append({
                    "name": alias.title(),
                    "ticker": ticker
                })

        # Fallback for explicitly supplied ticker-like symbols.
        if not companies:
            symbols = re.findall(
                r"\b[A-Z]{1,5}(?:\.[A-Z]{1,2})?\b",
                query
            )

            companies = [
                {"name": symbol, "ticker": symbol}
                for symbol in dict.fromkeys(symbols)
                if symbol not in COMPANY_STOPWORDS
            ]

    # Validate and normalize the company list.
    validated = []
    seen = set()

    for company in companies:
        ticker = str(company.get("ticker", "")).strip().upper()
        name = str(company.get("name", ticker)).strip()

        if not ticker or ticker in seen:
            continue

        seen.add(ticker)

        validated.append({
            "name": name,
            "ticker": ticker
        })

    if not validated:
        errors.append(
            "No companies identified. Provide company names "
            "or ticker symbols."
        )

    return {
        "companies": validated,
        "errors": errors
    }


# --------------------------------------------------
# YAHOO FINANCE HELPER FUNCTIONS
# --------------------------------------------------

def get_company_info(ticker, info=None):
    """Retrieve company information."""

    info = info if info is not None else ticker.info

    fields = [
        "longName",
        "shortName",
        "symbol",
        "sector",
        "industry",
        "country",
        "website",
        "longBusinessSummary",
        "fullTimeEmployees"
    ]

    company_info = {
        key: info.get(key)
        for key in fields
    }

    summary = company_info.get("longBusinessSummary")

    if summary:
        company_info["longBusinessSummary"] = summary[:600]

    return company_info


def get_stock_price(ticker, info=None):
    """Retrieve the latest available stock price."""

    info = info if info is not None else {}

    try:
        fast_info = ticker.fast_info
        last_price = fast_info.get("lastPrice")

        if last_price is not None:
            return {
                "last_price": last_price,
                "currency": fast_info.get("currency") or info.get("currency"),
                "exchange": fast_info.get("exchange"),
                "previous_close": fast_info.get("previousClose"),
                "fifty_two_week_high": (
                    fast_info.get("yearHigh") or info.get("fiftyTwoWeekHigh")
                ),
                "fifty_two_week_low": (
                    fast_info.get("yearLow") or info.get("fiftyTwoWeekLow")
                ),
            }

    except Exception:
        pass

    history = ticker.history(period="5d")

    if history.empty:
        return {}

    return {
        "last_price": history["Close"].iloc[-1],
        "currency": info.get("currency"),
        "price_date": str(history.index[-1]),
        "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
        "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
    }


def get_fundamentals(ticker, info=None):
    """Retrieve key financial fundamentals."""

    info = info if info is not None else ticker.info

    fields = [
        "currency",
        "financialCurrency",
        "marketCap",
        "trailingPE",
        "forwardPE",
        "trailingEps",
        "forwardEps",
        "priceToBook",
        "profitMargins",
        "operatingMargins",
        "returnOnEquity",
        "debtToEquity",
        "totalRevenue",
        "revenueGrowth",
        "earningsGrowth",
        "dividendYield",
        "freeCashflow",
        "enterpriseValue"
    ]

    return {
        key: info.get(key)
        for key in fields
    }


def get_analyst_recommendations(ticker):
    """Retrieve recent analyst recommendation summaries."""

    recommendations = ticker.recommendations

    if recommendations is None or recommendations.empty:
        return []

    return (
        recommendations
        .tail(4)
        .reset_index()
        .to_dict(orient="records")
    )


def get_historical_prices(ticker, history=None):
    """Retrieve historical market prices."""

    if history is None:
        history = ticker.history(
            period=HISTORY_PERIOD,
            interval="1d"
        )

    if history.empty:
        return []

    return history.tail(10).reset_index().to_dict(
        orient="records"
    )


def summarize_historical_prices(history):
    """Compute a compact summary of retrieved daily closing prices."""

    if history is None or history.empty or "Close" not in history:
        return None

    closes = history["Close"].dropna()
    if closes.empty:
        return None

    start_close = float(closes.iloc[0])
    end_close = float(closes.iloc[-1])
    period_return_pct = (
        round(((end_close - start_close) / start_close) * 100, 2)
        if start_close != 0
        else None
    )

    return {
        "period": HISTORY_PERIOD,
        "trading_days": int(len(closes)),
        "start_date": str(closes.index[0]),
        "start_close": round(start_close, 4),
        "end_date": str(closes.index[-1]),
        "end_close": round(end_close, 4),
        "period_return_pct": period_return_pct,
        "period_closing_high": round(float(closes.max()), 4),
        "period_closing_high_date": str(closes.idxmax()),
        "period_closing_low": round(float(closes.min()), 4),
        "period_closing_low_date": str(closes.idxmin()),
    }


def get_company_news(ticker):
    """Retrieve recent company news."""

    news = ticker.news or []

    results = []

    for item in news[:MAX_NEWS_ITEMS]:

        content = item.get("content", {})

        summary = (
            content.get("summary")
            or content.get("description")
        )

        results.append({
            "title": content.get("title"),
            "summary": summary[:300] if summary else None,
            "publisher": (
                content.get("provider", {}).get("displayName")
                if isinstance(content.get("provider"), dict)
                else None
            ),
            "url": (
                content.get("canonicalUrl", {}).get("url")
                if isinstance(content.get("canonicalUrl"), dict)
                else None
            ),
            "published_date": content.get("pubDate")
        })

    return results


# --------------------------------------------------
# NODE 1: STOCK DATA RETRIEVAL
# --------------------------------------------------

def stock_data_retrieval_node(
    state: StockAnalysisState
) -> Dict[str, Any]:
    """Retrieve financial information for identified companies."""

    companies = state.get("companies", [])
    stock_data = {}
    errors = list(state.get("errors", []))

    for company in companies:

        name = company["name"]
        symbol = company["ticker"]

        print(f"\nRetrieving stock data: {name} ({symbol})")

        try:
            ticker = yf.Ticker(symbol)

            # Validate that the symbol returns company information.
            info = ticker.info

            if not info or not (
                info.get("longName") or info.get("shortName")
            ):
                raise ValueError(
                    f"Unable to validate ticker {symbol}"
                )

            company_data = {}
            retrieval_errors = []

            retrieval_functions = {
                "company_info": lambda t: get_company_info(t, info=info),
                "stock_price": lambda t: get_stock_price(t, info=info),
                "fundamentals": lambda t: get_fundamentals(t, info=info),
                "analyst_recommendations": get_analyst_recommendations,
                "company_news": get_company_news
            }

            for field, function in retrieval_functions.items():

                try:
                    company_data[field] = function(ticker)

                except Exception as exc:
                    company_data[field] = None
                    retrieval_errors.append(
                        f"{field}: {exc}"
                    )

            try:
                history = ticker.history(
                    period=HISTORY_PERIOD,
                    interval="1d"
                )
                company_data["historical_prices"] = get_historical_prices(
                    ticker,
                    history=history
                )
                company_data["historical_summary"] = summarize_historical_prices(
                    history
                )
            except Exception as exc:
                company_data["historical_prices"] = None
                company_data["historical_summary"] = None
                retrieval_errors.append(f"historical_prices: {exc}")

            company_data["requested_name"] = name
            company_data["ticker"] = symbol
            company_data["retrieved_at_utc"] = (
                datetime.now(timezone.utc).isoformat()
            )
            company_data["retrieval_errors"] = retrieval_errors

            stock_data[symbol] = make_serializable(company_data)

            print(f"Successfully retrieved {symbol}")

            for error in retrieval_errors:
                errors.append(f"{symbol} - {error}")

        except Exception as exc:
            errors.append(
                f"Stock retrieval failed for {symbol}: {exc}"
            )

    return {
        "stock_data": stock_data,
        "errors": errors
    }


# --------------------------------------------------
# NODE 2: FINANCIAL ANALYSIS
# --------------------------------------------------

def financial_analysis_node(
    state: StockAnalysisState
) -> Dict[str, Any]:
    """Interpret retrieved financial data using Groq."""

    stock_data = state.get("stock_data", {})

    if not stock_data:
        return {
            "analysis": (
                "Financial analysis could not be performed "
                "because no company data was retrieved."
            )
        }

    compact_stock_data = prepare_financial_analysis_data(stock_data)

    compact_json = json.dumps(
        compact_stock_data,
        ensure_ascii=False
    )

    print(f"Compact stock payload: {len(compact_json):,} characters")

    llm = create_llm(max_tokens=2048)

    system_prompt = dedent(f"""\
        {DESCRIPTION}

        {INSTRUCTIONS}

        IMPORTANT:
        1. Treat the supplied Yahoo Finance information as the
           factual evidence available for this analysis.
        2. Do not invent missing financial metrics.
        3. Do not assume that missing values are zero.
        4. Clearly identify unavailable information.
        5. Distinguish facts from interpretations.
        6. Do not invent industry averages or competitor data.
        7. Compare companies only using comparable metrics.
        8. Consider the dates and currencies of the data.
        9. Do not claim real-time prices; describe them as
           latest available retrieved prices.
        10. Do not make guaranteed price predictions.
        11. Identify limitations in the retrieved data.
        12. Avoid personalized investment recommendations.
        13. Use the currency field to interpret stock prices, marketCap,
            trailingEps, forwardEps, and other quote-currency values.
        14. Use financialCurrency for financial statement values such as
            totalRevenue and freeCashflow.
        15. Do not assume all financial metrics use the same currency.
            Identify the currency applicable to each metric.
        16. Never label financial values as USD unless the relevant
            source currency is USD.
        17. Interpret debtToEquity as a percentage-style metric.
            For example, 15.188 represents approximately 15.2%.
        18. Convert decimal margins and returnOnEquity into percentages
            when presenting them. For example, 0.625 means 62.5%.
        19. Flag enterpriseValue when it appears inconsistent with
            marketCap. Do not present suspicious values as reliable.
        20. Do not invent currency conversions. If conversion is
            necessary but no exchange rate is supplied, retain the
            original currency.
        21. Do not make claims about broader market performance unless
            supporting benchmark data is supplied.
        22. Do not attribute stock-price movements to specific events,
            news, or market sentiment without supporting evidence.
        23. Distinguish retrieved company news from your own interpretation.
        24. Do not calculate analyst consensus percentages unless the
            underlying recommendation counts are available and consistent.
        25. If data is insufficient to support a comparison, explicitly
            state that the comparison cannot be established.
        26. Use the supplied analyst recommendation summary as the
            authoritative source for analyst consensus.
        27. Use only the latest recommendation period (0m).
        28. Report the supplied recommendation counts and
            buy_type_percentage without recalculating them.
        29. Always mention total_opinions when discussing analyst consensus.
        30. Do not describe analyst consensus as a guaranteed prediction
            of future stock performance.
        31. Distinguish factual observations from interpretations.
            Never present a possible explanation as an established fact.
        32. Do not attribute stock price movements to valuation,
            market sentiment, macroeconomic conditions, or news
            unless the supplied data directly supports that relationship.
        33. A lower forward P/E than trailing P/E does not independently
            prove expected earnings acceleration. Explain the difference
            without asserting unsupported causes.
        34. Do not describe a price decline as a broader market sell-off
            unless benchmark or market-wide data is supplied.
        35. Do not infer pricing power, cost control, or financial risk
            solely from profitability or debt-to-equity ratios.
            Qualify such interpretations appropriately.
        36. Every analytical conclusion must be directly supported
            by a supplied metric, source, or explicit calculation.

        37. Never infer market share, competitive dominance,
            pricing power, or competitive advantages from revenue
            growth or profitability metrics alone.

        38. Do not use words such as "because", "reflecting",
            "driven by", "indicating that the market expects",
            or "likely tied to" to establish unsupported causation.

        39. When data is insufficient to explain a price movement,
            explicitly state that the available data does not
            establish its cause.

        40. Distinguish relative valuation from expected growth.
            Forward P/E comparisons describe valuation multiples,
            not independently established earnings expectations.

        41. Describe higher debt-to-equity as higher relative
            financial leverage, not automatically higher
            financial risk.

        42. Do not describe a company as improving, recovering,
            dominant, or outperforming without supporting
            historical or comparative evidence.
    """)

    human_prompt = dedent(f"""\
        User's original request:

        {state['query']}

        Retrieved stock market information:

        {compact_json}

        Analyze the companies using the available evidence.

        Cover:
        - Financial fundamentals
        - Latest available stock price and historical closing-price performance
        - Analyst recommendations
        - Recent company news
        - Competitive positioning, only where supported by supplied data
        - Financial strengths and weaknesses
        - Risks and uncertainties
        - Future opportunities and challenges, clearly labelled as interpretation

        Evidence requirements:

        1. Base factual claims only on the supplied retrieved data.
        2. Do not introduce external market events, benchmark performance,
        industry statistics, or company announcements.
        3. Do not attribute stock-price movements to specific causes
        unless the supplied data directly supports the explanation.
        4. Separate retrieved facts from general industry knowledge
        and analytical interpretation.
        5. If the retrieved data does not support a conclusion,
        explicitly state that sufficient evidence is unavailable.
        6. Do not invent future forecasts or guaranteed outcomes.

        Historical performance must be calculated using the retrieved
        daily closing prices and historical_summary only. Do not describe
        closing prices as intraday highs or invent dates, price movements,
        or market explanations.

        Keep the analysis concise and structured (compact tables and bullet
        points) while clearly separating factual observations from interpretation.
    """)

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ])

    return {
        "analysis": response.content
    }


def prepare_financial_analysis_data(stock_data):
    """Prepare compact financial data for LLM analysis."""

    compact_data = {}

    for symbol, data in stock_data.items():

        company_info = data.get("company_info") or {}
        fundamentals = data.get("fundamentals") or {}
        compact_fundamentals = dict(fundamentals)
        data_quality_warnings = []

        
        market_cap = fundamentals.get("marketCap")
        enterprise_value = fundamentals.get("enterpriseValue")
        quote_currency = fundamentals.get("currency")

        if (
            isinstance(market_cap, (int, float))
            and isinstance(enterprise_value, (int, float))
            and market_cap > 0
        ):
            if not quote_currency:
                data_quality_warnings.append(
                    "Enterprise Value currency cannot be verified "
                    "because quote currency is missing."
                )
                compact_fundamentals["enterpriseValue"] = None

            else:
                ev_ratio = enterprise_value / market_cap

                if ev_ratio > 2 or ev_ratio < 0.5:
                    data_quality_warnings.append(
                        "Enterprise Value is unusually inconsistent with "
                        "market capitalization and should not be treated "
                        "as reliable without independent verification."
                    )
                    compact_fundamentals["enterpriseValue"] = None


        stock_price = data.get("stock_price") or {}

        # Keep only the most recent daily price points; 1-year stats are in historical_summary.
        historical_prices = []

        for record in (data.get("historical_prices") or [])[-5:]:
            close_val = record.get("Close")
            historical_prices.append({
                "date": (
                    record.get("Date")
                    or record.get("Datetime")
                ),
                "close": round(float(close_val), 4) if isinstance(close_val, (int, float)) else close_val,
                "volume": record.get("Volume")
            })

        compact_news = [
            {
                "title": item.get("title"),
                "summary": item["summary"][:150] if item.get("summary") else None,
                "publisher": item.get("publisher"),
                "published_date": item.get("published_date"),
            }
            for item in (data.get("company_news") or [])
        ]

        business_summary = company_info.get("longBusinessSummary")

        compact_data[symbol] = {
            "company": {
                "name": (
                    company_info.get("longName")
                    or company_info.get("shortName")
                    or data.get("requested_name")
                ),
                "sector": company_info.get("sector"),
                "industry": company_info.get("industry"),
                "business_summary": business_summary[:250] if business_summary else None
            },

            "stock_price": stock_price,

            "fundamentals": compact_fundamentals,

            "data_quality_warnings": data_quality_warnings,

            "analyst_recommendations": summarize_analyst_recommendations(
                data.get("analyst_recommendations") or []
            ),

            "historical_prices": historical_prices,

            "historical_summary": data.get("historical_summary"),

            "company_news": compact_news,

            "retrieved_at_utc": data.get("retrieved_at_utc"),

            "retrieval_errors": data.get("retrieval_errors") or []
        }

    return compact_data

def summarize_analyst_recommendations(records):
    """Calculate analyst consensus from the latest recommendation period."""

    if not records:
        return None

    latest = next(
        (record for record in records if record.get("period") == "0m"),
        None
    )

    if latest is None:
        return None

    categories = [
        "strongBuy",
        "buy",
        "hold",
        "sell",
        "strongSell"
    ]

    counts = {
        category: int(latest.get(category) or 0)
        for category in categories
    }

    total = sum(counts.values())

    if total == 0:
        return None

    buy_type = counts["strongBuy"] + counts["buy"]

    return {
        "period": "0m",
        "counts": counts,
        "total_opinions": total,
        "buy_type_percentage": round(
            (buy_type / total) * 100, 2
        )
    }



# --------------------------------------------------
# NODE 3: REPORT GENERATION
# --------------------------------------------------

def report_generation_node(
    state: StockAnalysisState
) -> Dict[str, Any]:
    """Generate the final stock analysis report."""

    if not state.get("stock_data"):
        errors = state.get("errors", [])
        error_lines = "\n".join(f"- {err}" for err in errors) if errors else "- No valid tickers or stock data found."
        return {
            "report": (
                "# Stock Market Analysis Report\n\n"
                "Unable to generate a stock analysis report because no company data was retrieved.\n\n"
                "## Errors\n"
                f"{error_lines}\n"
            )
        }

    llm = create_llm(max_tokens=4500)

    system_prompt = dedent(f"""\
        {DESCRIPTION}

        Prepare the final report using this structure:

        {EXPECTED_OUTPUT}

        Reporting instructions:

        - Use Markdown headings and financial comparison tables.
        - Explain important financial terminology where useful.
        - Highlight significant differences using comparable metrics only.
        - Compare trailing P/E with trailing P/E and forward P/E with forward P/E.
        - Never compare different valuation measures as though they were equivalent.
        - Include analyst recommendations where available.
        - Report the supplied recommendation counts, total opinions,
        period and buy_type_percentage without recalculating them.
        - Include relevant company news only when supplied in the analysis.
        - Explain financial strengths and weaknesses using supported metrics.
        - Do not infer competitive advantages, market share, pricing power
        or dominance from financial ratios or growth metrics alone.
        - Do not attribute stock-price movements to market conditions,
        news or sentiment without supporting benchmark or source evidence.
        - Preserve all currency distinctions and data-quality warnings.
        - Do not present suspicious or unavailable metrics as reliable.
        - Do not introduce new factual claims, statistics or explanations
        that are absent from the supplied financial analysis.
        - Preserve uncertainty and limitations from the financial analysis.
        - Clearly distinguish factual observations from interpretations.
        - Label opportunities and challenges as interpretations, not forecasts.
        - If evidence is insufficient, explicitly state that the conclusion
        cannot be established from the available data.
        - Identify missing data and methodology limitations.
        - Include the retrieval date.
        - Do not invent facts, citations or statistics.
        - Include the risk disclosure at the end.
        - Complete every section specified in EXPECTED_OUTPUT.
        - Do not stop midway through a section or table.
        - Ensure the conclusion and risk disclosure are always included.
        - Prioritize completeness and factual accuracy over unnecessary elaboration.
        - Keep tables and prose concise (do not repeat the same metrics in full tables in both Section 3 and Section 5) so that all 11 sections and the Risk Disclosure finish completely.
        - If information is unavailable for a section, explicitly state
        that insufficient information was supplied.

    """)

    human_prompt = dedent(f"""\
        User query:

        {state['query']}

        The financial analysis below was generated using the
        retrieved stock market information. Use it as the primary
        source for the report. Do not introduce unsupported facts.

        Financial analysis:

        {state.get("analysis", "")}

        Processing errors:

        {json.dumps(state.get("errors", []), indent=2)}

        Generate the final comprehensive stock analysis report.
    """)

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ])

    print("REPORT FINISH REASON:")
    print(response.response_metadata.get("finish_reason"))

    print("TOKEN USAGE:")
    print(response.usage_metadata)

    return {
        "report": response.content
    }


# --------------------------------------------------
# LANGGRAPH CONSTRUCTION
# --------------------------------------------------

def create_stock_agent():
    """Build and compile the Stock Analysis Agent."""

    workflow = StateGraph(StockAnalysisState)

    workflow.add_node(
        "identify_companies",
        identify_companies_node
    )

    workflow.add_node(
        "stock_data_retrieval",
        stock_data_retrieval_node
    )

    workflow.add_node(
        "financial_analysis",
        financial_analysis_node
    )

    workflow.add_node(
        "report_generation",
        report_generation_node
    )

    workflow.add_edge(
        START,
        "identify_companies"
    )

    workflow.add_edge(
        "identify_companies",
        "stock_data_retrieval"
    )

    workflow.add_edge(
        "stock_data_retrieval",
        "financial_analysis"
    )

    workflow.add_edge(
        "financial_analysis",
        "report_generation"
    )

    workflow.add_edge(
        "report_generation",
        END
    )

    return workflow.compile()


# --------------------------------------------------
# RUN STOCK ANALYSIS
# --------------------------------------------------

def run_stock_analysis(query: str) -> str:
    """Execute the Stock Analysis Agent."""

    if not query or not query.strip():
        raise ValueError(
            "Stock analysis query cannot be empty."
        )

    agent = create_stock_agent()

    result = agent.invoke({
        "query": query.strip(),
        "companies": [],
        "stock_data": {},
        "analysis": "",
        "report": "",
        "errors": []
    })

    report = result.get("report", "")

    print("\n" + "=" * 70)
    print("STOCK MARKET ANALYSIS REPORT")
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

    run_stock_analysis(
        """
        Analyze the semiconductor market performance focusing on:

        - NVIDIA (NVDA)
        - AMD (AMD)
        - Intel (INTC)
        - Taiwan Semiconductor (TSM)

        Compare their market positions, financial metrics,
        historical performance and future outlook in terms
        of AI growth.
        """
    )
