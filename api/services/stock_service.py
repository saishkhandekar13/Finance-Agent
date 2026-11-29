from __future__ import annotations

import math
import re
from typing import Any

from agents.stock_agent import create_stock_agent

from api.services.presentation import safe_report


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _executive_summary(report: str) -> str | None:
    match = re.search(
        r"(?ims)^##\s+(?:1\.\s*)?Executive Summary\s*$\s*(.*?)(?=^##?\s|\Z)",
        report,
    )
    summary = safe_report(match.group(1)) if match else ""
    return summary or None


def analyze_stock(query: str, progress=None) -> dict[str, Any]:
    if progress:
        progress("Retrieving company and market information")
    graph = create_stock_agent()
    result = graph.invoke(
        {
            "query": query,
            "companies": [],
            "stock_data": {},
            "analysis": "",
            "report": "",
            "errors": [],
        }
    )

    companies = []
    stock_data = result.get("stock_data") or {}
    for symbol, data in stock_data.items():
        company_info = data.get("company_info") or {}
        price = data.get("stock_price") or {}
        historical_prices = data.get("historical_prices") or []
        company = {
            "name": company_info.get("longName")
            or company_info.get("shortName")
            or data.get("requested_name")
            or str(symbol),
            "ticker": symbol,
            "sector": company_info.get("sector"),
            "currency": price.get("currency"),
            "latest_price": _number(price.get("last_price")),
            "previous_close": _number(price.get("previous_close")),
            "history": [
                {
                    "date": str(point.get("Date") or point.get("Datetime")),
                    "close": _number(point.get("Close")),
                }
                for point in historical_prices
                if (point.get("Date") is not None or point.get("Datetime") is not None)
                and _number(point.get("Close")) is not None
            ],
        }
        companies.append({key: value for key, value in company.items() if value is not None})

    report = safe_report(result.get("report", ""))
    if not companies:
        report = "No company market data was returned for this request."
    return {
        "report": report,
        "key_takeaways": _executive_summary(report),
        "companies": companies,
        "retrieved_at": result.get("retrieved_at_utc"),
        "disclaimer": "For informational purposes only; not personalized investment advice.",
    }
