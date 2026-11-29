from html import escape
from typing import Iterable

import streamlit as st


FINANCE_PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"family": "Inter, Arial, sans-serif", "color": "#252A24", "size": 12},
        "colorway": ["#556B2F", "#263A2B", "#C5A253", "#5B7185", "#7A5C69"],
        "title": {"font": {"family": "Source Serif 4, Georgia, serif", "color": "#263A2B"}},
        "xaxis": {
            "gridcolor": "#E7E9E1",
            "linecolor": "#DFE2D7",
            "zerolinecolor": "#DFE2D7",
            "ticks": "",
        },
        "yaxis": {
            "gridcolor": "#E7E9E1",
            "linecolor": "#DFE2D7",
            "zerolinecolor": "#DFE2D7",
            "ticks": "",
        },
        "legend": {"orientation": "h", "y": 1.08, "x": 0},
        "hoverlabel": {"bgcolor": "#263A2B", "font": {"color": "#FFFFFF"}},
    }
}


def render_page_header(kicker: str, title: str, description: str = "") -> None:
    st.markdown(f'<div class="page-kicker">{escape(kicker)}</div>', unsafe_allow_html=True)
    st.markdown(f'<h1 class="page-title">{escape(title)}</h1>', unsafe_allow_html=True)
    if description:
        st.markdown(
            f'<div class="page-description">{escape(description)}</div>',
            unsafe_allow_html=True,
        )


def render_hero(title: str, description: str, stats: Iterable[tuple[str, str]]) -> None:
    stat_items = "".join(
        f'<div class="stat-item"><strong>{escape(value)}</strong><span>{escape(label)}</span></div>'
        for label, value in stats
    )
    st.markdown(
        '<div class="hero">'
        '<div class="section-label">Finance intelligence</div>'
        f'<h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p>'
        f'<div class="stat-strip">{stat_items}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_metric_strip(metrics: Iterable[tuple[str, str]]) -> None:
    items = list(metrics)
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        column.metric(label, value)
