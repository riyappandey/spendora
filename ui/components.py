"""Reusable UI components (KPI cards, badges, headers, empty states, formatting helpers)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Iterable, Optional

import pandas as pd
import streamlit as st

from core.models import SEVERITY_META


def format_currency(amount: Optional[float], currency_symbol: str) -> str:
    """Format a numeric amount with the configured currency symbol."""
    if amount is None:
        return "N/A"
    return f"{currency_symbol}{amount:,.2f}"


def get_time_greeting(name: str, now: Optional[datetime] = None) -> str:
    """Return a time-of-day aware personalized greeting."""
    current = now or datetime.now()
    hour = current.hour
    if 5 <= hour < 12:
        period = "Good morning"
    elif 12 <= hour < 17:
        period = "Good afternoon"
    else:
        period = "Good evening"
    clean_name = name.strip() or "there"
    return f"{period}, {clean_name}"


def render_page_header(title: str, subtitle: str) -> None:
    """Render a single accessible H1 hero header with sanitized text."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f'<div class="spendora-hero">'
        f'<h1 class="spendora-h1">{safe_title}</h1>'
        f'<p class="spendora-subtitle">{safe_sub}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: Iterable[tuple[str, str, str]]) -> None:
    """Render responsive 4->2->1 KPI cards with HTML-escaped content."""
    card_html_parts: list[str] = []
    for label, value, delta in cards:
        card_html_parts.append(
            f'<div class="spendora-card" role="region" aria-label="{html.escape(label)}">'
            f'<div class="spendora-kpi-label">{html.escape(label)}</div>'
            f'<div class="spendora-kpi-value">{html.escape(value)}</div>'
            f'<div class="spendora-kpi-delta">{html.escape(delta)}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="spendora-kpi-grid">{"".join(card_html_parts)}</div>',
        unsafe_allow_html=True,
    )


def severity_badge_text(severity: int) -> str:
    """Return accessible icon + label text for a 1-5 severity score."""
    meta = SEVERITY_META.get(severity, SEVERITY_META[2])
    return meta["badge"]


def render_badge(label: str, variant: str = "elevated") -> None:
    """Render an accessible pill badge with icon/text (variant: critical|high|elevated|ok|muted)."""
    safe_variant = variant if variant in {"critical", "high", "elevated", "ok", "muted"} else "elevated"
    st.markdown(
        f'<span class="spendora-badge badge-{safe_variant}">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, show_demo_cta: bool = True) -> bool:
    """Render a friendly empty state with an optional 'Load demo data' button.

    Returns:
        True if the user clicked the inline demo button, False otherwise.
    """
    st.markdown(
        f'<div class="spendora-empty">'
        f"<h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(message)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    if show_demo_cta:
        col_l, col_c, col_r = st.columns([1, 1.4, 1])
        with col_c:
            return st.button(
                "Load demo data",
                key=f"empty_load_demo_{title}",
                type="primary",
                use_container_width=True,
            )
    return False


def render_chart_table_expander(df: pd.DataFrame, label: str = "View chart data as table") -> None:
    """Provide an accessible tabular fallback for every chart."""
    with st.expander(label):
        st.dataframe(df, use_container_width=True, hide_index=True)
