"""Transactions view: search, filter, sort, and CSV export."""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd
import streamlit as st

from core.models import AnalysisResult, AppSettings
from ui.components import (
    format_currency,
    render_empty_state,
    render_page_header,
    severity_badge_text,
)


def _reset_tx_filters(min_date, max_date, all_categories) -> None:
    """Reset transaction filter widgets in session state (runs as on_click callback)."""
    st.session_state["tx_search"] = ""
    st.session_state["tx_categories"] = all_categories
    st.session_state["tx_date_range"] = (min_date, max_date)
    st.session_state["tx_anomalies_only"] = False
    st.session_state["tx_sort_by"] = "Date (newest)"


def render_transactions(
    analysis: Optional[AnalysisResult],
    settings: AppSettings,
    on_load_demo: Callable[[], None],
) -> None:
    """Render searchable, filterable, sortable transaction explorer with CSV export."""
    render_page_header(
        "Transactions",
        "Search, filter, sort, and export flagged transactions from your cleaned dataset.",
    )

    if analysis is None or not analysis.validation.ok:
        if render_empty_state(
            "No transactions to explore",
            "Upload a CSV file or load the demo dataset to inspect and filter transactions.",
            show_demo_cta=True,
        ):
            on_load_demo()
        return

    df = analysis.validation.df.copy()
    cur = settings.currency_symbol
    flags_by_tx = analysis.detection.flags_by_tx

    df["is_anomaly"] = df["tx_id"].isin(flags_by_tx)
    df["severity"] = df["tx_id"].map(lambda tid: flags_by_tx[tid].severity if tid in flags_by_tx else 0)
    df["risk_status"] = df["tx_id"].map(
        lambda tid: severity_badge_text(flags_by_tx[tid].severity) if tid in flags_by_tx else "✅ Normal"
    )
    df["flag_reason"] = df["tx_id"].map(lambda tid: flags_by_tx[tid].reason if tid in flags_by_tx else "")

    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    all_categories = sorted(df["category"].unique().tolist())

    f1, f2, f3 = st.columns([1.4, 1.2, 1.0])
    with f1:
        search_query = st.text_input(
            "Search merchant, category, description, or ID",
            key="tx_search",
            placeholder="e.g. Whole Foods, Travel, TX-0042",
        )
    with f2:
        selected_cats = st.multiselect(
            "Filter by category",
            options=all_categories,
            default=all_categories,
            key="tx_categories",
        )
    with f3:
        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="tx_date_range",
        )

    f4, f5, f6 = st.columns([1.0, 1.2, 1.0])
    with f4:
        anomalies_only = st.checkbox("Anomalies only", key="tx_anomalies_only")
    with f5:
        sort_by = st.selectbox(
            "Sort transactions by",
            options=[
                "Date (newest)",
                "Date (oldest)",
                "Amount (highest)",
                "Amount (lowest)",
                "Severity (highest)",
            ],
            key="tx_sort_by",
        )
    with f6:
        st.write("")

    # Apply filters
    mask = pd.Series(True, index=df.index)
    if selected_cats:
        mask &= df["category"].isin(selected_cats)
    else:
        mask &= False

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
        mask &= (df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)
    elif hasattr(date_range, "year"):
        mask &= df["date"].dt.date == date_range

    if anomalies_only:
        mask &= df["is_anomaly"]

    if search_query.strip():
        q = search_query.strip().lower()
        text_match = (
            df["merchant"].str.lower().str.contains(q, regex=False)
            | df["category"].str.lower().str.contains(q, regex=False)
            | df["description"].str.lower().str.contains(q, regex=False)
            | df["tx_id"].str.lower().str.contains(q, regex=False)
        )
        mask &= text_match

    filtered = df.loc[mask].copy()

    sort_map = {
        "Date (newest)": (["date", "tx_id"], [False, False]),
        "Date (oldest)": (["date", "tx_id"], [True, True]),
        "Amount (highest)": (["amount", "date"], [False, False]),
        "Amount (lowest)": (["amount", "date"], [True, False]),
        "Severity (highest)": (["severity", "amount"], [False, False]),
    }
    sort_cols, sort_asc = sort_map.get(sort_by, (["date", "tx_id"], [False, False]))
    filtered = filtered.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")

    if filtered.empty:
        st.warning("No transactions match these filters.")
        st.button(
            "Reset filters",
            key="tx_reset_filters_empty",
            on_click=_reset_tx_filters,
            args=(min_date, max_date, all_categories),
        )
        return

    flagged_filtered = filtered.loc[filtered["is_anomaly"]].copy()
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Transactions", f"{len(filtered):,}")
    m2.metric("Filtered Spend", format_currency(float(filtered["amount"].sum()), cur))
    m3.metric("Flagged in Selection", f"{len(flagged_filtered):,}")

    display_df = pd.DataFrame(
        {
            "ID": filtered["tx_id"],
            "Date": filtered["date"].dt.strftime("%Y-%m-%d"),
            "Merchant": filtered["merchant"],
            "Category": filtered["category"],
            f"Amount ({cur})": filtered["amount"].round(2),
            "Risk Status": filtered["risk_status"],
            "Description": filtered["description"],
            "Flag Reason": filtered["flag_reason"],
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Export flagged rows from current filtered view
    export_df = pd.DataFrame(
        {
            "id": flagged_filtered["tx_id"],
            "date": flagged_filtered["date"].dt.strftime("%Y-%m-%d"),
            "merchant": flagged_filtered["merchant"],
            "category": flagged_filtered["category"],
            "amount": flagged_filtered["amount"].round(2),
            "severity": flagged_filtered["severity"],
            "reason": flagged_filtered["flag_reason"],
        }
    )
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Export flagged rows CSV ({len(export_df)})",
        data=csv_bytes,
        file_name="spendora_flagged_transactions.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )
