"""Anomaly Detection view: summary counts, filters, and expandable evidence + AI explanations."""

from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

from core.models import ANOMALY_TYPE_LABELS, AnalysisResult, AppSettings
from ui.components import (
    format_currency,
    render_badge,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
    severity_badge_text,
)


def render_anomalies(
    analysis: Optional[AnalysisResult],
    settings: AppSettings,
    on_load_demo: Callable[[], None],
) -> None:
    """Render anomaly summary, filters, and detailed expandable cards."""
    render_page_header(
        "Anomaly Detection",
        "Inspect duplicate charges, unusual first-time/rare vendors, category spikes, and statistical outliers.",
    )

    if analysis is None or not analysis.validation.ok:
        if render_empty_state(
            "No dataset loaded for anomaly analysis",
            "Upload a CSV or load the demo data to run Spendora's multi-layer anomaly detectors.",
            show_demo_cta=True,
        ):
            on_load_demo()
        return

    det = analysis.detection
    cur = settings.currency_symbol

    for warn in det.warnings:
        st.info(warn)

    # Summary KPI cards by detector family
    stat_count = det.counts_by_type.get("statistical_zscore", 0) + det.counts_by_type.get(
        "isolation_forest", 0
    )
    render_kpi_grid(
        [
            ("Duplicate Charges", str(det.counts_by_type.get("duplicate", 0)), f"Within {settings.duplicate_window_days}-day window"),
            ("Unusual Vendors", str(det.counts_by_type.get("unusual_vendor", 0)), "First-seen or rare high spend"),
            ("Spending Spikes", str(det.counts_by_type.get("spending_spike", 0)), f">{settings.spike_threshold_pct:.0f}% MoM jump"),
            ("Statistical / ML Hits", str(stat_count), f"MAD |z|>{settings.z_threshold:.1f} & IsolationForest"),
        ]
    )

    if not det.flags:
        st.success("No anomalies were flagged under your current sensitivity thresholds.")
        return

    # Filters
    f_col1, f_col2 = st.columns([1.4, 1.0])
    available_types = list(ANOMALY_TYPE_LABELS.keys())
    with f_col1:
        selected_types = st.multiselect(
            "Filter by anomaly type",
            options=available_types,
            default=available_types,
            format_func=lambda k: ANOMALY_TYPE_LABELS[k],
            key="anom_type_filter",
        )
    with f_col2:
        min_severity = st.slider(
            "Minimum severity level",
            min_value=1,
            max_value=5,
            value=1,
            key="anom_min_severity",
        )

    filtered_flags = [
        flag
        for flag in det.flags
        if flag.severity >= min_severity and any(t in selected_types for t in flag.anomaly_types)
    ]

    if not filtered_flags:
        st.warning("No flagged transactions match the selected anomaly filters.")
        return

    explanations = analysis.insights.explanation_map() if analysis.insights else {}
    insights_label = analysis.insights.source_label if analysis.insights else "No insights generated"

    st.caption(f"Showing {len(filtered_flags)} of {len(det.flags)} flagged transaction(s). Explanations source: {insights_label}.")

    for flag in filtered_flags:
        badge = severity_badge_text(flag.severity)
        type_str = ", ".join(ANOMALY_TYPE_LABELS.get(t, t) for t in flag.anomaly_types)
        header = (
            f"{badge} • {flag.tx_id} • {flag.date} • {flag.merchant} — "
            f"{format_currency(flag.amount, cur)} ({type_str})"
        )
        with st.expander(header, expanded=flag.severity >= 4):
            meta_l, meta_r = st.columns([1.5, 1.0])
            with meta_l:
                st.markdown(f"**Category:** {flag.category}  \n**Detector Reason:** {flag.reason}")
            with meta_r:
                st.markdown(
                    f"**Severity:** {flag.severity}/5 ({badge})  \n"
                    f"**Anomaly Score:** {flag.score:.2f}"
                )

            exp = explanations.get(flag.tx_id)
            if exp is not None:
                st.divider()
                if analysis.insights and analysis.insights.is_fallback:
                    render_badge("Rule-based insights (Gemini unavailable)", variant="muted")
                else:
                    render_badge(insights_label, variant="ok")
                st.markdown(f"**Explanation:** {exp.explanation}")
                st.markdown(f"**Recommended Action:** {exp.recommended_action}")
