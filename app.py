"""Spendora — AI-Powered Financial Intelligence Platform (Streamlit entry point)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import streamlit as st

from core.models import AnalysisResult, AppSettings
from core.pipeline import run_analysis
from ui.theme import inject_theme
from views.anomalies import render_anomalies
from views.dashboard import render_dashboard
from views.forecasting import render_forecasting
from views.settings import render_settings
from views.transactions import render_transactions

DEMO_CSV_PATH = Path(__file__).resolve().parent / "data" / "sample_transactions.csv"

NAV_PAGES: list[tuple[str, str]] = [
    ("Dashboard", "📊"),
    ("Transactions", "🧾"),
    ("Anomaly Detection", "🛡️"),
    ("Forecasting", "📈"),
    ("Settings", "⚙️"),
]


def _init_session_state() -> None:
    """Initialize required session state keys once."""
    defaults: dict[str, object] = {
        "settings": AppSettings(),
        "nav_page": "Dashboard",
        "raw_source": None,
        "source_filename": None,
        "source_name": "",
        "upload_token": None,
        "analysis": None,
        "last_error": None,
        "insights_nonce": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _execute_pipeline(
    source: object,
    filename: Optional[str],
    source_name: str,
    refresh_insights: bool = False,
) -> None:
    """Run the single Spendora analysis pipeline and update session state."""
    if refresh_insights:
        st.session_state["insights_nonce"] += 1

    settings: AppSettings = st.session_state["settings"]
    nonce: int = st.session_state["insights_nonce"]

    with st.spinner("Validating CSV, detecting anomalies, and building forecast..."):
        result: AnalysisResult = run_analysis(
            source=source,
            settings=settings,
            filename=filename,
            source_name=source_name,
            include_insights=True,
            refresh_nonce=nonce,
        )

    if not result.validation.ok:
        st.session_state["last_error"] = (
            result.validation.error_message or "The uploaded CSV could not be processed."
        )
        return

    st.session_state["last_error"] = None
    st.session_state["raw_source"] = source
    st.session_state["source_filename"] = filename
    st.session_state["source_name"] = source_name
    st.session_state["analysis"] = result


def load_demo_data() -> None:
    """Load the repository sample dataset through the standard pipeline."""
    if not DEMO_CSV_PATH.exists():
        st.session_state["last_error"] = "Demo dataset file (data/sample_transactions.csv) was not found."
        return
    demo_bytes = DEMO_CSV_PATH.read_bytes()
    st.session_state["upload_token"] = f"demo:{len(demo_bytes)}"
    _execute_pipeline(
        source=demo_bytes,
        filename="sample_transactions.csv",
        source_name="Demo Dataset (12-Month Sample)",
    )


def apply_new_settings(new_settings: AppSettings) -> None:
    """Persist updated settings and re-run analysis if data is loaded."""
    st.session_state["settings"] = new_settings
    if st.session_state["raw_source"] is not None:
        _execute_pipeline(
            source=st.session_state["raw_source"],
            filename=st.session_state["source_filename"],
            source_name=st.session_state["source_name"],
        )


def refresh_insights_only() -> None:
    """Force fresh Gemini/fallback insight generation for the active dataset."""
    if st.session_state["raw_source"] is not None:
        _execute_pipeline(
            source=st.session_state["raw_source"],
            filename=st.session_state["source_filename"],
            source_name=st.session_state["source_name"],
            refresh_insights=True,
        )


def reset_session_data() -> None:
    """Clear active dataset, analysis results, and errors to restore empty state."""
    st.session_state["raw_source"] = None
    st.session_state["source_filename"] = None
    st.session_state["source_name"] = ""
    st.session_state["upload_token"] = None
    st.session_state["analysis"] = None
    st.session_state["last_error"] = None
    st.session_state["insights_nonce"] = 0


def _render_sidebar() -> None:
    """Render Spendora wordmark, page navigation, CSV uploader, and demo loader."""
    with st.sidebar:
        st.markdown(
            '<div style="padding: 0.35rem 0 0.85rem 0;">'
            '<div style="font-size: 1.4rem; font-weight: 800; letter-spacing: -0.02em; color: #FFFFFF;">'
            '<span style="color: #A855F7;">◆</span> Spendora</div>'
            '<div style="font-size: 0.8rem; color: #A1A1AA; margin-top: 0.15rem;">'
            "AI Financial Intelligence</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("**Navigation**")
        active_page = st.session_state["nav_page"]
        for page_name, icon in NAV_PAGES:
            is_active = page_name == active_page
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["nav_page"] = page_name
                st.rerun()

        st.divider()
        st.markdown("**Data Source**")
        uploaded = st.file_uploader(
            "Upload transactions CSV",
            type=["csv"],
            key="sidebar_csv_uploader",
            help="Max 5 MB, 50,000 rows. Required columns: date, merchant, category, amount.",
        )

        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            token = f"{uploaded.name}:{len(file_bytes)}:{hashlib.sha256(file_bytes).hexdigest()[:12]}"
            if token != st.session_state.get("upload_token"):
                st.session_state["upload_token"] = token
                _execute_pipeline(
                    source=file_bytes,
                    filename=uploaded.name,
                    source_name=uploaded.name,
                )

        if st.button("Load demo data", key="sidebar_load_demo", use_container_width=True):
            load_demo_data()
            st.rerun()

        analysis: Optional[AnalysisResult] = st.session_state.get("analysis")
        if analysis is not None and analysis.validation.ok:
            st.caption(
                f"Active: {analysis.source_name} ({analysis.validation.report.rows_kept:,} rows)"
            )


def main() -> None:
    """Configure page, render sidebar, and route to the active view."""
    st.set_page_config(
        page_title="Spendora — Financial Intelligence",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    _init_session_state()
    _render_sidebar()

    if st.session_state.get("last_error"):
        st.error(st.session_state["last_error"])

    analysis: Optional[AnalysisResult] = st.session_state.get("analysis")
    settings: AppSettings = st.session_state["settings"]
    page = st.session_state["nav_page"]

    if page == "Dashboard":
        render_dashboard(analysis, settings, load_demo_data, refresh_insights_only)
    elif page == "Transactions":
        render_transactions(analysis, settings, load_demo_data)
    elif page == "Anomaly Detection":
        render_anomalies(analysis, settings, load_demo_data)
    elif page == "Forecasting":
        render_forecasting(analysis, settings, load_demo_data)
    elif page == "Settings":
        render_settings(
            settings=settings,
            has_data=analysis is not None and analysis.validation.ok,
            on_apply_settings=apply_new_settings,
            on_reset_data=reset_session_data,
        )


if __name__ == "__main__":
    main()
