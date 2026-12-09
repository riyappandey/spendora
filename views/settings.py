"""Settings view: profile, currency, detection sensitivity, Gemini toggle, and reset."""

from __future__ import annotations

import os
from typing import Callable

import streamlit as st

from core.models import AppSettings
from ui.components import render_badge, render_page_header


def render_settings(
    settings: AppSettings,
    has_data: bool,
    on_apply_settings: Callable[[AppSettings], None],
    on_reset_data: Callable[[], None],
) -> None:
    """Render user preferences, detection threshold controls, and data reset."""
    render_page_header(
        "Settings",
        "Customize greeting profile, currency formatting, anomaly detection thresholds, and Gemini AI insights.",
    )

    api_key_present = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if api_key_present:
        render_badge("GEMINI_API_KEY detected in environment", variant="ok")
    else:
        render_badge("GEMINI_API_KEY not set — rule-based fallback active", variant="muted")

    with st.form("spendora_settings_form"):
        st.subheader("Profile & Display")
        c1, c2 = st.columns(2)
        with c1:
            display_name = st.text_input(
                "Display name",
                value=settings.display_name,
                max_chars=40,
                help="Used for your personalized dashboard greeting.",
            )
        with c2:
            currency_options = ["$", "₹", "€", "£", "¥"]
            cur_idx = currency_options.index(settings.currency_symbol) if settings.currency_symbol in currency_options else 0
            currency_symbol = st.selectbox(
                "Currency symbol",
                options=currency_options,
                index=cur_idx,
            )

        st.subheader("Anomaly Detection Thresholds")
        t1, t2 = st.columns(2)
        with t1:
            duplicate_window_days = st.number_input(
                "Duplicate charge window (days)",
                min_value=0,
                max_value=14,
                value=int(settings.duplicate_window_days),
                step=1,
            )
            spike_threshold_pct = st.number_input(
                "Category spike threshold (%)",
                min_value=10.0,
                max_value=300.0,
                value=float(settings.spike_threshold_pct),
                step=5.0,
            )
            spike_min_abs_change = st.number_input(
                "Minimum spike absolute change",
                min_value=0.0,
                max_value=5000.0,
                value=float(settings.spike_min_abs_change),
                step=25.0,
            )
        with t2:
            z_threshold = st.number_input(
                "Robust Z-score threshold",
                min_value=2.0,
                max_value=6.0,
                value=float(settings.z_threshold),
                step=0.1,
            )
            if_contamination = st.slider(
                "IsolationForest contamination rate",
                min_value=0.01,
                max_value=0.15,
                value=float(settings.if_contamination),
                step=0.01,
            )
            gemini_enabled = st.checkbox(
                "Enable Gemini AI insights",
                value=bool(settings.gemini_enabled),
                help="When disabled or when GEMINI_API_KEY is missing, Spendora uses deterministic rule-based insights.",
            )

        submitted = st.form_submit_button("Apply Settings", type="primary")
        if submitted:
            new_settings = AppSettings(
                display_name=display_name.strip() or "Aarav",
                currency_symbol=currency_symbol,
                duplicate_window_days=int(duplicate_window_days),
                spike_threshold_pct=float(spike_threshold_pct),
                spike_min_abs_change=float(spike_min_abs_change),
                z_threshold=float(z_threshold),
                if_contamination=float(if_contamination),
                rare_vendor_max_count=settings.rare_vendor_max_count,
                gemini_enabled=bool(gemini_enabled),
                top_n_anomalies_for_ai=settings.top_n_anomalies_for_ai,
            )
            on_apply_settings(new_settings)
            st.success("Settings saved and applied.")

    st.divider()
    st.subheader("Session Data Management")
    st.caption("Clear the currently loaded dataset and return all pages to their empty state.")
    if st.button(
        "Reset Data",
        key="settings_reset_data",
        disabled=not has_data,
    ):
        on_reset_data()
        st.rerun()
