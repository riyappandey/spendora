"""Single source-of-truth analysis pipeline with Streamlit caching."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd
import streamlit as st

from core.detection import detect_anomalies
from core.forecasting import compute_forecast
from core.insights import generate_insights
from core.models import (
    AnalysisResult,
    AppSettings,
    DetectionResult,
    ForecastResult,
    InsightsResult,
    ValidationResult,
)
from core.validation import validate_csv


@st.cache_data(show_spinner=False)
def _cached_detection(
    df: pd.DataFrame,
    dataset_hash: str,
    settings_key: str,
    _settings: AppSettings,
) -> DetectionResult:
    """Cache anomaly detection keyed by dataset hash and detection settings key."""
    _ = (dataset_hash, settings_key)
    return detect_anomalies(df, _settings)


@st.cache_data(show_spinner=False)
def _cached_forecast(df: pd.DataFrame, dataset_hash: str) -> ForecastResult:
    """Cache monthly aggregation and forecasting keyed by dataset hash."""
    _ = dataset_hash
    return compute_forecast(df)


@st.cache_data(show_spinner=False)
def _cached_insights(
    df: pd.DataFrame,
    dataset_hash: str,
    detection_key: str,
    currency_symbol: str,
    gemini_enabled: bool,
    top_n: int,
    refresh_nonce: int,
    _detection: DetectionResult,
    _forecast: ForecastResult,
    _settings: AppSettings,
) -> InsightsResult:
    """Cache AI/fallback insights per dataset hash, settings key, and manual refresh nonce."""
    _ = (dataset_hash, detection_key, currency_symbol, gemini_enabled, top_n, refresh_nonce)
    return generate_insights(df, _detection, _forecast, _settings)


def run_analysis(
    source: Union[bytes, io.BytesIO, str, Path, pd.DataFrame],
    settings: AppSettings,
    filename: Optional[str] = None,
    source_name: str = "Uploaded CSV",
    include_insights: bool = True,
    refresh_nonce: int = 0,
    gemini_client: Any = None,
) -> AnalysisResult:
    """Run the full Spendora pipeline: validate -> clean -> detect -> aggregate -> forecast -> insights.

    Args:
        source: CSV bytes, stream, path, or DataFrame.
        settings: Current AppSettings driving detection thresholds and AI behavior.
        filename: Optional filename to enforce `.csv` check.
        source_name: Human-readable label for the loaded dataset.
        include_insights: Whether to generate AI/rule-based insights as part of the run.
        refresh_nonce: Incrementing counter to force fresh Gemini insight generation.
        gemini_client: Optional injected Gemini client (primarily for testing).

    Returns:
        AnalysisResult populated from real computation (never raises on bad CSV).
    """
    validation: ValidationResult = validate_csv(source, filename=filename)
    if not validation.ok:
        empty_det = detect_anomalies(validation.df, settings)
        empty_fc = compute_forecast(validation.df)
        return AnalysisResult(
            source_name=source_name,
            dataset_hash=validation.dataset_hash,
            settings_hash=settings.detection_key(),
            validation=validation,
            detection=empty_det,
            forecast=empty_fc,
            insights=None,
        )

    df = validation.df
    ds_hash = validation.dataset_hash
    det_key = settings.detection_key()

    detection = _cached_detection(df, ds_hash, det_key, settings)
    forecast = _cached_forecast(df, ds_hash)

    total_expenses = round(float(df["amount"].sum()), 2)
    full_months = forecast.monthly_totals.loc[~forecast.monthly_totals["is_partial"]]
    if not full_months.empty:
        monthly_average = round(float(full_months["total"].mean()), 2)
    elif not forecast.monthly_totals.empty:
        monthly_average = round(float(forecast.monthly_totals["total"].mean()), 2)
    else:
        monthly_average = total_expenses

    cat_breakdown = (
        df.groupby("category", as_index=False)["amount"]
        .agg(total="sum", count="count")
        .sort_values("total", ascending=False)
        .reset_index(drop=True)
    )
    cat_breakdown["total"] = cat_breakdown["total"].round(2)
    cat_breakdown["share_pct"] = (
        (cat_breakdown["total"] / max(total_expenses, 1e-9)) * 100.0
    ).round(1)

    insights: Optional[InsightsResult] = None
    if include_insights:
        if gemini_client is not None:
            insights = generate_insights(df, detection, forecast, settings, client=gemini_client)
        else:
            insights = _cached_insights(
                df,
                ds_hash,
                det_key,
                settings.currency_symbol,
                settings.gemini_enabled,
                settings.top_n_anomalies_for_ai,
                refresh_nonce,
                detection,
                forecast,
                settings,
            )

    return AnalysisResult(
        source_name=source_name,
        dataset_hash=ds_hash,
        settings_hash=det_key,
        validation=validation,
        detection=detection,
        forecast=forecast,
        insights=insights,
        total_expenses=total_expenses,
        monthly_average=monthly_average,
        anomaly_count=len(detection.flags),
        category_breakdown=cat_breakdown,
    )
