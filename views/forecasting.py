"""Forecasting view: history + next-month prediction band and per-category forecast table."""

from __future__ import annotations

from typing import Callable, Optional

import altair as alt
import pandas as pd
import streamlit as st

from core.models import AnalysisResult, AppSettings
from ui.components import (
    format_currency,
    render_badge,
    render_chart_table_expander,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
)
from ui.theme import PALETTE


def render_forecasting(
    analysis: Optional[AnalysisResult],
    settings: AppSettings,
    on_load_demo: Callable[[], None],
) -> None:
    """Render monthly history, predicted next-month spend with interval, and category breakdown."""
    render_page_header(
        "Expense Forecasting",
        "Statistical next-month projection excluding incomplete partial months, with uncertainty range.",
    )

    if analysis is None or not analysis.validation.ok:
        if render_empty_state(
            "No expense history to forecast",
            "Upload a CSV with at least 2 full months of transactions or load the demo dataset.",
            show_demo_cta=True,
        ):
            on_load_demo()
        return

    fc = analysis.forecast
    cur = settings.currency_symbol

    if fc.partial_month_excluded:
        st.info(
            f"Incomplete month **{fc.partial_month_excluded}** was detected and excluded from trend fitting "
            "so partial-month totals do not skew the forecast downward."
        )

    if fc.status == "insufficient_data":
        st.warning(fc.note)
        if not fc.monthly_totals.empty:
            st.subheader("Observed Monthly Totals")
            st.dataframe(fc.monthly_totals, use_container_width=True, hide_index=True)
        return

    render_kpi_grid(
        [
            ("Forecast Month", fc.next_month_label, fc.method),
            ("Predicted Total", format_currency(fc.predicted_total, cur), f"Confidence: {fc.confidence}"),
            ("Lower Bound", format_currency(fc.lower_bound, cur), "Residual std lower estimate"),
            ("Upper Bound", format_currency(fc.upper_bound, cur), "Residual std upper estimate"),
        ]
    )

    render_badge(f"Model: {fc.method} • {fc.confidence} confidence", variant="elevated")
    st.caption(fc.note)

    # Chart: Historical + Forecast + Uncertainty Band
    hist_df = fc.monthly_totals.loc[~fc.monthly_totals["is_partial"]].copy()
    hist_df["lower"] = hist_df["total"]
    hist_df["upper"] = hist_df["total"]
    hist_df["kind"] = "Actual"

    last_actual = hist_df.iloc[-1]
    fc_df = pd.DataFrame(
        [
            {
                "month": str(last_actual["month"]),
                "total": float(last_actual["total"]),
                "lower": float(last_actual["total"]),
                "upper": float(last_actual["total"]),
                "kind": "Forecast",
            },
            {
                "month": fc.next_month_label,
                "total": float(fc.predicted_total or 0.0),
                "lower": float(fc.lower_bound or 0.0),
                "upper": float(fc.upper_bound or 0.0),
                "kind": "Forecast",
            },
        ]
    )

    hist_line = (
        alt.Chart(hist_df)
        .mark_line(point=True, strokeWidth=2.5, color=PALETTE["neon_violet"])
        .encode(
            x=alt.X("month:N", title="Month", sort=None),
            y=alt.Y("total:Q", title=f"Spend ({cur})"),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("total:Q", title=f"Actual ({cur})", format=",.2f"),
            ],
        )
    )

    band = (
        alt.Chart(fc_df)
        .mark_area(opacity=0.25, color=PALETTE["success"])
        .encode(
            x=alt.X("month:N", sort=None),
            y=alt.Y("lower:Q"),
            y2=alt.Y2("upper:Q"),
        )
    )

    fc_line = (
        alt.Chart(fc_df)
        .mark_line(strokeDash=[6, 4], strokeWidth=2.5, color=PALETTE["success"])
        .encode(
            x=alt.X("month:N", sort=None),
            y=alt.Y("total:Q"),
        )
    )

    fc_point = (
        alt.Chart(fc_df.iloc[[1]])
        .mark_point(size=130, filled=True, color=PALETTE["success"], shape="diamond")
        .encode(
            x=alt.X("month:N", sort=None),
            y=alt.Y("total:Q"),
            tooltip=[
                alt.Tooltip("month:N", title="Forecast Month"),
                alt.Tooltip("total:Q", title=f"Predicted ({cur})", format=",.2f"),
                alt.Tooltip("lower:Q", title=f"Lower ({cur})", format=",.2f"),
                alt.Tooltip("upper:Q", title=f"Upper ({cur})", format=",.2f"),
            ],
        )
    )

    chart = (
        alt.layer(hist_line, band, fc_line, fc_point)
        .properties(height=340)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            gridColor="rgba(196, 181, 253, 0.1)",
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["muted"],
        )
    )

    st.subheader("Historical Trend & Next-Month Projection")
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        f"Summary: Next-month ({fc.next_month_label}) prediction is "
        f"{format_currency(fc.predicted_total, cur)} "
        f"(range {format_currency(fc.lower_bound, cur)} to {format_currency(fc.upper_bound, cur)})."
    )

    table_df = pd.concat(
        [
            hist_df[["month", "total", "lower", "upper", "kind"]],
            fc_df.iloc[[1]][["month", "total", "lower", "upper", "kind"]],
        ],
        ignore_index=True,
    ).rename(
        columns={
            "month": "Month",
            "total": f"Amount ({cur})",
            "lower": f"Lower ({cur})",
            "upper": f"Upper ({cur})",
            "kind": "Type",
        }
    )
    render_chart_table_expander(table_df, "View forecast series as table")

    if fc.category_forecasts:
        st.subheader("Per-Category Forecast")
        cat_table = pd.DataFrame(
            [
                {
                    "Category": c.category,
                    f"Last Full Month ({cur})": round(c.last_full_month, 2),
                    f"Predicted Next Month ({cur})": round(c.predicted_spend, 2),
                    f"Lower ({cur})": round(c.lower_bound, 2),
                    f"Upper ({cur})": round(c.upper_bound, 2),
                    f"Historical Total ({cur})": round(c.historical_total, 2),
                    "Method": c.method,
                }
                for c in fc.category_forecasts
            ]
        )
        st.dataframe(cat_table, use_container_width=True, hide_index=True)
