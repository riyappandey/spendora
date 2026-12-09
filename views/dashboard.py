"""Dashboard view: greeting, 4 KPIs, trend & category charts, recent table, AI insights."""

from __future__ import annotations

from typing import Callable, Optional

import altair as alt
import pandas as pd
import streamlit as st

from core.models import AnalysisResult, AppSettings
from ui.components import (
    format_currency,
    get_time_greeting,
    render_badge,
    render_chart_table_expander,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
    severity_badge_text,
)
from ui.theme import PALETTE


def _build_trend_chart(analysis: AnalysisResult, currency: str) -> tuple[alt.Chart, pd.DataFrame]:
    """Build interactive Altair monthly trend chart with dashed forecast extension."""
    monthly = analysis.forecast.monthly_totals.copy()
    monthly["series"] = monthly["is_partial"].map(
        lambda p: "Partial Month (Excluded)" if p else "Actual Spend"
    )
    table_df = monthly[["month", "total", "series"]].rename(
        columns={"month": "Month", "total": f"Amount ({currency})", "series": "Type"}
    )

    actual_df = monthly.loc[~monthly["is_partial"]].copy()
    base_df = monthly.copy()

    area = (
        alt.Chart(actual_df if not actual_df.empty else base_df)
        .mark_area(
            line={"color": PALETTE["neon_violet"], "strokeWidth": 2.5},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(124, 58, 237, 0.38)", offset=0),
                    alt.GradientStop(color="rgba(124, 58, 237, 0.02)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("month:N", title="Month", sort=None),
            y=alt.Y("total:Q", title=f"Total Spend ({currency})"),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("total:Q", title=f"Spend ({currency})", format=",.2f"),
                alt.Tooltip("series:N", title="Status"),
            ],
        )
    )

    points = (
        alt.Chart(base_df)
        .mark_circle(size=75)
        .encode(
            x=alt.X("month:N", sort=None),
            y=alt.Y("total:Q"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=["Actual Spend", "Partial Month (Excluded)", "Forecast"],
                    range=[PALETTE["lavender"], PALETTE["warning"], PALETTE["success"]],
                ),
                legend=alt.Legend(title="Series", orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("total:Q", title=f"Spend ({currency})", format=",.2f"),
                alt.Tooltip("series:N", title="Status"),
            ],
        )
    )

    layers: list[alt.Chart] = [area, points]

    fc = analysis.forecast
    if fc.status == "ready" and fc.predicted_total is not None and not actual_df.empty:
        last_row = actual_df.iloc[-1]
        fc_line_df = pd.DataFrame(
            [
                {"month": str(last_row["month"]), "total": float(last_row["total"]), "series": "Forecast"},
                {"month": fc.next_month_label, "total": float(fc.predicted_total), "series": "Forecast"},
            ]
        )
        fc_line = (
            alt.Chart(fc_line_df)
            .mark_line(strokeDash=[6, 4], strokeWidth=2.5, color=PALETTE["success"])
            .encode(
                x=alt.X("month:N", sort=None),
                y=alt.Y("total:Q"),
            )
        )
        fc_pt_df = pd.DataFrame(
            [{"month": fc.next_month_label, "total": float(fc.predicted_total), "series": "Forecast"}]
        )
        fc_pt = (
            alt.Chart(fc_pt_df)
            .mark_point(size=120, filled=True, color=PALETTE["success"], shape="diamond")
            .encode(
                x=alt.X("month:N", sort=None),
                y=alt.Y("total:Q"),
                tooltip=[
                    alt.Tooltip("month:N", title="Forecast Month"),
                    alt.Tooltip("total:Q", title=f"Predicted ({currency})", format=",.2f"),
                ],
            )
        )
        layers.extend([fc_line, fc_pt])
        table_df = pd.concat(
            [
                table_df,
                pd.DataFrame(
                    [
                        {
                            "Month": fc.next_month_label,
                            f"Amount ({currency})": round(float(fc.predicted_total), 2),
                            "Type": "Forecast",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    chart = (
        alt.layer(*layers)
        .properties(height=320)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            gridColor="rgba(196, 181, 253, 0.1)",
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["muted"],
        )
        .configure_legend(labelColor=PALETTE["text"], titleColor=PALETTE["muted"])
    )
    return chart, table_df


def _build_category_chart(analysis: AnalysisResult, currency: str) -> tuple[alt.Chart, pd.DataFrame]:
    """Build sorted horizontal bar chart of category spend with percentage labels."""
    cat_df = analysis.category_breakdown.copy()
    cat_df["label"] = cat_df["share_pct"].map(lambda p: f"{p:.1f}%")

    bars = (
        alt.Chart(cat_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            x=alt.X("total:Q", title=f"Total Spend ({currency})"),
            y=alt.Y("category:N", sort="-x", title="Category"),
            color=alt.Color(
                "total:Q",
                scale=alt.Scale(range=[PALETTE["primary"], PALETTE["neon_violet"]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("total:Q", title=f"Total ({currency})", format=",.2f"),
                alt.Tooltip("share_pct:Q", title="Share (%)", format=".1f"),
                alt.Tooltip("count:Q", title="Transactions"),
            ],
        )
    )
    text = (
        alt.Chart(cat_df)
        .mark_text(align="left", dx=6, color=PALETTE["lavender"], fontSize=12)
        .encode(
            x=alt.X("total:Q"),
            y=alt.Y("category:N", sort="-x"),
            text="label:N",
        )
    )
    chart = (
        alt.layer(bars, text)
        .properties(height=320)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            gridColor="rgba(196, 181, 253, 0.1)",
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["muted"],
        )
    )
    table_df = cat_df[["category", "total", "share_pct", "count"]].rename(
        columns={
            "category": "Category",
            "total": f"Total ({currency})",
            "share_pct": "Share (%)",
            "count": "Transactions",
        }
    )
    return chart, table_df


def render_dashboard(
    analysis: Optional[AnalysisResult],
    settings: AppSettings,
    on_load_demo: Callable[[], None],
    on_refresh_insights: Callable[[], None],
) -> None:
    """Render the Spendora Dashboard view strictly from computed AnalysisResult."""
    if analysis is None or not analysis.validation.ok:
        render_page_header(
            get_time_greeting(settings.display_name),
            "Upload a transaction CSV or load the demo dataset to uncover spending patterns, anomalies, and forecasts.",
        )
        if render_empty_state(
            "No transaction data loaded yet",
            "Use the sidebar uploader for your own .csv file, or load our 12-month demo dataset with planted anomalies.",
            show_demo_cta=True,
        ):
            on_load_demo()
        return

    df = analysis.validation.df
    cur = settings.currency_symbol
    date_min = df["date"].min().strftime("%Y-%m-%d")
    date_max = df["date"].max().strftime("%Y-%m-%d")

    render_page_header(
        get_time_greeting(settings.display_name),
        f"{analysis.source_name} • {len(df):,} expenses from {date_min} to {date_max}",
    )

    for warn in analysis.validation.report.warnings:
        st.warning(warn)
    for warn in analysis.detection.warnings:
        st.info(warn)

    # Four KPI Cards
    fc = analysis.forecast
    full_months_count = int((~fc.monthly_totals["is_partial"]).sum()) if not fc.monthly_totals.empty else 0
    high_risk = sum(1 for f in analysis.detection.flags if f.severity >= 4)
    forecast_val = format_currency(fc.predicted_total, cur) if fc.status == "ready" else "Insufficient data"
    forecast_delta = (
        f"{fc.next_month_label} • {fc.confidence} confidence"
        if fc.status == "ready"
        else "Needs ≥ 2 full months"
    )

    render_kpi_grid(
        [
            ("Total Expenses", format_currency(analysis.total_expenses, cur), f"{len(df):,} valid transactions"),
            ("Monthly Average", format_currency(analysis.monthly_average, cur), f"Across {full_months_count} full month(s)"),
            (
                "Detected Anomalies",
                f"{analysis.anomaly_count}",
                f"{high_risk} high/critical risk" if analysis.anomaly_count else "All transactions look normal",
            ),
            ("Predicted Next Month", forecast_val, forecast_delta),
        ]
    )

    # Charts Row
    col_trend, col_cat = st.columns([1.35, 1.0], gap="large")
    with col_trend:
        st.subheader("Monthly Expense Trend")
        trend_chart, trend_table = _build_trend_chart(analysis, cur)
        st.altair_chart(trend_chart, use_container_width=True)
        if fc.status == "ready" and fc.predicted_total is not None:
            st.caption(
                f"Summary: Monthly average is {format_currency(analysis.monthly_average, cur)}; "
                f"{fc.next_month_label} forecast is {format_currency(fc.predicted_total, cur)}."
            )
        render_chart_table_expander(trend_table, "View monthly trend as table")

    with col_cat:
        st.subheader("Category Breakdown")
        cat_chart, cat_table = _build_category_chart(analysis, cur)
        st.altair_chart(cat_chart, use_container_width=True)
        if not analysis.category_breakdown.empty:
            top_row = analysis.category_breakdown.iloc[0]
            st.caption(
                f"Summary: Top category is {top_row['category']} at "
                f"{format_currency(float(top_row['total']), cur)} ({top_row['share_pct']:.1f}%)."
            )
        render_chart_table_expander(cat_table, "View category breakdown as table")

    # Recent Transactions Table with Anomaly Badges
    st.subheader("Recent Transactions")
    recent = df.sort_values(["date", "tx_id"], ascending=[False, False]).head(12).copy()
    flags_by_tx = analysis.detection.flags_by_tx
    recent["Risk Status"] = recent["tx_id"].map(
        lambda tid: severity_badge_text(flags_by_tx[tid].severity) if tid in flags_by_tx else "✅ Normal"
    )
    recent_display = pd.DataFrame(
        {
            "ID": recent["tx_id"],
            "Date": recent["date"].dt.strftime("%Y-%m-%d"),
            "Merchant": recent["merchant"],
            "Category": recent["category"],
            f"Amount ({cur})": recent["amount"].map(lambda x: f"{x:,.2f}"),
            "Risk Status": recent["Risk Status"],
        }
    )
    st.dataframe(recent_display, use_container_width=True, hide_index=True)

    # AI Insights Panel
    st.subheader("Financial Intelligence & Insights")
    head_l, head_r = st.columns([3, 1])
    insights = analysis.insights
    with head_l:
        if insights is not None:
            variant = "muted" if insights.is_fallback else "ok"
            render_badge(insights.source_label, variant=variant)
    with head_r:
        if st.button("Generate / Refresh insights", key="dashboard_refresh_insights", use_container_width=True):
            on_refresh_insights()
            st.rerun()

    if insights is None:
        st.info("Click 'Generate / Refresh insights' to analyze these results.")
        return

    if insights.error_detail:
        st.caption(f"Note: {insights.error_detail}")

    st.markdown(f"**Executive Summary:** {insights.summary}")

    pat_col, sav_col = st.columns(2, gap="large")
    with pat_col:
        st.markdown("**Key Spending Patterns**")
        for pat in insights.key_patterns:
            st.markdown(f"- {pat}")
    with sav_col:
        st.markdown("**Savings Opportunities**")
        for opp in insights.savings_opportunities:
            st.markdown(f"- {opp}")

    st.markdown(f"**Forecast Commentary:** {insights.forecast_commentary}")
