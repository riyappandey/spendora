"""Monthly expense aggregation and next-month forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from core.models import CategoryForecast, ForecastResult

LR_BLEND_WEIGHT: float = 0.65
MA_WINDOW: int = 3
INTERVAL_Z: float = 1.28  # ~80% interval from residual std


def _forecast_series(values: np.ndarray) -> tuple[float, float, float, str]:
    """Compute next-period point forecast, lower/upper bounds, and method label."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, "No history"
    if n == 1:
        val = max(0.0, float(values[0]))
        return val, val * 0.85, val * 1.15, "Single-month baseline"
    if n <= 3:
        window = min(MA_WINDOW, n)
        pred = max(0.0, float(np.mean(values[-window:])))
        resid_std = float(np.std(values, ddof=1))
        lower = max(0.0, pred - INTERVAL_Z * resid_std)
        upper = pred + INTERVAL_Z * resid_std
        return pred, lower, upper, f"{window}-Month Moving Average"

    x = np.arange(n, dtype=float).reshape(-1, 1)
    y = values.astype(float)
    model = LinearRegression()
    model.fit(x, y)
    lr_next = float(model.predict(np.array([[float(n)]]))[0])
    ma3 = float(np.mean(y[-MA_WINDOW:]))
    pred = max(0.0, LR_BLEND_WEIGHT * lr_next + (1.0 - LR_BLEND_WEIGHT) * ma3)

    fitted = model.predict(x)
    residuals = y - fitted
    ddof = 2 if n > 2 else 1
    resid_std = float(np.sqrt(np.sum(residuals**2) / max(1, n - ddof)))
    lower = max(0.0, pred - INTERVAL_Z * resid_std)
    upper = pred + INTERVAL_Z * resid_std
    return pred, lower, upper, "Linear Regression + 3-Month MA Blend"


def _is_latest_month_partial(max_date: pd.Timestamp, num_months: int) -> bool:
    """Detect whether the latest month in the dataset is an incomplete/partial month."""
    latest_period = max_date.to_period("M")
    today = pd.Timestamp.today()
    today_period = today.to_period("M")

    # Case 1: Dataset's latest month is the current calendar month and hasn't ended
    if latest_period == today_period and max_date.day < latest_period.days_in_month:
        return True

    # Case 2: Multi-month history where final month cuts off early (> 4 days before month end)
    if num_months >= 2 and max_date.day <= latest_period.days_in_month - 5:
        return True

    return False


def compute_forecast(df: pd.DataFrame) -> ForecastResult:
    """Aggregate monthly totals and predict next-month expenses.

    Excludes a detected partial latest month from trend calculation and returns
    overall and per-category forecasts with confidence intervals.
    """
    empty_monthly = pd.DataFrame(columns=["month", "total", "is_partial"])
    empty_cat = pd.DataFrame(columns=["month", "category", "total"])

    if df.empty:
        return ForecastResult(
            status="insufficient_data",
            monthly_totals=empty_monthly,
            category_monthly=empty_cat,
            predicted_total=None,
            lower_bound=None,
            upper_bound=None,
            next_month_label="Next Month",
            method="Insufficient data",
            confidence="Low",
            note="No transactions available to forecast.",
        )

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["period"] = work["date"].dt.to_period("M")

    min_p = work["period"].min()
    max_p = work["period"].max()
    all_periods = pd.period_range(min_p, max_p, freq="M")

    raw_monthly = work.groupby("period")["amount"].sum().reindex(all_periods, fill_value=0.0)
    max_date = work["date"].max()
    has_partial = _is_latest_month_partial(max_date, len(all_periods))

    partial_label: str | None = str(max_p) if has_partial else None
    monthly_df = pd.DataFrame(
        {
            "month": [str(p) for p in all_periods],
            "total": raw_monthly.to_numpy(dtype=float).round(2),
            "is_partial": [bool(has_partial and p == max_p) for p in all_periods],
        }
    )

    cat_monthly = (
        work.groupby(["period", "category"], as_index=False)["amount"]
        .sum()
        .assign(month=lambda d: d["period"].astype(str))
        .rename(columns={"amount": "total"})[["month", "category", "total"]]
        .sort_values(["month", "category"], kind="mergesort")
        .reset_index(drop=True)
    )
    cat_monthly["total"] = cat_monthly["total"].round(2)

    full_df = monthly_df.loc[~monthly_df["is_partial"]].reset_index(drop=True)
    full_periods = [p for p in all_periods if not (has_partial and p == max_p)]
    next_period = (full_periods[-1] if full_periods else max_p) + 1
    next_month_label = str(next_period)

    n_full = len(full_df)
    if n_full < 2:
        note = (
            f"Only {n_full} complete month(s) available"
            + (f" after excluding partial month {partial_label}." if partial_label else ".")
            + " At least 2 full months are required for forecasting."
        )
        return ForecastResult(
            status="insufficient_data",
            monthly_totals=monthly_df,
            category_monthly=cat_monthly,
            predicted_total=None,
            lower_bound=None,
            upper_bound=None,
            next_month_label=next_month_label,
            method="Insufficient data (< 2 full months)",
            confidence="Low",
            partial_month_excluded=partial_label,
            note=note,
        )

    values = full_df["total"].to_numpy(dtype=float)
    pred, lower, upper, method = _forecast_series(values)

    # Compute confidence label
    if n_full >= 6:
        x = np.arange(n_full, dtype=float).reshape(-1, 1)
        resid = values - LinearRegression().fit(x, values).predict(x)
        resid_std = float(np.std(resid, ddof=2))
        cv = resid_std / max(pred, 1.0)
        confidence = "High" if cv < 0.15 else "Medium"
    elif n_full >= 4:
        confidence = "Medium"
    else:
        confidence = "Low-Moderate"

    note_parts = [f"Trained on {n_full} complete month(s) ({full_df['month'].iloc[0]} to {full_df['month'].iloc[-1]})."]
    if partial_label:
        note_parts.append(
            f"Excluded current/incomplete month {partial_label} (data through {max_date.strftime('%Y-%m-%d')}) from trend fitting."
        )
    if n_full < 4:
        note_parts.append("Using moving average only (4+ full months enables trend regression).")

    # Per-category forecasts for top categories (by historical spend)
    full_month_strs = full_df["month"].tolist()
    top_categories = (
        work.groupby("category")["amount"].sum().sort_values(ascending=False).head(8).index.tolist()
    )
    cat_pivot = (
        cat_monthly.loc[cat_monthly["month"].isin(full_month_strs)]
        .pivot(index="month", columns="category", values="total")
        .reindex(full_month_strs, fill_value=0.0)
        .fillna(0.0)
    )

    category_forecasts: list[CategoryForecast] = []
    for cat in top_categories:
        cat_vals = (
            cat_pivot[cat].to_numpy(dtype=float)
            if cat in cat_pivot.columns
            else np.zeros(len(full_month_strs), dtype=float)
        )
        c_pred, c_low, c_high, c_method = _forecast_series(cat_vals)
        category_forecasts.append(
            CategoryForecast(
                category=cat,
                historical_total=round(float(work.loc[work["category"] == cat, "amount"].sum()), 2),
                last_full_month=round(float(cat_vals[-1]) if len(cat_vals) else 0.0, 2),
                predicted_spend=round(c_pred, 2),
                lower_bound=round(c_low, 2),
                upper_bound=round(c_high, 2),
                method=c_method,
            )
        )

    return ForecastResult(
        status="ready",
        monthly_totals=monthly_df,
        category_monthly=cat_monthly,
        predicted_total=round(pred, 2),
        lower_bound=round(lower, 2),
        upper_bound=round(upper, 2),
        next_month_label=next_month_label,
        method=method,
        confidence=confidence,
        partial_month_excluded=partial_label,
        note=" ".join(note_parts),
        category_forecasts=category_forecasts,
    )
