"""Unit tests for core.forecasting."""

from __future__ import annotations

import pandas as pd

from core.forecasting import LR_BLEND_WEIGHT, compute_forecast
from core.validation import validate_csv


def _monthly_df(month_totals: list[tuple[str, float]]) -> pd.DataFrame:
    rows = [
        {
            "date": date_str,
            "merchant": "General Store",
            "category": "Shopping",
            "amount": amt,
        }
        for date_str, amt in month_totals
    ]
    return validate_csv(pd.DataFrame(rows)).df


def test_known_linear_series_forecast() -> None:
    # 6 complete months (end of month) rising linearly by +100 each month
    df = _monthly_df(
        [
            ("2025-01-28", 1000.0),
            ("2025-02-28", 1100.0),
            ("2025-03-30", 1200.0),
            ("2025-04-29", 1300.0),
            ("2025-05-30", 1400.0),
            ("2025-06-29", 1500.0),
        ]
    )
    fc = compute_forecast(df)
    assert fc.status == "ready"
    assert fc.next_month_label == "2025-07"
    assert fc.partial_month_excluded is None
    assert "Linear Regression" in fc.method

    expected_lr = 1600.0
    expected_ma3 = (1300.0 + 1400.0 + 1500.0) / 3.0
    expected_blend = round(LR_BLEND_WEIGHT * expected_lr + (1.0 - LR_BLEND_WEIGHT) * expected_ma3, 2)
    assert fc.predicted_total == expected_blend
    assert fc.lower_bound is not None and fc.upper_bound is not None
    assert fc.lower_bound <= fc.predicted_total <= fc.upper_bound


def test_partial_month_is_excluded_from_trend() -> None:
    df = _monthly_df(
        [
            ("2025-01-28", 1000.0),
            ("2025-02-28", 1100.0),
            ("2025-03-30", 1200.0),
            ("2025-04-29", 1300.0),
            ("2025-05-10", 250.0),  # Partial month ending on the 10th
        ]
    )
    fc = compute_forecast(df)
    assert fc.status == "ready"
    assert fc.partial_month_excluded == "2025-05"
    assert fc.next_month_label == "2025-05"
    assert fc.predicted_total is not None and fc.predicted_total > 1200.0


def test_two_to_three_months_uses_moving_average_only() -> None:
    df = _monthly_df(
        [
            ("2025-01-29", 900.0),
            ("2025-02-28", 1100.0),
            ("2025-03-30", 1000.0),
        ]
    )
    fc = compute_forecast(df)
    assert fc.status == "ready"
    assert "Moving Average" in fc.method
    assert fc.predicted_total == 1000.0


def test_insufficient_data_state() -> None:
    df = _monthly_df([("2025-01-29", 900.0)])
    fc = compute_forecast(df)
    assert fc.status == "insufficient_data"
    assert fc.predicted_total is None
    assert fc.lower_bound is None
    assert fc.upper_bound is None
