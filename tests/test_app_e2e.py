"""End-to-end Streamlit AppTest journey covering every UI control and pipeline integration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.forecasting import compute_forecast
from core.models import AppSettings
from core.pipeline import run_analysis

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"


def _click_button(at: AppTest, key: str) -> AppTest:
    """Find a button by key and click it."""
    for btn in at.button:
        if btn.key == key:
            return btn.click().run(timeout=30)
    raise AssertionError(f"Button with key '{key}' not found.")


def test_full_user_journey_with_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # 1. Start with no data -> empty state shown
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    assert not at.exception
    empty_html = " ".join(m.value for m in at.markdown)
    assert "No transaction data loaded yet" in empty_html

    # 2. Load sample CSV -> KPIs match independent pandas & core computation
    at = _click_button(at, "sidebar_load_demo")
    assert not at.exception

    raw_df = pd.read_csv(SAMPLE_CSV)
    expected_total = round(float(raw_df["amount"].sum()), 2)
    raw_df["period"] = pd.to_datetime(raw_df["date"]).dt.to_period("M")
    expected_monthly_avg = round(float(raw_df.groupby("period")["amount"].sum().mean()), 2)

    analysis = at.session_state["analysis"]
    assert analysis is not None
    assert abs(analysis.total_expenses - expected_total) < 1e-2
    assert abs(analysis.monthly_average - expected_monthly_avg) < 1e-2

    kpi_html = " ".join(m.value for m in at.markdown)
    assert f"${expected_total:,.2f}" in kpi_html
    assert f"${expected_monthly_avg:,.2f}" in kpi_html
    assert str(analysis.anomaly_count) in kpi_html

    # Without GEMINI_API_KEY, rule-based fallback label must be visible
    assert "Rule-based insights (Gemini unavailable)" in kpi_html

    # 3. Navigate to Anomaly Detection -> planted anomalies appear
    at = _click_button(at, "nav_Anomaly Detection")
    assert not at.exception
    expander_labels = " ".join(e.label for e in at.expander)
    assert "Blue Bottle Coffee" in expander_labels
    assert "Apex Luxury Jewelers" in expander_labels
    assert "Summit Alpine Resort" in expander_labels
    assert "Whole Foods Market" in expander_labels

    # 4. Navigate to Forecasting -> forecast value matches compute_forecast()
    at = _click_button(at, "nav_Forecasting")
    assert not at.exception
    expected_fc = compute_forecast(analysis.validation.df)
    fc_html = " ".join(m.value for m in at.markdown)
    assert f"${expected_fc.predicted_total:,.2f}" in fc_html
    assert expected_fc.next_month_label in fc_html

    # 5. Navigate to Transactions -> apply filters and verify counts match pandas
    at = _click_button(at, "nav_Transactions")
    assert not at.exception
    at.checkbox(key="tx_anomalies_only").check().run(timeout=30)
    flagged_metric = [m.value for m in at.metric if m.label == "Matching Transactions"][0]
    assert int(flagged_metric.replace(",", "")) == len(analysis.detection.flags)

    at.text_input(key="tx_search").input("Apex Luxury").run(timeout=30)
    search_metric = [m.value for m in at.metric if m.label == "Matching Transactions"][0]
    assert int(search_metric) == 1

    # Filter returning zero rows -> empty filter state + Reset filters button works
    at.text_input(key="tx_search").input("NONEXISTENT_MERCHANT_XYZ").run(timeout=30)
    assert any("No transactions match these filters" in w.value for w in at.warning)
    at = _click_button(at, "tx_reset_filters_empty")
    assert not at.exception
    reset_metric = [m.value for m in at.metric if m.label == "Matching Transactions"][0]
    assert int(reset_metric.replace(",", "")) == len(analysis.validation.df)

    # 6. Navigate to Settings -> change currency & thresholds and confirm KPIs & anomaly count update
    at = _click_button(at, "nav_Settings")
    assert not at.exception
    initial_anom_count = at.session_state["analysis"].anomaly_count

    for sel in at.selectbox:
        if sel.label == "Currency symbol":
            sel.select("₹")
    for num_in in at.number_input:
        if num_in.label == "Duplicate charge window (days)":
            num_in.set_value(0)
        elif num_in.label == "Robust Z-score threshold":
            num_in.set_value(6.0)
    for sl in at.slider:
        if "IsolationForest" in sl.label:
            sl.set_value(0.10)
    submitted = False
    for btn in at.button:
        if "Apply Settings" in btn.label:
            at = btn.click().run(timeout=30)
            submitted = True
            break
    assert submitted
    assert not at.exception
    assert at.session_state["settings"].currency_symbol == "₹"
    assert at.session_state["settings"].duplicate_window_days == 0
    assert at.session_state["settings"].z_threshold == 6.0
    updated_anom_count = at.session_state["analysis"].anomaly_count
    assert updated_anom_count != initial_anom_count

    # 7. Trigger mocked Gemini AI at SDK boundary -> attached explanations render
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    at = _click_button(at, "nav_Dashboard")
    top_flag = at.session_state["analysis"].detection.flags[0]
    mocked_payload = json.dumps(
        {
            "summary": "AI analyzed all categories successfully.",
            "key_patterns": ["Dining and Groceries are steady."],
            "anomaly_explanations": [
                {
                    "id": top_flag.tx_id,
                    "explanation": f"AI explanation attached to {top_flag.tx_id}.",
                    "recommended_action": "Verify receipt with vendor.",
                }
            ],
            "savings_opportunities": ["Review travel spikes."],
            "forecast_commentary": "Spend expected to trend modestly upward.",
        }
    )

    class MockClient:
        def __init__(self, **kwargs):
            self.models = SimpleNamespace(
                generate_content=lambda **kw: SimpleNamespace(text=mocked_payload)
            )

    with patch("google.genai.Client", MockClient):
        at = _click_button(at, "dashboard_refresh_insights")
        assert not at.exception
        dash_text = " ".join(m.value for m in at.markdown)
        assert "AI analyzed all categories successfully." in dash_text
        assert "Gemini AI" in dash_text

        at = _click_button(at, "nav_Anomaly Detection")
        anom_text = " ".join(m.value for m in at.markdown)
        assert f"AI explanation attached to {top_flag.tx_id}." in anom_text

    # 8. Gemini raising an exception -> labelled rule-based fallback shown
    class FailingClient:
        def __init__(self, **kwargs):
            self.models = SimpleNamespace(
                generate_content=lambda **kw: (_ for _ in ()).throw(RuntimeError("API Timeout"))
            )

    at = _click_button(at, "nav_Dashboard")
    with patch("google.genai.Client", FailingClient):
        at = _click_button(at, "dashboard_refresh_insights")
        assert not at.exception
        fallback_text = " ".join(m.value for m in at.markdown)
        assert "Rule-based insights (Gemini unavailable)" in fallback_text

    # 9. Invalid CSV produces friendly error without crashing
    bad_res = run_analysis(b"col1,col2\n1,2\n", AppSettings(), filename="bad.csv")
    assert bad_res.validation.ok is False
    at.session_state["last_error"] = bad_res.validation.error_message
    at.run(timeout=30)
    assert not at.exception
    assert len(at.error) >= 1
    assert "Missing required column" in at.error[0].value

    # 10. Reset Data in Settings clears session state and restores empty state
    at = _click_button(at, "nav_Settings")
    at = _click_button(at, "settings_reset_data")
    assert not at.exception
    assert at.session_state["analysis"] is None
    at = _click_button(at, "nav_Dashboard")
    reset_html = " ".join(m.value for m in at.markdown)
    assert "No transaction data loaded yet" in reset_html
