"""Unit tests for core.detection and planted anomalies in sample_transactions.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.detection import detect_anomalies
from core.models import AppSettings
from core.validation import validate_csv

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"


def test_planted_anomalies_detected_in_sample_dataset() -> None:
    val = validate_csv(SAMPLE_CSV)
    assert val.ok is True
    det = detect_anomalies(val.df, AppSettings())

    # 1. All 3 planted duplicates flagged
    dup_flags = [f for f in det.flags if "duplicate" in f.anomaly_types]
    dup_pairs = {(f.date, f.merchant, f.amount) for f in dup_flags}
    assert ("2025-03-14", "Blue Bottle Coffee", 18.50) in dup_pairs
    assert ("2025-06-12", "Metro Transit", 45.00) in dup_pairs
    assert ("2025-09-19", "Whole Foods Market", 124.80) in dup_pairs

    # 2. Both first-time high-value vendors flagged
    vendor_flags = [f for f in det.flags if "unusual_vendor" in f.anomaly_types]
    vendor_names = {f.merchant for f in vendor_flags}
    assert "Apex Luxury Jewelers" in vendor_names
    assert "Summit Alpine Resort" in vendor_names

    # 3. Month-8 Travel spending spike flagged
    assert any(s.month == "2025-08" and s.category == "Travel" for s in det.spike_summaries)
    assert any(
        "spending_spike" in f.anomaly_types and f.category == "Travel" and f.date.startswith("2025-08")
        for f in det.flags
    )

    # 4. All 3 extreme statistical outliers flagged
    stat_flags = [
        f
        for f in det.flags
        if "statistical_zscore" in f.anomaly_types or "isolation_forest" in f.anomaly_types
    ]
    stat_hits = {(f.merchant, f.amount) for f in stat_flags}
    assert ("Whole Foods Market", 1890.00) in stat_hits
    assert ("City Bistro", 920.00) in stat_hits
    assert ("ConEdison Electric", 1150.00) in stat_hits


def test_clean_data_produces_minimal_or_zero_flags() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for m in range(1, 5):
        for d in [2, 8, 15, 22]:
            rows.append(
                {
                    "date": f"2025-{m:02d}-{d:02d}",
                    "merchant": "Whole Foods Market",
                    "category": "Groceries",
                    "amount": round(float(rng.uniform(75.0, 85.0)), 2),
                }
            )
            rows.append(
                {
                    "date": f"2025-{m:02d}-{d+1:02d}",
                    "merchant": "City Bistro",
                    "category": "Dining",
                    "amount": round(float(rng.uniform(28.0, 34.0)), 2),
                }
            )
    val = validate_csv(pd.DataFrame(rows))
    assert val.ok is True
    # Disable IsolationForest contamination noise check or test with low contamination
    det = detect_anomalies(val.df, AppSettings(if_contamination=0.01))
    assert det.counts_by_type["duplicate"] == 0
    assert det.counts_by_type["unusual_vendor"] == 0
    assert det.counts_by_type["spending_spike"] == 0
    assert det.counts_by_type["statistical_zscore"] == 0


def test_small_data_skips_zscore_and_isolation_forest() -> None:
    rows = [
        {"date": "2025-01-01", "merchant": "Store A", "category": "Groceries", "amount": 20.0},
        {"date": "2025-01-05", "merchant": "Store A", "category": "Groceries", "amount": 25.0},
        {"date": "2025-01-10", "merchant": "Store A", "category": "Groceries", "amount": 500.0},
        {"date": "2025-01-12", "merchant": "Store B", "category": "Dining", "amount": 15.0},
    ]
    val = validate_csv(pd.DataFrame(rows))
    assert val.ok is True
    det = detect_anomalies(val.df, AppSettings())
    assert det.counts_by_type["statistical_zscore"] == 0
    assert det.counts_by_type["isolation_forest"] == 0
    assert any("IsolationForest" in w for w in det.warnings)


def test_threshold_change_alters_duplicate_count() -> None:
    rows = [
        {"date": "2025-01-01", "merchant": "Coffee", "category": "Dining", "amount": 15.0},
        {"date": "2025-01-03", "merchant": "Coffee", "category": "Dining", "amount": 15.0},
    ]
    val = validate_csv(pd.DataFrame(rows))
    det_w3 = detect_anomalies(val.df, AppSettings(duplicate_window_days=3))
    det_w1 = detect_anomalies(val.df, AppSettings(duplicate_window_days=1))
    assert det_w3.counts_by_type["duplicate"] == 1
    assert det_w1.counts_by_type["duplicate"] == 0
