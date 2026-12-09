"""Anomaly detection engine: duplicates, unusual vendors, spending spikes, statistical & ML outliers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from core.models import (
    ANOMALY_TYPE_LABELS,
    AnomalyFlag,
    AppSettings,
    DetectionResult,
    SpikeSummary,
)


def _add_candidate(
    store: dict[str, dict[str, Any]],
    tx_id: str,
    row_meta: dict[str, Any],
    anomaly_type: str,
    reason: str,
    severity: int,
    score: float,
) -> None:
    """Merge a detector hit into the per-transaction candidate dictionary."""
    severity = int(max(1, min(5, severity)))
    score = float(max(0.0, min(1.0, score)))
    if tx_id not in store:
        store[tx_id] = {
            "tx_id": tx_id,
            "date": row_meta["date"],
            "merchant": row_meta["merchant"],
            "category": row_meta["category"],
            "amount": float(row_meta["amount"]),
            "anomaly_types": [anomaly_type],
            "reasons": [reason],
            "severity": severity,
            "score": score,
        }
        return

    entry = store[tx_id]
    if anomaly_type not in entry["anomaly_types"]:
        entry["anomaly_types"].append(anomaly_type)
    if reason not in entry["reasons"]:
        entry["reasons"].append(reason)
    entry["severity"] = max(entry["severity"], severity)
    entry["score"] = max(entry["score"], score)


def _detect_duplicates(
    df: pd.DataFrame,
    meta_by_id: dict[str, dict[str, Any]],
    store: dict[str, dict[str, Any]],
    window_days: int,
) -> None:
    """Flag later duplicate charges with same normalized merchant and rounded amount within window."""
    if df.empty or window_days < 0:
        return

    work = df[["tx_id", "date", "merchant", "amount"]].copy()
    work["merchant_norm"] = work["merchant"].str.lower().str.strip()
    work["amount_round"] = work["amount"].round(2)
    work = work.sort_values(["merchant_norm", "amount_round", "date", "tx_id"], kind="mergesort")

    grp = work.groupby(["merchant_norm", "amount_round"], sort=False)
    work["prev_date"] = grp["date"].shift(1)
    work["diff_days"] = (work["date"] - work["prev_date"]).dt.days

    dup_mask = work["diff_days"].notna() & (work["diff_days"] <= window_days)
    for row in work.loc[dup_mask].itertuples(index=False):
        diff = int(row.diff_days)
        prev_str = row.prev_date.strftime("%Y-%m-%d")
        severity = 4 if diff == 0 else 3
        score = min(1.0, 0.72 + 0.07 * max(0, window_days - diff))
        reason = (
            f"Duplicate charge: same merchant '{row.merchant}' and amount "
            f"({row.amount:.2f}) within {diff} day(s) of {prev_str}."
        )
        _add_candidate(store, row.tx_id, meta_by_id[row.tx_id], "duplicate", reason, severity, score)


def _detect_unusual_vendors(
    df: pd.DataFrame,
    meta_by_id: dict[str, dict[str, Any]],
    store: dict[str, dict[str, Any]],
    rare_vendor_max_count: int,
) -> None:
    """Flag first-seen high-value vendors and very rare merchants with high spend."""
    if df.empty:
        return

    work = df[["tx_id", "date", "merchant", "category", "amount"]].sort_values(
        ["date", "tx_id"], kind="mergesort"
    ).reset_index(drop=True)
    work["merchant_norm"] = work["merchant"].str.lower().str.strip()

    work["merchant_count"] = work.groupby("merchant_norm")["tx_id"].transform("count")
    work["merchant_occ_idx"] = work.groupby("merchant_norm").cumcount()
    work["cat_count"] = work.groupby("category")["tx_id"].transform("count")
    work["cat_p75"] = work.groupby("category")["amount"].transform(lambda s: float(s.quantile(0.75)))
    work["cat_p90"] = work.groupby("category")["amount"].transform(lambda s: float(s.quantile(0.90)))

    min_date = work["date"].min()
    after_baseline = (work["date"] > (min_date + pd.Timedelta(days=14))) | (work.index >= 10)
    eligible_cat = work["cat_count"] >= 4

    first_seen_high = (
        eligible_cat
        & (work["merchant_occ_idx"] == 0)
        & (after_baseline | (work["merchant_count"] == 1))
        & (work["amount"] > work["cat_p75"])
    )
    rare_high = (
        eligible_cat
        & (work["merchant_count"] <= max(1, rare_vendor_max_count))
        & (work["amount"] > work["cat_p90"])
        & (work["amount"] > work["cat_p75"])
    )

    flagged = work.loc[first_seen_high | rare_high].copy()
    flagged["is_first"] = first_seen_high.loc[flagged.index]
    flagged["is_rare"] = rare_high.loc[flagged.index]

    for row in flagged.itertuples(index=False):
        ratio = row.amount / max(row.cat_p75, 1.0)
        if row.is_first and row.is_rare:
            reason = (
                f"Unusual vendor: first-time & rare merchant '{row.merchant}' "
                f"({row.amount:.2f}) exceeds {row.category} 90th percentile ({row.cat_p90:.2f})."
            )
            severity = 4 if ratio >= 1.5 else 3
        elif row.is_first:
            reason = (
                f"Unusual vendor: first-seen merchant '{row.merchant}' "
                f"({row.amount:.2f}) exceeds {row.category} 75th percentile ({row.cat_p75:.2f})."
            )
            severity = 3 if ratio < 1.8 else 4
        else:
            reason = (
                f"Unusual vendor: rare merchant '{row.merchant}' ({row.merchant_count} txn(s)) "
                f"with high spend ({row.amount:.2f} vs {row.category} p90 {row.cat_p90:.2f})."
            )
            severity = 3
        score = min(1.0, 0.60 + 0.15 * min(ratio - 1.0, 2.5))
        _add_candidate(
            store, row.tx_id, meta_by_id[row.tx_id], "unusual_vendor", reason, severity, score
        )


def _detect_spending_spikes(
    df: pd.DataFrame,
    meta_by_id: dict[str, dict[str, Any]],
    store: dict[str, dict[str, Any]],
    spike_threshold_pct: float,
    spike_min_abs_change: float,
) -> list[SpikeSummary]:
    """Flag month-over-month category spend spikes above relative and absolute thresholds."""
    if df.empty:
        return []

    work = df[["tx_id", "date", "category", "amount"]].copy()
    work["year_month"] = work["date"].dt.to_period("M")

    monthly_cat = (
        work.groupby(["category", "year_month"], as_index=False)["amount"]
        .sum()
        .sort_values(["category", "year_month"], kind="mergesort")
    )
    monthly_cat["ym_ord"] = monthly_cat["year_month"].astype("int64")
    monthly_cat["prev_amount"] = monthly_cat.groupby("category")["amount"].shift(1)
    monthly_cat["prev_ord"] = monthly_cat.groupby("category")["ym_ord"].shift(1)
    monthly_cat["consecutive"] = (monthly_cat["ym_ord"] - monthly_cat["prev_ord"]) == 1
    monthly_cat["abs_change"] = monthly_cat["amount"] - monthly_cat["prev_amount"]
    monthly_cat["pct_change"] = np.where(
        monthly_cat["prev_amount"] > 0,
        (monthly_cat["abs_change"] / monthly_cat["prev_amount"]) * 100.0,
        np.nan,
    )

    spike_rows = monthly_cat.loc[
        monthly_cat["consecutive"]
        & (monthly_cat["prev_amount"] > 0)
        & (monthly_cat["pct_change"] > spike_threshold_pct)
        & (monthly_cat["abs_change"] >= spike_min_abs_change)
    ]

    cat_p75_map = work.groupby("category")["amount"].quantile(0.75).to_dict()
    summaries: list[SpikeSummary] = []

    for srow in spike_rows.itertuples(index=False):
        month_str = str(srow.year_month)
        summaries.append(
            SpikeSummary(
                month=month_str,
                category=srow.category,
                previous_spend=round(float(srow.prev_amount), 2),
                current_spend=round(float(srow.amount), 2),
                abs_change=round(float(srow.abs_change), 2),
                pct_change=round(float(srow.pct_change), 1),
            )
        )

        grp_tx = work.loc[
            (work["category"] == srow.category) & (work["year_month"] == srow.year_month)
        ].sort_values("amount", ascending=False)

        if grp_tx.empty:
            continue

        cat_p75 = float(cat_p75_map.get(srow.category, 0.0))
        top_amount = float(grp_tx.iloc[0]["amount"])
        drivers = grp_tx.loc[grp_tx["amount"] >= max(cat_p75, top_amount * 0.6)].head(2)
        if drivers.empty:
            drivers = grp_tx.head(1)

        severity = 4 if srow.pct_change >= 100.0 else 3
        score = min(1.0, 0.65 + min(float(srow.pct_change) / 300.0, 0.35))
        reason = (
            f"Spending spike: {srow.category} spend in {month_str} rose "
            f"+{srow.pct_change:.1f}% MoM ({srow.amount:,.2f} vs {srow.prev_amount:,.2f})."
        )
        for drow in drivers.itertuples(index=False):
            _add_candidate(
                store, drow.tx_id, meta_by_id[drow.tx_id], "spending_spike", reason, severity, score
            )

    return summaries


def _detect_statistical_outliers(
    df: pd.DataFrame,
    meta_by_id: dict[str, dict[str, Any]],
    store: dict[str, dict[str, Any]],
    z_threshold: float,
    if_contamination: float,
    warnings: list[str],
) -> None:
    """Run per-category MAD robust z-score and IsolationForest multivariate outlier detection."""
    if df.empty:
        return

    # 1) Robust z-score (median / MAD) per category with >= 5 rows
    cat_counts = df.groupby("category")["amount"].transform("count")
    cat_medians = df.groupby("category")["amount"].transform("median")
    abs_dev = (df["amount"] - cat_medians).abs()
    cat_mad = abs_dev.groupby(df["category"]).transform("median")
    cat_mean_ad = abs_dev.groupby(df["category"]).transform("mean")

    robust_scale = np.where(
        cat_mad > 0,
        cat_mad / 0.6745,
        np.where(cat_mean_ad > 0, cat_mean_ad * 1.253314, np.nan),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z_scores = np.where(
            (cat_counts >= 5) & np.isfinite(robust_scale) & (robust_scale > 0),
            (df["amount"] - cat_medians) / robust_scale,
            0.0,
        )

    z_mask = (cat_counts >= 5) & (np.abs(z_scores) > z_threshold)
    for idx in np.flatnonzero(z_mask):
        row = df.iloc[idx]
        z_val = float(z_scores[idx])
        abs_z = abs(z_val)
        severity = 5 if abs_z >= 7.0 else (4 if abs_z >= 4.5 else 3)
        score = min(1.0, 0.65 + min((abs_z - z_threshold) / 10.0, 0.35))
        med = float(cat_medians.iloc[idx])
        reason = (
            f"Statistical outlier: robust z-score {z_val:+.2f} in {row['category']} "
            f"(amount {row['amount']:.2f} vs category median {med:.2f})."
        )
        _add_candidate(
            store, row["tx_id"], meta_by_id[row["tx_id"]], "statistical_zscore", reason, severity, score
        )

    # 2) IsolationForest on engineered features when >= 30 rows
    if len(df) < 30:
        warnings.append(
            f"Dataset has {len(df)} rows (< 30); IsolationForest multivariate detection was skipped."
        )
        return

    log_amount = np.log1p(df["amount"].clip(lower=0.0).to_numpy(dtype=float))
    safe_med = cat_medians.replace(0.0, 1.0).to_numpy(dtype=float)
    cat_rel_amount = df["amount"].to_numpy(dtype=float) / safe_med
    day_of_month = df["date"].dt.day.to_numpy(dtype=float)

    features = np.column_stack([log_amount, cat_rel_amount, day_of_month])
    scaled = StandardScaler().fit_transform(features)

    contamination = float(max(0.005, min(0.25, if_contamination)))
    iso = IsolationForest(random_state=42, contamination=contamination, n_estimators=150)
    preds = iso.fit_predict(scaled)
    raw_scores = -iso.decision_function(scaled)  # higher = more anomalous

    outlier_indices = np.flatnonzero(preds == -1)
    if len(outlier_indices) == 0:
        return

    min_s = float(raw_scores[outlier_indices].min())
    max_s = float(raw_scores[outlier_indices].max())
    span = max(max_s - min_s, 1e-9)

    for idx in outlier_indices:
        row = df.iloc[idx]
        rel_norm = float((raw_scores[idx] - min_s) / span)
        score = min(1.0, 0.60 + 0.38 * rel_norm)
        severity = 5 if rel_norm >= 0.85 else (4 if rel_norm >= 0.45 else 3)
        rel_mult = float(cat_rel_amount[idx])
        reason = (
            f"ML outlier (IsolationForest): unusual combination of amount ({row['amount']:.2f}, "
            f"{rel_mult:.1f}x {row['category']} median) and timing (day {int(day_of_month[idx])})."
        )
        _add_candidate(
            store, row["tx_id"], meta_by_id[row["tx_id"]], "isolation_forest", reason, severity, score
        )


def detect_anomalies(df: pd.DataFrame, settings: AppSettings) -> DetectionResult:
    """Run all anomaly detectors and return deduplicated, severity-ranked flags.

    Args:
        df: Cleaned expense DataFrame from `validate_csv`.
        settings: Thresholds and configuration parameters.

    Returns:
        DetectionResult containing merged AnomalyFlag items, counts, and spike summaries.
    """
    counts_by_type = {k: 0 for k in ANOMALY_TYPE_LABELS}
    if df.empty:
        return DetectionResult(
            flags=[],
            flags_by_tx={},
            counts_by_type=counts_by_type,
            spike_summaries=[],
            warnings=["No expense rows available for anomaly detection."],
        )

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    meta_by_id: dict[str, dict[str, Any]] = {
        row.tx_id: {
            "date": row.date.strftime("%Y-%m-%d"),
            "merchant": row.merchant,
            "category": row.category,
            "amount": float(row.amount),
        }
        for row in work[["tx_id", "date", "merchant", "category", "amount"]].itertuples(index=False)
    }

    store: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    _detect_duplicates(work, meta_by_id, store, settings.duplicate_window_days)
    _detect_unusual_vendors(work, meta_by_id, store, settings.rare_vendor_max_count)
    spike_summaries = _detect_spending_spikes(
        work,
        meta_by_id,
        store,
        settings.spike_threshold_pct,
        settings.spike_min_abs_change,
    )
    _detect_statistical_outliers(
        work,
        meta_by_id,
        store,
        settings.z_threshold,
        settings.if_contamination,
        warnings,
    )

    flags: list[AnomalyFlag] = []
    for item in store.values():
        for atype in item["anomaly_types"]:
            if atype in counts_by_type:
                counts_by_type[atype] += 1
        flags.append(
            AnomalyFlag(
                tx_id=item["tx_id"],
                date=item["date"],
                merchant=item["merchant"],
                category=item["category"],
                amount=round(item["amount"], 2),
                anomaly_types=item["anomaly_types"],
                reason=" | ".join(item["reasons"]),
                severity=item["severity"],
                score=round(item["score"], 3),
            )
        )

    flags.sort(key=lambda f: (-f.severity, -f.score, f.date), reverse=False)
    flags_by_tx = {f.tx_id: f for f in flags}

    return DetectionResult(
        flags=flags,
        flags_by_tx=flags_by_tx,
        counts_by_type=counts_by_type,
        spike_summaries=spike_summaries,
        warnings=warnings,
    )
