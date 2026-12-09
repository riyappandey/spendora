"""Typed data models and configuration constants for Spendora."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

# Validation & upload constraints
MAX_FILE_BYTES: int = 5 * 1024 * 1024  # 5 MB
MAX_ROWS: int = 50_000
REQUIRED_COLUMNS: tuple[str, ...] = ("date", "merchant", "category", "amount")
OPTIONAL_COLUMNS: tuple[str, ...] = ("description", "id")

# Anomaly severity & type constants
ANOMALY_TYPE_LABELS: dict[str, str] = {
    "duplicate": "Duplicate Charge",
    "unusual_vendor": "Unusual Vendor",
    "spending_spike": "Spending Spike",
    "statistical_zscore": "Statistical Outlier (Z-Score)",
    "isolation_forest": "ML Outlier (Isolation Forest)",
}

SEVERITY_META: dict[int, dict[str, str]] = {
    5: {"label": "Critical", "icon": "🚨", "badge": "🚨 Critical"},
    4: {"label": "High risk", "icon": "⚠", "badge": "⚠ High risk"},
    3: {"label": "Elevated", "icon": "🔶", "badge": "🔶 Elevated"},
    2: {"label": "Moderate", "icon": "🔎", "badge": "🔎 Moderate"},
    1: {"label": "Low", "icon": "ℹ", "badge": "ℹ Low"},
}


@dataclass(frozen=True)
class AppSettings:
    """User-configurable application, detection, and AI settings."""

    display_name: str = "Aarav"
    currency_symbol: str = "$"
    duplicate_window_days: int = 3
    spike_threshold_pct: float = 50.0
    spike_min_abs_change: float = 200.0
    z_threshold: float = 3.5
    if_contamination: float = 0.03
    rare_vendor_max_count: int = 2
    gemini_enabled: bool = True
    top_n_anomalies_for_ai: int = 15

    def detection_key(self) -> str:
        """Stable hash of parameters affecting detection and analytics."""
        payload = {
            "duplicate_window_days": self.duplicate_window_days,
            "spike_threshold_pct": round(self.spike_threshold_pct, 4),
            "spike_min_abs_change": round(self.spike_min_abs_change, 4),
            "z_threshold": round(self.z_threshold, 4),
            "if_contamination": round(self.if_contamination, 4),
            "rare_vendor_max_count": self.rare_vendor_max_count,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class ValidationReport:
    """Summary of CSV validation, cleaning, and sanitization."""

    total_input_rows: int
    rows_kept: int
    rows_dropped: int
    refunds_count: int = 0
    refunds_total: float = 0.0
    drop_reasons: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    column_mapping: dict[str, str] = field(default_factory=dict)
    formula_cells_sanitized: int = 0


@dataclass
class ValidationResult:
    """Result returned by CSV validation and cleaning."""

    ok: bool
    df: pd.DataFrame
    refunds_df: pd.DataFrame
    report: ValidationReport
    error_message: Optional[str] = None
    dataset_hash: str = ""


@dataclass
class AnomalyFlag:
    """A single flagged transaction with merged detector evidence."""

    tx_id: str
    date: str
    merchant: str
    category: str
    amount: float
    anomaly_types: list[str]
    reason: str
    severity: int
    score: float


@dataclass
class SpikeSummary:
    """Month-over-month category spending spike summary."""

    month: str
    category: str
    previous_spend: float
    current_spend: float
    abs_change: float
    pct_change: float


@dataclass
class DetectionResult:
    """Aggregated output of all anomaly detectors."""

    flags: list[AnomalyFlag]
    flags_by_tx: dict[str, AnomalyFlag]
    counts_by_type: dict[str, int]
    spike_summaries: list[SpikeSummary]
    warnings: list[str] = field(default_factory=list)


@dataclass
class CategoryForecast:
    """Next-month forecast for an individual spending category."""

    category: str
    historical_total: float
    last_full_month: float
    predicted_spend: float
    lower_bound: float
    upper_bound: float
    method: str


@dataclass
class ForecastResult:
    """Monthly aggregation and next-month expense forecast."""

    status: str  # "ready" | "insufficient_data"
    monthly_totals: pd.DataFrame  # columns: month (str YYYY-MM), total (float), is_partial (bool)
    category_monthly: pd.DataFrame  # columns: month (str), category (str), total (float)
    predicted_total: Optional[float]
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    next_month_label: str
    method: str
    confidence: str
    partial_month_excluded: Optional[str] = None
    note: str = ""
    category_forecasts: list[CategoryForecast] = field(default_factory=list)


@dataclass
class AnomalyExplanation:
    """Structured explanation for a specific flagged transaction."""

    id: str
    explanation: str
    recommended_action: str


@dataclass
class InsightsResult:
    """Structured AI or rule-based insights output."""

    summary: str
    key_patterns: list[str]
    anomaly_explanations: list[AnomalyExplanation]
    savings_opportunities: list[str]
    forecast_commentary: str
    is_fallback: bool
    source_label: str
    error_detail: Optional[str] = None

    def explanation_map(self) -> dict[str, AnomalyExplanation]:
        """Lookup dictionary mapping transaction ID to explanation."""
        return {item.id: item for item in self.anomaly_explanations}


@dataclass
class AnalysisResult:
    """Single source-of-truth analysis bundle consumed by all UI views."""

    source_name: str
    dataset_hash: str
    settings_hash: str
    validation: ValidationResult
    detection: DetectionResult
    forecast: ForecastResult
    insights: Optional[InsightsResult] = None
    total_expenses: float = 0.0
    monthly_average: float = 0.0
    anomaly_count: int = 0
    category_breakdown: pd.DataFrame = field(default_factory=pd.DataFrame)
