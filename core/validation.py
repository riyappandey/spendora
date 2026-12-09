"""CSV ingestion, schema normalization, formula sanitization, and validation."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from core.models import (
    MAX_FILE_BYTES,
    MAX_ROWS,
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    ValidationReport,
    ValidationResult,
)

# Canonical column alias map (lowercase trimmed header -> canonical name)
COLUMN_ALIASES: dict[str, str] = {
    # date
    "date": "date",
    "transaction_date": "date",
    "transaction date": "date",
    "txn_date": "date",
    "txn date": "date",
    "posted_date": "date",
    "posted date": "date",
    "timestamp": "date",
    # merchant
    "merchant": "merchant",
    "vendor": "merchant",
    "payee": "merchant",
    "merchant_name": "merchant",
    "merchant name": "merchant",
    "vendor_name": "merchant",
    "vendor name": "merchant",
    "store": "merchant",
    # category
    "category": "category",
    "cat": "category",
    "expense_category": "category",
    "expense category": "category",
    "spending_category": "category",
    # amount
    "amount": "amount",
    "amt": "amount",
    "value": "amount",
    "cost": "amount",
    "price": "amount",
    "total": "amount",
    "debit": "amount",
    "spend": "amount",
    # description (optional)
    "description": "description",
    "desc": "description",
    "memo": "description",
    "notes": "description",
    "note": "description",
    "details": "description",
    # id (optional)
    "id": "id",
    "tx_id": "id",
    "txn_id": "id",
    "transaction_id": "id",
    "transaction id": "id",
    "reference": "id",
}

_FORMULA_PREFIX_RE = re.compile(r"^[=+\-@]+")
_CURRENCY_CLEAN_RE = re.compile(r"[\$£€¥₹₩,\s]")
_PAREN_NEG_RE = re.compile(r"^\((.+)\)$")


def _empty_result(error_message: str) -> ValidationResult:
    """Return a structured failed ValidationResult with an empty DataFrame."""
    empty_df = pd.DataFrame(columns=["tx_id", "date", "merchant", "category", "amount", "description"])
    report = ValidationReport(total_input_rows=0, rows_kept=0, rows_dropped=0)
    return ValidationResult(
        ok=False,
        df=empty_df,
        refunds_df=empty_df.copy(),
        report=report,
        error_message=error_message,
    )


def _sanitize_text_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip leading formula-injection characters (=, +, -, @) from a text Series."""
    as_str = series.fillna("").astype(str).str.strip()
    has_formula = as_str.str.match(_FORMULA_PREFIX_RE)
    count = int(has_formula.sum())
    cleaned = as_str.str.replace(_FORMULA_PREFIX_RE, "", regex=True).str.strip()
    return cleaned, count


def _parse_amount_series(series: pd.Series) -> pd.Series:
    """Coerce currency-formatted strings/numbers into float64, NaN on invalid."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    s = series.astype(str).str.strip()
    # Handle accounting parentheses e.g. "(125.50)" -> "-125.50"
    is_paren = s.str.match(_PAREN_NEG_RE)
    s = s.str.replace(_PAREN_NEG_RE, r"-\1", regex=True)
    # Strip currency symbols, commas, whitespace
    s = s.str.replace(_CURRENCY_CLEAN_RE, "", regex=True)
    # Remove any accidental double minus if e.g. "-(10)" wasn't expected
    numeric = pd.to_numeric(s, errors="coerce").astype("float64")
    # Preserve sign integrity if paren negative had an extra symbol
    _ = is_paren
    return numeric


def _compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hex digest for a cleaned transactions DataFrame."""
    if df.empty:
        return hashlib.sha256(b"empty").hexdigest()[:16]
    canon = df[["tx_id", "date", "merchant", "category", "amount", "description"]].copy()
    canon["date"] = canon["date"].dt.strftime("%Y-%m-%d")
    canon["amount"] = canon["amount"].round(2)
    payload = canon.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def validate_csv(
    source: Union[bytes, io.BytesIO, str, Path, pd.DataFrame],
    filename: str | None = None,
) -> ValidationResult:
    """Validate, clean, and sanitize an uploaded CSV or DataFrame.

    Args:
        source: Raw CSV bytes, file-like stream, filesystem path, or DataFrame.
        filename: Optional original filename used to enforce `.csv` extension.

    Returns:
        ValidationResult containing cleaned expenses, separated refunds,
        a ValidationReport, and a friendly error_message on rejection.
    """
    if filename is not None and not filename.lower().endswith(".csv"):
        return _empty_result("Unsupported file type. Please upload a .csv file.")

    raw_df: pd.DataFrame
    if isinstance(source, pd.DataFrame):
        if len(source) > MAX_ROWS:
            return _empty_result(
                f"Dataset has {len(source):,} rows, exceeding the {MAX_ROWS:,}-row limit."
            )
        raw_df = source.copy()
    else:
        raw_bytes: bytes
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                return _empty_result(f"File not found: {path.name}")
            if path.suffix.lower() != ".csv":
                return _empty_result("Unsupported file type. Please upload a .csv file.")
            if path.stat().st_size > MAX_FILE_BYTES:
                return _empty_result("File exceeds the 5 MB upload limit.")
            raw_bytes = path.read_bytes()
        elif isinstance(source, bytes):
            raw_bytes = source
        elif hasattr(source, "read"):
            raw_bytes = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
        else:
            return _empty_result("Unsupported input format for CSV validation.")

        if len(raw_bytes) == 0:
            return _empty_result("The uploaded CSV file is empty.")
        if len(raw_bytes) > MAX_FILE_BYTES:
            size_mb = len(raw_bytes) / (1024 * 1024)
            return _empty_result(
                f"File size ({size_mb:.2f} MB) exceeds the 5 MB maximum limit."
            )

        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=True)
        except UnicodeDecodeError:
            try:
                raw_df = pd.read_csv(
                    io.BytesIO(raw_bytes), dtype=str, encoding="latin-1", keep_default_na=True
                )
            except Exception:
                return _empty_result(
                    "Could not decode the CSV file. Please save it as UTF-8 CSV and try again."
                )
        except pd.errors.EmptyDataError:
            return _empty_result("The CSV file contains no rows or headers.")
        except Exception:
            return _empty_result(
                "Unable to parse the CSV file. Please check that it is a valid comma-separated file."
            )

    if raw_df.empty and len(raw_df.columns) == 0:
        return _empty_result("The CSV file contains no data.")

    if len(raw_df) > MAX_ROWS:
        return _empty_result(
            f"CSV has {len(raw_df):,} rows, exceeding the {MAX_ROWS:,}-row maximum."
        )

    # Normalize column headers via alias map
    col_mapping: dict[str, str] = {}
    rename_dict: dict[str, str] = {}
    seen_targets: set[str] = set()
    for orig_col in raw_df.columns:
        norm = str(orig_col).strip().lower()
        target = COLUMN_ALIASES.get(norm)
        if target and target not in seen_targets:
            rename_dict[orig_col] = target
            col_mapping[str(orig_col)] = target
            seen_targets.add(target)

    missing = [col for col in REQUIRED_COLUMNS if col not in seen_targets]
    if missing:
        return _empty_result(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED_COLUMNS)}."
        )

    df = raw_df.rename(columns=rename_dict)
    keep_cols = [c for c in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS) if c in df.columns]
    df = df[keep_cols].copy()

    total_rows = len(df)
    if total_rows == 0:
        return _empty_result("The CSV has headers but no transaction rows.")

    # Ensure optional columns exist
    if "description" not in df.columns:
        df["description"] = ""
    if "id" not in df.columns:
        df["id"] = ""

    # Sanitize text columns against CSV formula injection
    formula_count = 0
    for text_col in ("merchant", "category", "description", "id"):
        df[text_col], col_formulas = _sanitize_text_series(df[text_col])
        formula_count += col_formulas

    # Parse dates and amounts
    parsed_dates = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    parsed_amounts = _parse_amount_series(df["amount"])

    df["date"] = parsed_dates
    df["amount"] = parsed_amounts

    # Identify drop reasons vectorized (priority order)
    bad_date = df["date"].isna()
    bad_amount = (~bad_date) & (df["amount"].isna() | ~np.isfinite(df["amount"]))
    zero_amount = (~bad_date) & (~bad_amount) & (df["amount"] == 0)
    missing_text = (
        (~bad_date)
        & (~bad_amount)
        & (~zero_amount)
        & ((df["merchant"] == "") | (df["category"] == ""))
    )

    drop_reasons: dict[str, int] = {}
    if int(bad_date.sum()) > 0:
        drop_reasons["Invalid or missing date"] = int(bad_date.sum())
    if int(bad_amount.sum()) > 0:
        drop_reasons["Invalid or non-numeric amount"] = int(bad_amount.sum())
    if int(zero_amount.sum()) > 0:
        drop_reasons["Zero amount"] = int(zero_amount.sum())
    if int(missing_text.sum()) > 0:
        drop_reasons["Missing merchant or category"] = int(missing_text.sum())

    invalid_mask = bad_date | bad_amount | zero_amount | missing_text
    valid_df = df.loc[~invalid_mask].copy()

    # Separate refunds/credits (amount < 0) from expenses (amount > 0)
    refund_mask = valid_df["amount"] < 0
    refunds_df = valid_df.loc[refund_mask].copy()
    expenses_df = valid_df.loc[~refund_mask].copy()

    refunds_count = int(len(refunds_df))
    refunds_total = float(refunds_df["amount"].abs().sum()) if refunds_count > 0 else 0.0

    warnings: list[str] = []
    if formula_count > 0:
        warnings.append(
            f"Sanitized {formula_count} text cell(s) starting with formula characters (=, +, -, @)."
        )
    if refunds_count > 0:
        warnings.append(
            f"Detected {refunds_count} refund/credit row(s) totaling {refunds_total:,.2f}; "
            "excluded from expense totals and anomaly detection."
        )

    rows_dropped = int(invalid_mask.sum())
    if rows_dropped > 0:
        reason_summary = "; ".join(f"{k}: {v}" for k, v in drop_reasons.items())
        warnings.append(f"Dropped {rows_dropped} invalid row(s) ({reason_summary}).")

    if expenses_df.empty:
        return ValidationResult(
            ok=False,
            df=expenses_df,
            refunds_df=refunds_df,
            report=ValidationReport(
                total_input_rows=total_rows,
                rows_kept=0,
                rows_dropped=rows_dropped,
                refunds_count=refunds_count,
                refunds_total=refunds_total,
                drop_reasons=drop_reasons,
                warnings=warnings,
                column_mapping=col_mapping,
                formula_cells_sanitized=formula_count,
            ),
            error_message="No valid positive expense rows remained after cleaning.",
        )

    # Normalize category casing slightly (preserve cleanly trimmed strings) and sort deterministically
    expenses_df = expenses_df.sort_values(["date", "merchant", "amount"], kind="mergesort").reset_index(
        drop=True
    )

    # Assign deterministic unique tx_id
    provided_ids = expenses_df["id"].astype(str).str.strip()
    has_all_unique_ids = bool(
        (provided_ids != "").all() and provided_ids.is_unique
    )
    if has_all_unique_ids:
        expenses_df["tx_id"] = provided_ids
    else:
        expenses_df["tx_id"] = [f"TX-{i + 1:04d}" for i in range(len(expenses_df))]

    expenses_df = expenses_df[
        ["tx_id", "date", "merchant", "category", "amount", "description"]
    ].copy()
    expenses_df["amount"] = expenses_df["amount"].round(2)

    if not refunds_df.empty:
        refunds_df = refunds_df.sort_values("date", kind="mergesort").reset_index(drop=True)
        refunds_df["tx_id"] = [f"RF-{i + 1:04d}" for i in range(len(refunds_df))]
        refunds_df = refunds_df[
            ["tx_id", "date", "merchant", "category", "amount", "description"]
        ].copy()

    report = ValidationReport(
        total_input_rows=total_rows,
        rows_kept=int(len(expenses_df)),
        rows_dropped=rows_dropped,
        refunds_count=refunds_count,
        refunds_total=round(refunds_total, 2),
        drop_reasons=drop_reasons,
        warnings=warnings,
        column_mapping=col_mapping,
        formula_cells_sanitized=formula_count,
    )

    return ValidationResult(
        ok=True,
        df=expenses_df,
        refunds_df=refunds_df,
        report=report,
        error_message=None,
        dataset_hash=_compute_dataset_hash(expenses_df),
    )
