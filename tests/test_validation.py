"""Unit tests for core.validation."""

from __future__ import annotations

import pandas as pd

from core.models import MAX_FILE_BYTES, MAX_ROWS
from core.validation import validate_csv


def test_valid_csv_with_header_aliases_and_currency_symbols() -> None:
    csv_text = (
        " Txn Date , Vendor , Cat , Cost , Notes , Transaction ID \n"
        "2025-01-05,Whole Foods,Groceries,\"$1,234.50\",Weekly shop,ID-1\n"
        "2025-01-06,City Bistro,Dining,€42.75,Lunch,ID-2\n"
    ).encode("utf-8")

    res = validate_csv(csv_text, filename="expenses.csv")
    assert res.ok is True
    assert res.report.rows_kept == 2
    assert res.report.rows_dropped == 0
    assert list(res.df["tx_id"]) == ["ID-1", "ID-2"]
    assert res.df["amount"].tolist() == [1234.50, 42.75]


def test_missing_required_columns_rejected() -> None:
    csv_text = b"date,merchant,amount\n2025-01-01,Store,10.00\n"
    res = validate_csv(csv_text, filename="bad.csv")
    assert res.ok is False
    assert res.error_message is not None
    assert "category" in res.error_message.lower()


def test_non_csv_extension_and_oversize_rejected() -> None:
    res_ext = validate_csv(b"date,merchant,category,amount\n", filename="data.xlsx")
    assert res_ext.ok is False
    assert ".csv" in (res_ext.error_message or "")

    oversize = b"a" * (MAX_FILE_BYTES + 10)
    res_big = validate_csv(oversize, filename="big.csv")
    assert res_big.ok is False
    assert "5 MB" in (res_big.error_message or "")


def test_row_limit_rejected() -> None:
    df = pd.DataFrame(
        {
            "date": ["2025-01-01"] * (MAX_ROWS + 1),
            "merchant": ["M"] * (MAX_ROWS + 1),
            "category": ["C"] * (MAX_ROWS + 1),
            "amount": [10.0] * (MAX_ROWS + 1),
        }
    )
    res = validate_csv(df)
    assert res.ok is False
    assert "50,000" in (res.error_message or "")


def test_bad_dates_non_numeric_amounts_and_refunds() -> None:
    csv_text = (
        "date,merchant,category,amount\n"
        "2025-02-01,Store A,Groceries,55.00\n"
        "not-a-date,Store B,Groceries,20.00\n"
        "2025-02-03,Store C,Dining,abc\n"
        "2025-02-04,Store D,Dining,0\n"
        "2025-02-05,Store E,Shopping,-30.00\n"
        "2025-02-06,Store F,Shopping,(15.25)\n"
    ).encode("utf-8")

    res = validate_csv(csv_text, filename="mixed.csv")
    assert res.ok is True
    assert res.report.rows_kept == 1
    assert res.report.rows_dropped == 3
    assert res.report.refunds_count == 2
    assert abs(res.report.refunds_total - 45.25) < 1e-6
    assert res.report.drop_reasons["Invalid or missing date"] == 1
    assert res.report.drop_reasons["Invalid or non-numeric amount"] == 1
    assert res.report.drop_reasons["Zero amount"] == 1


def test_csv_formula_injection_stripped() -> None:
    csv_text = (
        "date,merchant,category,amount,description\n"
        "2025-03-01,=CMD(),Groceries,45.00,+SUM(1)\n"
        "2025-03-02,-Malicious,-Dining,22.00,@HYPERLINK\n"
    ).encode("utf-8")

    res = validate_csv(csv_text, filename="inject.csv")
    assert res.ok is True
    assert res.report.formula_cells_sanitized == 5
    assert not res.df["merchant"].iloc[0].startswith(("=", "+", "-", "@"))
    assert not res.df["merchant"].iloc[1].startswith(("=", "+", "-", "@"))
    assert not res.df["category"].iloc[1].startswith(("=", "+", "-", "@"))
    assert not res.df["description"].iloc[0].startswith(("=", "+", "-", "@"))
    assert not res.df["description"].iloc[1].startswith(("=", "+", "-", "@"))
