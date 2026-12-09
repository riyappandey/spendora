"""Seeded generator for data/sample_transactions.csv with planted anomalies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"

# Recurring merchants and baseline spend distributions per category
CATEGORY_CONFIG: dict[str, dict] = {
    "Rent": {
        "merchants": ["Oakwood Properties"],
        "monthly_count": (1, 1),
        "amount_range": (1650.0, 1650.0),
        "fixed_day": 1,
    },
    "Utilities": {
        "merchants": ["ConEdison Electric", "Metro Water & Sewer", "FiberNet ISP"],
        "monthly_count": (3, 3),
        "amount_range": (55.0, 145.0),
    },
    "Subscriptions": {
        "merchants": ["StreamFlix", "CloudDrive Pro", "SpotTune Music", "FitClub Gym"],
        "monthly_count": (4, 4),
        "amount_range": (12.0, 48.0),
    },
    "Groceries": {
        "merchants": ["Whole Foods Market", "Trader Joe's", "FreshMart"],
        "monthly_count": (10, 12),
        "amount_range": (38.0, 135.0),
    },
    "Dining": {
        "merchants": ["Blue Bottle Coffee", "City Bistro", "Noodle House", "Green Bowl"],
        "monthly_count": (12, 15),
        "amount_range": (14.0, 68.0),
    },
    "Travel": {
        "merchants": ["Metro Transit", "Uber Rides", "Amtrak Rail"],
        "monthly_count": (5, 7),
        "amount_range": (18.0, 95.0),
    },
    "Shopping": {
        "merchants": ["Amazon Marketplace", "Target", "Uniqlo"],
        "monthly_count": (5, 7),
        "amount_range": (25.0, 140.0),
    },
    "Health": {
        "merchants": ["CVS Pharmacy", "Wellness Clinic", "Dental Care Plus"],
        "monthly_count": (2, 3),
        "amount_range": (22.0, 110.0),
    },
}


def generate_transactions(seed: int = SEED) -> pd.DataFrame:
    """Generate ~12 months (~580 rows) of realistic transactions with known planted anomalies."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    months = pd.period_range("2025-01", "2025-12", freq="M")
    for m_idx, period in enumerate(months):
        days_in_m = period.days_in_month
        # Slight upward spend drift (+1.2% per month) on variable categories for realistic forecasting
        drift = 1.0 + 0.012 * m_idx

        for category, cfg in CATEGORY_CONFIG.items():
            low_n, high_n = cfg["monthly_count"]
            n_tx = int(rng.integers(low_n, high_n + 1))
            merchants = cfg["merchants"]
            lo_amt, hi_amt = cfg["amount_range"]

            for tx_i in range(n_tx):
                if "fixed_day" in cfg:
                    day = cfg["fixed_day"]
                elif m_idx == 0 and tx_i < len(merchants):
                    # Ensure every baseline merchant is seen within month 1's early days
                    day = int(rng.integers(1, 12))
                else:
                    day = int(rng.integers(1, days_in_m + 1))

                # Keep month 12 extending to end of month so all 12 months are complete
                if m_idx == len(months) - 1 and category == "Dining" and tx_i == n_tx - 1:
                    day = days_in_m

                merchant = merchants[tx_i % len(merchants)] if tx_i < len(merchants) else str(rng.choice(merchants))
                if lo_amt == hi_amt:
                    amount = round(lo_amt, 2)
                else:
                    base = float(rng.uniform(lo_amt, hi_amt)) * drift
                    amount = round(base, 2)

                date_str = f"{period.year}-{period.month:02d}-{day:02d}"
                rows.append(
                    {
                        "date": date_str,
                        "merchant": merchant,
                        "category": category,
                        "amount": amount,
                        "description": f"{category} purchase at {merchant}",
                    }
                )

    # --- Planted Anomalies ---
    # 1. Three duplicate charges (same merchant + amount within 3-day window)
    rows.extend(
        [
            {
                "date": "2025-03-14",
                "merchant": "Blue Bottle Coffee",
                "category": "Dining",
                "amount": 18.50,
                "description": "Planted duplicate base charge",
            },
            {
                "date": "2025-03-14",
                "merchant": "Blue Bottle Coffee",
                "category": "Dining",
                "amount": 18.50,
                "description": "Planted duplicate #1 (same-day double charge)",
            },
            {
                "date": "2025-06-10",
                "merchant": "Metro Transit",
                "category": "Travel",
                "amount": 45.00,
                "description": "Planted duplicate base charge",
            },
            {
                "date": "2025-06-12",
                "merchant": "Metro Transit",
                "category": "Travel",
                "amount": 45.00,
                "description": "Planted duplicate #2 (2 days later)",
            },
            {
                "date": "2025-09-18",
                "merchant": "Whole Foods Market",
                "category": "Groceries",
                "amount": 124.80,
                "description": "Planted duplicate base charge",
            },
            {
                "date": "2025-09-19",
                "merchant": "Whole Foods Market",
                "category": "Groceries",
                "amount": 124.80,
                "description": "Planted duplicate #3 (1 day later)",
            },
        ]
    )

    # 2. Two first-time high-value vendors (> category 75th percentile)
    rows.extend(
        [
            {
                "date": "2025-10-12",
                "merchant": "Apex Luxury Jewelers",
                "category": "Shopping",
                "amount": 1250.00,
                "description": "Planted first-time high-value vendor #1",
            },
            {
                "date": "2025-11-08",
                "merchant": "Summit Alpine Resort",
                "category": "Travel",
                "amount": 1680.00,
                "description": "Planted first-time high-value vendor #2",
            },
        ]
    )

    # 3. One category spending spike: Travel in month 8 (2025-08)
    rows.extend(
        [
            {
                "date": "2025-08-06",
                "merchant": "Delta Air Lines",
                "category": "Travel",
                "amount": 980.00,
                "description": "Planted month-8 Travel spike flight",
            },
            {
                "date": "2025-08-19",
                "merchant": "Marriott Hotels",
                "category": "Travel",
                "amount": 940.00,
                "description": "Planted month-8 Travel spike hotel",
            },
        ]
    )

    # 4. Three extreme statistical outliers
    rows.extend(
        [
            {
                "date": "2025-05-20",
                "merchant": "Whole Foods Market",
                "category": "Groceries",
                "amount": 1890.00,
                "description": "Planted extreme outlier #1 (Groceries)",
            },
            {
                "date": "2025-07-19",
                "merchant": "City Bistro",
                "category": "Dining",
                "amount": 920.00,
                "description": "Planted extreme outlier #2 (Dining)",
            },
            {
                "date": "2025-12-11",
                "merchant": "ConEdison Electric",
                "category": "Utilities",
                "amount": 1150.00,
                "description": "Planted extreme outlier #3 (Utilities)",
            },
        ]
    )

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "merchant", "amount"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "id", [f"TX-{i + 1:04d}" for i in range(len(df))])
    return df


def main() -> None:
    """Write the seeded sample dataset to data/sample_transactions.csv."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_transactions()
    df.to_csv(OUTPUT_PATH, index=False)
    size_kb = OUTPUT_PATH.stat().st_size / 1024.0
    print(f"Generated {len(df)} rows at {OUTPUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
