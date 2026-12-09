# Spendora Architecture

## 1. Purpose & Design Principles
Spendora is a single integrated Streamlit application for transaction CSV validation, anomaly detection, expense forecasting, and Gemini-powered financial explanations. Every metric, chart, and insight is computed from a single pipeline (`run_analysis(df, settings) -> AnalysisResult`) stored in `st.session_state`, with zero mocked or hard-coded values in the UI.

## 2. Repository Layout
```text
.
├── app.py                          # Entry point: layout, sidebar nav, page routing, upload/demo trigger
├── views/                          # Pure presentation modules (read from AnalysisResult only)
│   ├── dashboard.py                # Greeting, 4 KPIs, trend & category charts, recent table, AI summary
│   ├── transactions.py             # Search, filter, sort, CSV export of filtered/flagged rows
│   ├── anomalies.py                # Type/severity filters, expandable cards + Gemini explanations
│   ├── forecasting.py              # History + forecast chart with confidence band & category table
│   └── settings.py                 # Profile, currency, detection thresholds, Gemini toggle, reset
├── core/                           # Pure Python business logic (no Streamlit UI coupling)
│   ├── models.py                   # Typed dataclasses: AppSettings, ValidationReport, AnomalyFlag, ForecastResult, InsightsResult, AnalysisResult
│   ├── pipeline.py                 # Single source-of-truth orchestrator: run_analysis() + @st.cache_data wrappers
│   ├── validation.py               # Schema normalization, limits, cleaning, CSV formula sanitization
│   ├── detection.py                # Duplicates, first-time/rare vendors, MoM spikes, MAD z-score + IsolationForest
│   ├── forecasting.py              # Monthly aggregation, partial-month exclusion, LinearRegression + MA blend
│   └── insights.py                 # google-genai structured JSON client, prompt-injection fence, rule-based fallback
├── ui/
│   ├── theme.py                    # Palette constants, glassmorphism CSS, focus rings, reduced-motion & responsive rules
│   └── components.py               # Reusable KPI cards, accessible badges (icon+label), tables, empty/error states
├── data/sample_transactions.csv    # Seeded demo dataset (<100 KB) with planted anomalies
├── scripts/generate_sample_data.py # Reproducible dataset generator
├── tests/                          # Pytest suite + Streamlit AppTest E2E journey tests
├── .streamlit/config.toml          # Dark theme base
├── Dockerfile / .dockerignore      # Cloud Run container (python:3.11-slim, non-root, $PORT)
├── requirements.txt                # Pinned minimal runtime & test dependencies
└── .env.example / .gitignore / README.md
```

**Structure Adjustment Note:** `views/` is used instead of `pages/` so Streamlit's auto-multipage sidebar does not duplicate `app.py`'s custom navigation and active-state highlighting. `core/pipeline.py` houses `run_analysis()` to keep each `core/` module single-purpose.

## 3. Data Flow & Security Boundaries
1. **Ingest:** Uploaded bytes (`.csv`, ≤5 MB, ≤50k rows) or demo CSV pass through `core/validation.py`, stripping leading formula characters (`= + - @`), normalizing headers/amounts/dates, separating credits/refunds, and dropping invalid rows with a structured report.
2. **Analyze:** `core/detection.py` and `core/forecasting.py` compute vectorized flags and monthly predictions from the cleaned DataFrame, cached via `@st.cache_data` keyed by dataset and settings hashes.
3. **Explain:** `core/insights.py` sends only anonymized aggregates and top anomalies inside a fenced untrusted-data block to Gemini (`GEMINI_API_KEY` from env only), validates strict JSON schema, and falls back to deterministic rule-based insights if unavailable.
