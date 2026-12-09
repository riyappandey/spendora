# Spendora — AI-Powered Financial Intelligence

**PromptWars Challenge 2 ("Make Data Think")**

Spendora is a production-ready financial intelligence platform built with Python 3.11, Streamlit, Pandas, scikit-learn, Altair, and the Google Gemini (`google-genai`) SDK. Upload any transaction CSV (or load the included 12-month sample dataset) to validate and clean records, detect multi-layer spending anomalies, forecast next-month expenses, and generate structured plain-language explanations and recommendations.

---

## Challenge Theme Alignment: "Make Data Think"

Spendora turns raw transaction rows into actionable decisions across three pillars:
1. **Detect & Explain:** Combines deterministic rules (duplicate charges, first-time/rare high-value vendors, month-over-month category spikes) with robust MAD z-scores and Isolation Forest outlier detection, then uses Google Gemini to explain *why* each transaction matters.
2. **Predict:** Excludes incomplete partial months and blends Linear Regression with a 3-month Moving Average to project next-month total and per-category spend with residual-based confidence bounds.
3. **Act:** Surfaces prioritized risk badges, savings opportunities, recommended next steps, and filtered CSV exports of flagged records.

---

## Key Features

- **Hardened CSV Ingestion & Validation:** Normalizes common header aliases (`vendor` → `merchant`, `txn_date` → `date`, `cost` → `amount`, etc.), enforces `.csv` / 5 MB / 50,000-row limits, strips CSV formula-injection prefixes (`=`, `+`, `-`, `@`), separates refunds/credits from expenses, and reports dropped row reasons cleanly.
- **Multi-Layer Anomaly Detection:**
  - **Duplicate Charges:** Same normalized merchant + rounded amount within a configurable day window (default 3 days).
  - **Unusual Vendors:** First-seen merchants exceeding the category 75th percentile, plus rare merchants above the 90th percentile.
  - **Category Spending Spikes:** Month-over-month category spend rising above relative (`>50%`) and minimum absolute (`≥$200`) thresholds.
  - **Statistical & ML Outliers:** Per-category robust MAD z-score (`|z| > 3.5`, skipped if `<5` category rows) merged with `IsolationForest` on `[log_amount, category_relative_amount, day_of_month]` (skipped if `<30` rows).
- **Next-Month Forecasting:** Detects and excludes partial current/final months, uses a Linear Regression + 3-Month Moving Average blend for `4+` full months, Moving Average for `2–3` full months, and reports an explicit insufficient-data state below `2` full months.
- **Google Gemini Insights & Safe Fallback:** Sends only anonymized aggregates and top anomalies inside an untrusted-data fence (`<<<UNTRUSTED_FINANCIAL_SUMMARY>>>`), enforces strict JSON schema validation with 1 retry, and falls back deterministically to `"Rule-based insights (Gemini unavailable)"` when `GEMINI_API_KEY` is missing or an API call fails.
- **Dark-Violet Glassmorphism UI:** Interactive Altair charts with accessible table expanders, responsive 4→2→1 KPI grid, searchable/filterable/sortable transaction explorer, and live Settings reconfiguration.

---

## Architecture

```mermaid
flowchart LR
    U["CSV Upload / Demo Data"] --> V["core/validation.py<br/>Schema, Sanitization, Cleaning"]
    V --> P["core/pipeline.py<br/>run_analysis() + @st.cache_data"]
    P --> D["core/detection.py<br/>Duplicates, Vendors, Spikes, MAD + IsolationForest"]
    P --> F["core/forecasting.py<br/>Partial-Month Filter, LR + MA Blend"]
    D --> I["core/insights.py<br/>Anonymized Summary -> Gemini / Rule Fallback"]
    F --> I
    P --> UI["app.py + views/*<br/>Dashboard, Transactions, Anomalies, Forecasting, Settings"]
```

---

## Methodology

- **Anomaly Merging:** Every detector emits candidate flags keyed by `tx_id`. Overlapping hits are deduplicated per transaction, retaining the highest severity (`1–5`), highest normalized score (`0–1`), and combined explanation reasons.
- **Forecasting Formula:** For `N ≥ 4` complete months, Spendora computes `0.65 * LinearRegression(t=N) + 0.35 * MA3` and derives an ~80% interval (`±1.28 * residual_std`) from regression residuals. For `2 ≤ N ≤ 3`, it uses the moving average and sample standard deviation.

---

## Screenshots

> _Placeholder: Add screenshots of the Dashboard, Anomaly Detection, Forecasting, and Transactions views after capturing from your Cloud Run or local deployment._

---

## Local Setup & Run

```bash
# 1. Create and activate a Python 3.11 virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Configure environment (optional — app runs with rule-based fallback if omitted)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 4. (Optional) Regenerate seeded sample dataset (< 100 KB)
python scripts/generate_sample_data.py

# 5. Launch Spendora
streamlit run app.py
```

---

## Running Tests

Spendora includes unit tests for validation, detection, forecasting, insights (with mocked Gemini SDK), and a full Streamlit `AppTest` end-to-end journey test:

```bash
pytest -v
```

---

## Deploy to Google Cloud Run

```bash
# Set your globally-unique GCP project ID
gcloud config set project PROJECT_ID

# Enable required Google Cloud services
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# Recommended (Secret Manager): store GEMINI_API_KEY in Secret Manager as `gemini-key` first, then deploy
gcloud run deploy spendora \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_MODEL=gemini-2.5-flash \
  --set-secrets GEMINI_API_KEY=gemini-key:latest
```

**Hackathon quick-deploy alternative (env var instead of Secret Manager):**
```bash
gcloud run deploy spendora \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_MODEL=gemini-2.5-flash,GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```
*(Secret Manager is strongly preferred for production so credentials do not appear in revision metadata.)*

**Cloud Run Troubleshooting:**
- **Project ID:** GCP project IDs must be globally unique across all Google Cloud users; create a new project with a unique suffix if needed.
- **Billing:** Cloud Build, Artifact Registry, and Cloud Run require an active billing account linked to `PROJECT_ID` before `gcloud services enable` or `gcloud run deploy` will succeed.

---

## Security Notes

- **Secrets:** `GEMINI_API_KEY` is read strictly from the environment (`os.environ`). `.env` and `.streamlit/secrets.toml` are excluded via `.gitignore` and `.dockerignore`.
- **CSV Injection & XSS:** Leading `=`, `+`, `-`, `@` characters are stripped from text cells on ingest. Any dynamic text rendered in HTML templates is escaped with `html.escape()`. No `eval`/`exec` is used anywhere.
- **Data Minimization & Prompt Injection:** Full raw CSVs and raw transaction descriptions are never sent to Gemini. Only anonymized totals, category shares, and masked top anomalies wrapped inside `<<<UNTRUSTED_FINANCIAL_SUMMARY>>>` delimiters are sent.
- **Container Hardening:** `Dockerfile` uses `python:3.11-slim`, runs as non-root `appuser`, and binds strictly to `0.0.0.0:$PORT`.

---

## Accessibility Decisions

- **Contrast (WCAG AA):** Primary text (`#FFFFFF`) and muted secondary text (`#A1A1AA`) on card surfaces (`#151520`) exceed 4.5:1 contrast (`~18:1` and `~6.95:1`).
- **Color Independence:** Anomaly badges always pair an icon + explicit severity label (`🚨 Critical`, `⚠ High risk`, `🔶 Elevated`, `✅ Normal`) — never color alone.
- **Keyboard & Motion:** All interactive controls enforce `min-height: 44px`, visible `2px` lavender (`#C4B5FD`) `:focus-visible` rings, single `<h1>` per page, and `@media (prefers-reduced-motion: reduce)` disabling animations/transitions.
- **Chart Alternatives & Responsive Layout:** Every Altair visualization includes a plain-text summary caption and a `"View ... as table"` expander. KPI cards adapt `4 → 2 → 1` columns across desktop, tablet, and mobile viewports.

---

## Limitations

- Forecasting relies on univariate monthly totals and assumes historical spend patterns continue without sudden structural changes (e.g., new recurring leases).
- Very small datasets (`< 30` rows) skip Isolation Forest multivariate scoring, and categories with `< 5` rows skip robust MAD z-scores.
- When `GEMINI_API_KEY` is absent or rate-limited, insights switch to deterministic rule-based summaries clearly labeled `"Rule-based insights (Gemini unavailable)"`.
