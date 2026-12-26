# Credora Finance — Credit Risk & Loan Approval Analytics Platform (CRDA-RISK-2024)

An end-to-end, reproducible credit risk decision-support platform built with **PostgreSQL**, **Python (Scikit-learn / XGBoost / SHAP)**, and **Streamlit**. Designed to unify fragmented borrower data, predict Probability of Default (PD) without data leakage, score all 7,500 loan applications and 5,000 customers on a calibrated 0–100 risk scale, and surface actionable early-warning analytics.

---

## Architecture Overview

```
Raw CSVs (4 files: 5,000 customers | 5,000 bureau | 7,500 loans | 40,079 txns)
  -> Ingestion & Validation (src/data_load.py + sql/schema.sql)
  -> PostgreSQL / Neon Serverless (PK/FK, CHECKs, indexes) [CSV fallback supported]
  -> Feature Engineering (src/features.py): customer-grain txn agg, dti_capped, zero leakage
  -> Modelling & Calibration (src/train.py): StratifiedGroupKFold on customer_id,
       transaction ablation (ADR-004), Platt calibration, cost-matrix threshold (ADR-005)
  -> Dual Risk Scoring (src/risk_score.py): scored_applications (7,500) + scored_customers (5,000)
  -> Serving Layer: 10 Governed SQL Queries (sql/analysis.sql) + 8-Component Streamlit BI Dashboard
```

---

## Verified Execution Results

| Metric | Value | 95% Bootstrap CI / Note |
|---|---|---|
| **Champion Model** | `logistic_regression` (Platt-calibrated) | Selected via 5-fold `StratifiedGroupKFold` CV (`0.7337` +/- `0.0191`) |
| **Hold-Out ROC-AUC** | **`0.7359`** | `[0.6889, 0.7778]` (beats 0.68–0.70 baseline; touched once) |
| **Hold-Out PR-AUC** | **`0.3954`** | `[0.3283, 0.4767]` (base default rate: 23.4%) |
| **Hold-Out Brier Score** | **`0.1539`** | `[0.1385, 0.1689]` |
| **Recall @ Cost Threshold (0.19)** | **`79.0%`** | Precision: `34.2%` (`cost_fn=5.0`, `cost_fp=1.0`) |
| **Transaction Ablation (ADR-004)** | `-0.0025` AUC lift | With txns `0.7197` vs. without `0.7222` -> dropped from loan model |

### Hold-Out Risk Band Monotonicity (ADR-006: Low 0–20, Medium 21–35, High 36–100)
| Risk Band | Hold-Out Share | Observed Default Rate | Mean Predicted PD |
|---|---:|---:|---:|
| **Low Risk** | 52.95% | **10.05%** | 12.59% |
| **Medium Risk** | 31.8% | **32.58%** | 26.55% |
| **High Risk** | 15.25% | **40.57%** | 48.08% |

---

## Quick Start in VS Code

1. **Unzip and open** the `credit-risk-loan-analytics/` folder in VS Code.
2. **Create a virtual environment & install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(The dependency file selects NumPy 1.x on Python versions before 3.13 and NumPy 2.x on Python 3.13+, where NumPy 1.x is unsupported.)*
3. **(Optional) Connect PostgreSQL or Neon:**
   Follow [Connect to Neon](#connect-to-neon) below. If the connection values are left blank, the pipeline and dashboard use local CSV mode.
4. **Run the complete pipeline & test suite in one command:**
   ```powershell
   python -m src.pipeline
   pytest -v tests/
   ```
   *(Or on systems with `make`: `make all`)*
5. **Launch the 8-Component BI Dashboard:**
   ```powershell
   python -m streamlit run dashboard/app.py
   ```
   *(Run this command from the project root. The dashboard also adds the project root to Python's import path so `src` remains importable when Streamlit starts it.)*

### Connect to Neon

1. In the [Neon Console](https://console.neon.tech/), select or create a project, then open **Connect** and choose the branch, database, and role. Copy both connection strings if available:
   - **Direct/unpooled** goes in `DATABASE_URL`; schema initialization and bulk loading use it.
   - **Pooled** (hostname includes `-pooler`) goes in `DATABASE_URL_POOLED`; the dashboard uses it and falls back to `DATABASE_URL` if it is blank.
   Keep Neon's connection string, including `?sslmode=require`, as provided.
2. In the project root, copy `.env.example` to `.env` if `.env` does not already exist. Put the direct connection string on `DATABASE_URL` and the pooled string on `DATABASE_URL_POOLED`. `.env` is git-ignored; never commit or share its credentials.
   For Streamlit Community Cloud, add `DATABASE_URL` and optionally `DATABASE_URL_POOLED` to the app's **Settings > Secrets** as TOML key/value pairs. The dashboard reads these values from `st.secrets`; do not commit them.
3. Use a new, empty Neon development database/branch for the initial setup. From the project root, initialize the tables:
   ```powershell
   python -m src.data_load --init-db
   ```
   **Warning:** `sql/schema.sql` drops and recreates the project tables. Do not run this against a database containing data you need to keep.
4. Load the CSV data, train the models, and write risk scores to Neon:
   ```powershell
   python -m src.pipeline
   ```
   This pipeline truncates and reloads the project tables before writing scores. The local CSVs include customer contact fields; only upload them if you are authorized to store that personal data in Neon. Otherwise, remove or anonymize those fields before loading.
5. Launch the dashboard as described above. Its sidebar should show `PostgreSQL` as the data source when the database connection succeeds.

### Run the dashboard with Docker

Ensure `datasets/` contains `customers.csv`, `credit_history.csv`, `loan_applications.csv`, and `transactions.csv`, and that `reports/` contains `scored_applications.csv` and `scored_customers.csv`. Build and start the dashboard from the project root:

```powershell
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501). The raw datasets and scored report files are copied into the image, so the dashboard runs in local CSV mode without a database. Stop it with `Ctrl+C`, or run `docker compose down` in another terminal.

If port `8501` is already in use, set `$env:DASHBOARD_PORT = '8502'` in PowerShell before running `docker compose up --build`, then open [http://localhost:8502](http://localhost:8502).

The raw customer dataset contains contact information. The image includes that data; keep it local and do not publish or share the image unless authorized.

### Deploy a synthetic demo to Streamlit Community Cloud

The dashboard uses deterministic synthetic demo data when the raw datasets or scored report CSVs are absent, as they are in a clean GitHub checkout. Set the app's main file to `dashboard/app.py` and deploy from `main`; no database secret is needed for this demo. The synthetic records contain no real customer data. Keep deployments using real borrower data on infrastructure you control.

---

## Known Limitations & Governance (D1–D14)
- **D1–D4 (Schema & Data Quality):** Dropped `UNIQUE` on `customers.email` (2 legitimate duplicate pairs logged in `reports/data_quality.md`); separated DDL (`sql/schema.sql`) from queries (`sql/analysis.sql`); generated `documentation/data_dictionary.md` from actual CSVs.
- **D5 (DTI Censoring):** 23.9% of applications sit at `debt_to_income_ratio == 3.0`; explicitly flagged via `dti_capped`.
- **D6 & D7 (Temporal Look-Ahead):** Bureau snapshots (`as_of_date = 2024-06-30`) post-date all applications; transactions (Jan–Jun 2024) post-date 75.7% of applications and were excluded from the loan model after failing CV ablation.
- **D11 (Honest Evaluation):** The PRD's 0.80 ROC-AUC target is unattainable without target leakage; all hold-out metrics are reported honestly with 95% bootstrap CIs.
- **D13 (PII Protection):** `datasets/` and `.env` are git-ignored; names, emails, and phone numbers are excluded from all models, SQL watchlists, and the Streamlit dashboard.
