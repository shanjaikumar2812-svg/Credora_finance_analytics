# 5-Minute Demo Script & Resume Bullets (CRDA-RISK-2024)

## 5-Minute Walkthrough Script

1. **0:00–0:45 — Problem & Data Foundation:**
   Open `reports/data_quality.md` and `sql/schema.sql`. Highlight how four fragmented tables (5,000 customers, 5,000 bureau snapshots, 7,500 loan applications, 40,079 transactions; INR 441.2 Cr disbursed; 23.4% default rate) were unified with 0 orphan foreign keys, resolving duplicate-email load failures (D1) and query denominator bias (D12).
2. **0:45–1:45 — Leakage Prevention & Engineering Discipline:**
   Open `src/features.py` and `documentation/adr/ADR-003.md` / `ADR-004.md`. Explain customer-grouped `StratifiedGroupKFold` (preventing 809 multi-loan borrowers from leaking across train/test) and the formal transaction ablation study (`-0.0025` AUC lift -> post-decision transactions dropped).
3. **1:45–3:00 — Honest Model Evaluation & Calibration:**
   Open `models/model_card.md` and `reports/figures/roc_pr_curves.png`, `calibration_curve.png`, `threshold_tradeoff.png`. Present the calibrated `logistic_regression` hold-out ROC-AUC of **0.7359** (95% CI `[0.6889, 0.7778]`), Brier score **0.1539**, and cost-matrix threshold **0.19** delivering **79.0% defaulter recall** at **34.2% precision**.
4. **3:00–4:00 — Dual-Grain Risk Scoring Engine:**
   Open `reports/figures/risk_bands_validation.png`. Show how calibrated 0–100 scores with data-driven cutoffs (20 / 35) achieve strictly monotonic hold-out default rates (**10.05% Low < 32.58% Medium < 40.57% High**), scoring all 7,500 applications (including 173 `Under Review`) and all 5,000 customers.
5. **4:00–5:00 — Live Streamlit BI Dashboard & Reproducibility:**
   Run `streamlit run dashboard/app.py`. Demo the 4 global filters, KPI cards, geographic disbursed value, PII-free high-risk customer watchlist, and live `Under Review` underwriting queue. Mention `pytest -v tests/` passing all automated schema, leakage, and monotonicity checks.

---

## Resume-Ready Quantified Bullet Points

- Architected an end-to-end **Credit Risk & Loan Approval Analytics Platform** in PostgreSQL, Python, and Streamlit unifying 57,579 records across 4 relational tables (INR 441.2 Cr disbursed portfolio, 23.4% default rate) with zero orphan foreign keys.
- Engineered a leak-free ML feature pipeline with customer-grain transaction aggregation, censored DTI flagging (23.9% capped at 3.0), and automated `pytest` guards blocking post-decision and PII columns.
- Eliminated borrower data leakage across 809 multi-loan customers using customer-grouped `StratifiedGroupKFold` validation and conducted a formal CV ablation study that dropped look-ahead transaction features (`-0.0025` AUC delta).
- Trained and Platt-calibrated Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting models, achieving **0.7359 hold-out ROC-AUC** (95% CI `[0.6889, 0.7778]`) and **0.1539 Brier score**, outperforming the 0.68–0.70 baseline.
- Optimized default classification using an explicit 5:1 FN/FP credit-cost matrix, achieving **79.0% defaulter recall** at threshold `0.19` while documenting full precision-recall trade-offs in a governance Model Card.
- Designed a dual-grain 0–100 risk-scoring engine (`scored_applications` + `scored_customers`) with data-driven cutoffs achieving strictly monotonic hold-out default separation (**10.05% Low -> 32.58% Medium -> 40.57% High**) and per-record reason codes.
- Built a PII-free 8-component **Streamlit + Plotly** executive dashboard connected to PostgreSQL (with serverless retry/backoff and CSV fallback) featuring global filtering and a live underwriting queue for 173 `Under Review` applications.
- Authored 8 Architecture Decision Records (ADRs), 10 governed PostgreSQL analytical queries, and single-command orchestration (`python -m src.pipeline`) for deterministic reproduction.
