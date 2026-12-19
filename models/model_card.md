# Model Card: Credora Finance Loan Default PD Model (CRDA-RISK-2024)

## 1. Model Details & Intended Use
- **Champion Model:** `logistic_regression` (calibrated via `sigmoid`)
- **Intended Use:** Internal decision-support tool to estimate Probability of Default (PD), assign 0–100 risk scores, and prioritize underwriting review (`Under Review` queue) and early-warning collections.
- **Out-of-Scope / Non-Goals:** Not for automated credit denials, automated pricing, or live bureau API scoring. Human underwriters retain final decision authority.
- **Data Fingerprint (SHA-256 prefix):** `f5f11e6429a507ab`

## 2. Training & Evaluation Data
- **Modelling Grain:** Loan application (`3,403` disbursed loans with observed outcomes; `797` defaults = `23.4%` base rate).
- **Split Strategy (ADR-003):** Customer-grouped 80/20 hold-out (`StratifiedGroupKFold` on `customer_id`, seed `42`). Zero customer overlap between train (`2721` rows, `1839` customers) and hold-out (`682` rows, `470` customers).
- **Transaction Ablation (ADR-004):** CV ROC-AUC with transactions = `0.7239`, without transactions = `0.7284` (lift = `-0.0045`). Transaction features retained in champion: `False`.

## 3. Cross-Validation Comparison (5-Fold StratifiedGroupKFold on Train)
| Model | ROC-AUC (mean +/- std) | PR-AUC | Brier Score | Recall@0.30 | Precision@0.30 |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.7381 +/- 0.0095 | 0.4430 | 0.1582 | 0.5259 | 0.4436 |
| `decision_tree` | 0.6905 +/- 0.0167 | 0.3826 | 0.1702 | 0.5006 | 0.3931 |
| `random_forest` | 0.7284 +/- 0.0219 | 0.4412 | 0.1591 | 0.5118 | 0.4204 |
| `xgboost` | 0.7323 +/- 0.0138 | 0.4310 | 0.1587 | 0.5416 | 0.4263 |

## 4. Hold-Out Performance (Touched Once)
| Metric | Value (Cost Threshold = 0.17) | 95% Bootstrap CI | Value @ 0.30 Threshold |
|---|---:|---|---:|
| **ROC-AUC** | **0.7090** | [0.6696, 0.7515] | 0.7090 |
| **PR-AUC** | **0.3998** | [0.3375, 0.4806] | 0.3998 |
| **Brier Score** | **0.1639** | [0.1468, 0.1816] | 0.1639 |
| **Recall (Defaulters)** | **0.8000** | [0.7404, 0.8558] | 0.5000 |
| **Precision** | **0.3249** | [0.2779, 0.3744] | 0.4211 |
| **F1 Score** | **0.4621** | — | 0.4571 |

**Honest Assessment vs. PRD Targets (D11):**
The PRD's aspirational target of ROC-AUC >= 0.80 is not attainable on this dataset without target leakage; our leak-free grouped hold-out ROC-AUC is **0.7090**, beating the 0.68–0.70 default baseline cleanly. Using the explicit cost matrix (`FN=5.0`, `FP=1.0`), threshold **0.17** achieves **80.0% recall** at **32.5% precision**.

### Threshold Sensitivity Curve (Training OOF)
| Threshold | Precision | Recall | F1 | Expected Cost / Loan |
|---:|---:|---:|---:|---:|
| 0.05 | 0.2471 | 0.9843 | 0.3951 | 0.7203 |
| 0.10 | 0.2856 | 0.9419 | 0.4383 | 0.6196 |
| 0.15 | 0.3248 | 0.8399 | 0.4685 | 0.5961 |
| 0.20 | 0.3665 | 0.7237 | 0.4865 | 0.6163 |
| 0.25 | 0.4087 | 0.6217 | 0.4932 | 0.6534 |
| 0.30 | 0.4425 | 0.5259 | 0.4806 | 0.7100 |
| 0.35 | 0.4726 | 0.4333 | 0.4521 | 0.7766 |
| 0.40 | 0.4988 | 0.3359 | 0.4015 | 0.8563 |
| 0.45 | 0.4969 | 0.2496 | 0.3323 | 0.9375 |
| 0.50 | 0.5226 | 0.1994 | 0.2886 | 0.9798 |
| 0.55 | 0.5663 | 0.1476 | 0.2341 | 1.0243 |
| 0.60 | 0.5690 | 0.1036 | 0.1753 | 1.0676 |
| 0.65 | 0.5185 | 0.0659 | 0.1170 | 1.1077 |
| 0.70 | 0.4894 | 0.0361 | 0.0673 | 1.1371 |

## 5. Hold-Out Risk Band Validation (ADR-006)
Cutoffs from `config.yaml`: Low (0–20), Medium (21–35), High (36–100).

| Risk Band | Hold-Out Share | Observed Default Rate | Mean Predicted PD |
|---|---:|---:|---:|
| Low Risk | 355 (52.05%) | 12.96% | 12.13% |
| Medium Risk | 184 (26.98%) | 26.09% | 26.53% |
| High Risk | 143 (20.97%) | 46.15% | 47.88% |

## 6. Top Predictive Drivers
1. `debt_to_income_ratio` (perm_imp=0.1138, model_imp=0.6300)
2. `credit_score` (perm_imp=0.0317, model_imp=0.3440)
3. `annual_income` (perm_imp=0.0194, model_imp=0.2461)
4. `applicant_monthly_income` (perm_imp=0.0193, model_imp=0.2448)
5. `num_late_payments_30d` (perm_imp=0.0134, model_imp=0.2076)
6. `employment_type` (perm_imp=0.0062, model_imp=0.5708)
7. `interest_rate` (perm_imp=0.0047, model_imp=0.2167)
8. `requested_amount` (perm_imp=0.0045, model_imp=0.1595)

## 7. Known Limitations & Governance Disclosures
- **D5 (DTI Censoring):** 23.9% of applications sit at `debt_to_income_ratio == 3.0`; mitigated with `dti_capped` indicator.
- **D6 (Bureau Look-Ahead):** Every `credit_history.as_of_date` is `2024-06-30`, after all loan application dates. Production deployment requires point-in-time bureau snapshots captured at application date.
- **D7 (Transaction Window Mismatch):** Transactions span Jan–Jun 2024 while 75.7% of applications pre-date 2024-01-01; handled via formal CV ablation (ADR-004).
- **Interest Rate Judgement Call:** `interest_rate` is included as an application-time feature, though it may reflect internal risk-based pricing.
- **Fairness & Bias:** Formal disparate-impact / fair-lending certification across `gender`, `age`, and geography is out of scope for v1 and flagged as mandatory future work before any production decisioning.
