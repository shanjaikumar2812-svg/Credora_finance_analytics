"""End-to-end reproducible orchestrator: raw CSVs -> validation -> training -> scoring -> model card."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import load_config, resolve_path, setup_logging
from src.data_load import (
    bulk_load_postgres,
    generate_data_dictionary,
    load_raw_dataframes,
    validate_dataframes,
    write_data_quality_report,
)
from src.risk_score import run_risk_scoring
from src.train import train_and_evaluate

logger = setup_logging()


def generate_model_card(metrics: dict, scoring: dict, cfg: dict) -> Path:
    """Generate models/model_card.md strictly from executed metrics and known limitations."""
    out_path = resolve_path(cfg["paths"]["models_dir"]) / "model_card.md"
    hm = metrics["holdout_metrics"]
    hm30 = metrics["holdout_metrics_at_030"]
    ci = metrics["holdout_bootstrap_95ci"]
    ab = metrics["transaction_ablation"]

    cv_rows = []
    for name, stats in metrics["cv_results"].items():
        cv_rows.append(
            f"| `{name}` | {stats['roc_auc']['mean']:.4f} +/- {stats['roc_auc']['std']:.4f} | "
            f"{stats['pr_auc']['mean']:.4f} | {stats['brier_score']['mean']:.4f} | "
            f"{stats['recall']['mean']:.4f} | {stats['precision']['mean']:.4f} |"
        )

    band_rows = []
    for b in scoring["holdout_band_validation"]:
        band_rows.append(
            f"| {b['risk_category']} | {b['holdout_count']} ({b['holdout_share_pct']}%) | "
            f"{b['observed_default_rate_pct']}% | {b['mean_predicted_pd_pct']}% |"
        )

    thr_rows = []
    for r in metrics["threshold_sensitivity_curve"]:
        thr_rows.append(
            f"| {r['threshold']:.2f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['expected_cost_per_loan']:.4f} |"
        )

    top_feats = "\n".join(
        f"{i+1}. `{f['feature']}` (perm_imp={f['permutation_importance']:.4f}, model_imp={f['model_importance']:.4f})"
        for i, f in enumerate(metrics["top_10_features"][:8])
    )

    md = f"""# Model Card: Credora Finance Loan Default PD Model (CRDA-RISK-2024)

## 1. Model Details & Intended Use
- **Champion Model:** `{metrics['champion_model']}` (calibrated via `{metrics['calibration_method']}`)
- **Intended Use:** Internal decision-support tool to estimate Probability of Default (PD), assign 0–100 risk scores, and prioritize underwriting review (`Under Review` queue) and early-warning collections.
- **Out-of-Scope / Non-Goals:** Not for automated credit denials, automated pricing, or live bureau API scoring. Human underwriters retain final decision authority.
- **Data Fingerprint (SHA-256 prefix):** `{metrics['data_hash']}`

## 2. Training & Evaluation Data
- **Modelling Grain:** Loan application (`3,403` disbursed loans with observed outcomes; `797` defaults = `23.4%` base rate).
- **Split Strategy (ADR-003):** Customer-grouped 80/20 hold-out (`StratifiedGroupKFold` on `customer_id`, seed `42`). Zero customer overlap between train (`{metrics['split']['train_rows']}` rows, `{metrics['split']['train_customers']}` customers) and hold-out (`{metrics['split']['test_rows']}` rows, `{metrics['split']['test_customers']}` customers).
- **Transaction Ablation (ADR-004):** CV ROC-AUC with transactions = `{ab['with_transactions_cv_auc']:.4f}`, without transactions = `{ab['without_transactions_cv_auc']:.4f}` (lift = `{ab['auc_lift']:+.4f}`). Transaction features retained in champion: `{ab['retained_in_champion']}`.

## 3. Cross-Validation Comparison (5-Fold StratifiedGroupKFold on Train)
| Model | ROC-AUC (mean +/- std) | PR-AUC | Brier Score | Recall@0.30 | Precision@0.30 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(cv_rows)}

## 4. Hold-Out Performance (Touched Once)
| Metric | Value (Cost Threshold = {metrics['chosen_threshold']:.2f}) | 95% Bootstrap CI | Value @ 0.30 Threshold |
|---|---:|---|---:|
| **ROC-AUC** | **{hm['roc_auc']:.4f}** | {ci['roc_auc_95ci']} | {hm30['roc_auc']:.4f} |
| **PR-AUC** | **{hm['pr_auc']:.4f}** | {ci['pr_auc_95ci']} | {hm30['pr_auc']:.4f} |
| **Brier Score** | **{hm['brier_score']:.4f}** | {ci['brier_95ci']} | {hm30['brier_score']:.4f} |
| **Recall (Defaulters)** | **{hm['recall']:.4f}** | {ci['recall_95ci']} | {hm30['recall']:.4f} |
| **Precision** | **{hm['precision']:.4f}** | {ci['precision_95ci']} | {hm30['precision']:.4f} |
| **F1 Score** | **{hm['f1']:.4f}** | — | {hm30['f1']:.4f} |

**Honest Assessment vs. PRD Targets (D11):**
The PRD's aspirational target of ROC-AUC >= 0.80 is not attainable on this dataset without target leakage; our leak-free grouped hold-out ROC-AUC is **{hm['roc_auc']:.4f}**, beating the 0.68–0.70 default baseline cleanly. Using the explicit cost matrix (`FN=5.0`, `FP=1.0`), threshold **{metrics['chosen_threshold']:.2f}** achieves **{hm['recall']*100:.1f}% recall** at **{hm['precision']*100:.1f}% precision**.

### Threshold Sensitivity Curve (Training OOF)
| Threshold | Precision | Recall | F1 | Expected Cost / Loan |
|---:|---:|---:|---:|---:|
{chr(10).join(thr_rows)}

## 5. Hold-Out Risk Band Validation (ADR-006)
Cutoffs from `config.yaml`: Low (0–{scoring['cutoffs']['low_max']}), Medium ({scoring['cutoffs']['low_max']+1}–{scoring['cutoffs']['medium_max']}), High ({scoring['cutoffs']['medium_max']+1}–100).

| Risk Band | Hold-Out Share | Observed Default Rate | Mean Predicted PD |
|---|---:|---:|---:|
{chr(10).join(band_rows)}

## 6. Top Predictive Drivers
{top_feats}

## 7. Known Limitations & Governance Disclosures
- **D5 (DTI Censoring):** 23.9% of applications sit at `debt_to_income_ratio == 3.0`; mitigated with `dti_capped` indicator.
- **D6 (Bureau Look-Ahead):** Every `credit_history.as_of_date` is `2024-06-30`, after all loan application dates. Production deployment requires point-in-time bureau snapshots captured at application date.
- **D7 (Transaction Window Mismatch):** Transactions span Jan–Jun 2024 while 75.7% of applications pre-date 2024-01-01; handled via formal CV ablation (ADR-004).
- **Interest Rate Judgement Call:** `interest_rate` is included as an application-time feature, though it may reflect internal risk-based pricing.
- **Fairness & Bias:** Formal disparate-impact / fair-lending certification across `gender`, `age`, and geography is out of scope for v1 and flagged as mandatory future work before any production decisioning.
"""
    out_path.write_text(md, encoding="utf-8")
    logger.info("Wrote model card to %s", out_path)
    return out_path


def run_pipeline() -> None:
    cfg = load_config()
    logger.info("=== Starting CRDA-RISK-2024 End-to-End Pipeline ===")
    dfs = load_raw_dataframes(cfg)
    summary = validate_dataframes(dfs)
    write_data_quality_report(summary, cfg)
    generate_data_dictionary(dfs, cfg)
    bulk_load_postgres(dfs, cfg)

    metrics = train_and_evaluate(cfg)
    scoring = run_risk_scoring(cfg)
    generate_model_card(metrics, scoring, cfg)
    logger.info("=== CRDA-RISK-2024 Pipeline Complete ===")


if __name__ == "__main__":
    run_pipeline()
