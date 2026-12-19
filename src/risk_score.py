"""Risk scoring engine (ADR-002 & ADR-006): 0-100 calibrated score, monotonic bands, and reason codes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import get_database_url, load_config, resolve_path, setup_logging
from src.data_load import _connect_postgres, load_raw_dataframes
from src.features import build_application_features, build_customer_features, make_preprocessor
from src.train import grouped_train_test_split

logger = setup_logging()

# Human-readable directionality for reason codes (+1 means higher value -> higher risk, -1 means lower -> higher risk)
RISK_DIRECTIONS: Dict[str, Tuple[int, str]] = {
    "debt_to_income_ratio": (+1, "High debt-to-income ratio"),
    "dti_capped": (+1, "DTI at 3.0 upper cap"),
    "credit_score": (-1, "Low bureau credit score"),
    "interest_rate": (+1, "Elevated loan interest rate"),
    "num_defaults_prior": (+1, "Prior default history"),
    "credit_utilization_ratio": (+1, "High credit utilization"),
    "num_late_payments_90d": (+1, "Recent 90-day late payments"),
    "num_late_payments_30d": (+1, "Recent 30-day late payments"),
    "existing_emi": (+1, "Heavy existing EMI burden"),
    "emi_to_monthly_income": (+1, "High EMI-to-income ratio"),
    "loan_to_income": (+1, "Large loan relative to income"),
    "debt_to_limit": (+1, "High debt-to-credit-limit ratio"),
    "debt_to_annual_income": (+1, "High total debt vs. annual income"),
    "num_credit_inquiries_6m": (+1, "Frequent 6m credit inquiries"),
    "bankruptcies": (+1, "Prior bankruptcy flag"),
    "annual_income": (-1, "Lower annual income"),
    "oldest_account_age_months": (-1, "Short credit history"),
}


def pd_to_risk_score(pd_prob: np.ndarray) -> np.ndarray:
    """Convert calibrated PD [0,1] to integer risk score in [0, 100]."""
    return np.clip(np.rint(pd_prob * 100.0), 0, 100).astype(int)


def assign_risk_category(scores: np.ndarray, low_max: int, medium_max: int) -> List[str]:
    """Map 0-100 risk scores to Low Risk / Medium Risk / High Risk (ADR-006)."""
    cats = []
    for s in scores:
        if s <= low_max:
            cats.append("Low Risk")
        elif s <= medium_max:
            cats.append("Medium Risk")
        else:
            cats.append("High Risk")
    return cats


def compute_top_reason_codes(
    df: pd.DataFrame,
    medians: Dict[str, float],
    stds: Dict[str, float],
    candidate_features: List[str],
) -> pd.DataFrame:
    """Generate top-3 directional risk reason codes per row from standardized deviations."""
    score_matrix = {}
    labels = {}
    for col in candidate_features:
        if col not in df.columns or col not in RISK_DIRECTIONS:
            continue
        direction, label = RISK_DIRECTIONS[col]
        med = medians.get(col, float(df[col].median()))
        sd = stds.get(col, float(df[col].std() or 1.0))
        z = ((df[col].fillna(med) - med) / (sd if sd > 0 else 1.0)) * direction
        score_matrix[col] = z.to_numpy()
        labels[col] = label

    cols = list(score_matrix.keys())
    mat = np.column_stack([score_matrix[c] for c in cols])
    order = np.argsort(-mat, axis=1)

    r1, r2, r3 = [], [], []
    for row_idx in range(len(df)):
        idxs = order[row_idx]
        r1.append(labels[cols[idxs[0]]] if len(idxs) > 0 else "General profile")
        r2.append(labels[cols[idxs[1]]] if len(idxs) > 1 else "General profile")
        r3.append(labels[cols[idxs[2]]] if len(idxs) > 2 else "General profile")
    return pd.DataFrame({"top_reason_1": r1, "top_reason_2": r2, "top_reason_3": r3})


def train_customer_level_model(dfs: Dict[str, pd.DataFrame], cfg: dict) -> Dict[str, Any]:
    """Train calibrated customer-level model on the 2,309 disbursed customers (ADR-002)."""
    seed = int(cfg["project"]["random_state"])
    cust_df, num_cols, cat_cols = build_customer_features(dfs, include_transactions=True)
    train_sub = cust_df[cust_df["has_disbursed_loan"] == 1].copy()
    feature_cols = num_cols + cat_cols

    X = train_sub[feature_cols]
    y = train_sub["any_default"].astype(int).to_numpy()

    base_pipe = Pipeline(
        [
            ("prep", make_preprocessor(num_cols, cat_cols, scale_numeric=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=15,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cal = CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=skf)
    cal.fit(X, y)

    artifact = {
        "calibrated_model": cal,
        "feature_cols": feature_cols,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "feature_medians": {c: float(X[c].median()) for c in num_cols},
        "feature_stds": {c: float(X[c].std() or 1.0) for c in num_cols},
        "model_version": "crda-customer-rf-v1",
    }
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    joblib.dump(artifact, models_dir / "customer_model.pkl")
    return artifact


def _write_scored_to_postgres(scored_apps: pd.DataFrame, scored_cust: pd.DataFrame, cfg: dict) -> None:
    """Write scored_applications and scored_customers to PostgreSQL if DATABASE_URL is configured."""
    db_url = get_database_url(pooled=False)
    if not db_url:
        logger.info("DATABASE_URL not set; skipping Postgres write for scored tables (CSV saved).")
        return

    conn = _connect_postgres(
        db_url,
        retries=int(cfg["database"]["connect_retries"]),
        backoff=int(cfg["database"]["retry_backoff_seconds"]),
    )
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE scored_applications, scored_customers;")
            for table, df in [("scored_applications", scored_apps), ("scored_customers", scored_cust)]:
                buf = io.StringIO()
                df.to_csv(buf, index=False, na_rep="")
                buf.seek(0)
                cols = ", ".join(df.columns)
                cur.copy_expert(
                    f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')",
                    buf,
                )
                logger.info("Wrote %d rows to PostgreSQL table '%s'", len(df), table)
        conn.commit()
    finally:
        conn.close()


def run_risk_scoring(cfg: dict | None = None) -> Dict[str, Any]:
    """Score all 7,500 loan applications and all 5,000 customers, validate monotonicity."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["random_state"])
    low_max = int(cfg["risk_scoring"]["low_max"])
    medium_max = int(cfg["risk_scoring"]["medium_max"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    dfs = load_raw_dataframes(cfg)
    loan_artifact = joblib.load(models_dir / "default_model.pkl")
    cust_artifact = train_customer_level_model(dfs, cfg)

    # 1. Score ALL 7,500 loan applications (including 173 Under Review per D14)
    all_apps_feat, _, _ = build_application_features(
        dfs,
        include_transactions=loan_artifact["include_transactions"],
        training_only=False,
    )
    X_all_apps = all_apps_feat[loan_artifact["feature_cols"]]
    pd_apps = loan_artifact["calibrated_model"].predict_proba(X_all_apps)[:, 1]
    scores_apps = pd_to_risk_score(pd_apps)
    cats_apps = assign_risk_category(scores_apps, low_max=low_max, medium_max=medium_max)
    reasons_apps = compute_top_reason_codes(
        all_apps_feat,
        loan_artifact["feature_medians"],
        loan_artifact["feature_stds"],
        loan_artifact["numeric_features"],
    )

    scored_apps = pd.DataFrame(
        {
            "application_id": all_apps_feat["application_id"].values,
            "customer_id": all_apps_feat["customer_id"].values,
            "approval_status": dfs["loan_applications"]["approval_status"].values,
            "pd_calibrated": np.round(pd_apps, 4),
            "predicted_default": (pd_apps >= loan_artifact["decision_threshold"]).astype(int),
            "risk_score": scores_apps,
            "risk_category": cats_apps,
            "top_reason_1": reasons_apps["top_reason_1"].values,
            "top_reason_2": reasons_apps["top_reason_2"].values,
            "top_reason_3": reasons_apps["top_reason_3"].values,
            "model_version": loan_artifact["model_version"],
        }
    )

    # Validate monotonicity on grouped 20% hold-out disbursed loans
    disb_feat, _, _ = build_application_features(
        dfs,
        include_transactions=loan_artifact["include_transactions"],
        training_only=True,
    )
    _, holdout_df = grouped_train_test_split(disb_feat, "customer_id", "loan_default", seed=seed)
    holdout_scored = holdout_df[["application_id", "loan_default"]].merge(
        scored_apps[["application_id", "pd_calibrated", "risk_score", "risk_category"]],
        on="application_id",
        how="left",
    )

    band_order = ["Low Risk", "Medium Risk", "High Risk"]
    band_stats = []
    for b in band_order:
        sub = holdout_scored[holdout_scored["risk_category"] == b]
        band_stats.append(
            {
                "risk_category": b,
                "holdout_count": int(len(sub)),
                "holdout_share_pct": round(100.0 * len(sub) / len(holdout_scored), 2),
                "observed_default_rate_pct": round(100.0 * float(sub["loan_default"].mean()), 2) if len(sub) else 0.0,
                "mean_predicted_pd_pct": round(100.0 * float(sub["pd_calibrated"].mean()), 2) if len(sub) else 0.0,
            }
        )

    # 2. Score ALL 5,000 customers (ADR-002)
    cust_feat, _, _ = build_customer_features(dfs, include_transactions=True)
    X_all_cust = cust_feat[cust_artifact["feature_cols"]]
    pd_cust = cust_artifact["calibrated_model"].predict_proba(X_all_cust)[:, 1]
    scores_cust = pd_to_risk_score(pd_cust)
    cats_cust = assign_risk_category(scores_cust, low_max=low_max, medium_max=medium_max)
    reasons_cust = compute_top_reason_codes(
        cust_feat,
        cust_artifact["feature_medians"],
        cust_artifact["feature_stds"],
        cust_artifact["numeric_features"],
    )

    scored_cust = pd.DataFrame(
        {
            "customer_id": cust_feat["customer_id"].values,
            "pd_calibrated": np.round(pd_cust, 4),
            "risk_score": scores_cust,
            "risk_category": cats_cust,
            "has_disbursed_loan": cust_feat["has_disbursed_loan"].values,
            "top_reason_1": reasons_cust["top_reason_1"].values,
            "top_reason_2": reasons_cust["top_reason_2"].values,
            "top_reason_3": reasons_cust["top_reason_3"].values,
            "model_version": cust_artifact["model_version"],
        }
    )

    cust_dist = (
        scored_cust["risk_category"]
        .value_counts()
        .reindex(band_order, fill_value=0)
        .to_dict()
    )
    cust_high_pct = round(100.0 * cust_dist["High Risk"] / len(scored_cust), 2)

    # Save CSVs & optional Postgres write
    scored_apps.to_csv(reports_dir / "scored_applications.csv", index=False)
    scored_cust.to_csv(reports_dir / "scored_customers.csv", index=False)
    _write_scored_to_postgres(scored_apps, scored_cust, cfg)

    # Plot band validation chart
    figures_dir.mkdir(parents=True, exist_ok=True)
    bdf = pd.DataFrame(band_stats)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(bdf))
    w = 0.35
    ax.bar(x - w / 2, bdf["observed_default_rate_pct"], width=w, color="#1f4e79", label="Observed Default Rate (%)")
    ax.bar(x + w / 2, bdf["mean_predicted_pd_pct"], width=w, color="#70ad47", label="Mean Predicted PD (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bdf["risk_category"])
    ax.set_ylabel("Rate (%)")
    ax.set_title(f"Hold-Out Risk Band Validation (Cutoffs: Low<={low_max}, Med<={medium_max})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "risk_bands_validation.png", dpi=150)
    plt.close()

    scoring_summary = {
        "cutoffs": {"low_max": low_max, "medium_max": medium_max},
        "scored_applications_count": int(len(scored_apps)),
        "under_review_scored_count": int((scored_apps["approval_status"] == "Under Review").sum()),
        "scored_customers_count": int(len(scored_cust)),
        "customer_band_distribution": cust_dist,
        "customer_high_risk_pct": cust_high_pct,
        "holdout_band_validation": band_stats,
    }

    # Append risk scoring validation to metrics.json
    metrics_path = models_dir / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        m["risk_scoring"] = scoring_summary
        metrics_path.write_text(json.dumps(m, indent=2), encoding="utf-8")

    logger.info(
        "Scored %d applications and %d customers | Customer High Risk share: %.2f%%",
        len(scored_apps),
        len(scored_cust),
        cust_high_pct,
    )
    return scoring_summary


def main() -> None:
    run_risk_scoring()


if __name__ == "__main__":
    main()
