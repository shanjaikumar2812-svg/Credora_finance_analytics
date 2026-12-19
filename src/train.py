"""Model training, group-aware CV, transaction ablation, calibration, explainability, and persistence."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import load_config, resolve_path, setup_logging
from src.data_load import load_raw_dataframes
from src.evaluate import (
    bootstrap_ci,
    compute_binary_metrics,
    plot_eda_figures,
    plot_evaluation_figures,
    plot_feature_importance,
    select_cost_optimal_threshold,
)
from src.features import build_application_features, make_preprocessor

logger = setup_logging()

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def compute_data_hash(dfs: Dict[str, pd.DataFrame]) -> str:
    """Deterministic SHA-256 fingerprint of raw data sizes and column schemas."""
    h = hashlib.sha256()
    for name in sorted(dfs.keys()):
        df = dfs[name]
        h.update(f"{name}:{len(df)}:{','.join(df.columns)}".encode("utf-8"))
    return h.hexdigest()[:16]


def grouped_train_test_split(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic 80/20 hold-out split grouped by customer_id (ADR-003)."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, df[target_col], df[group_col]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    assert set(train_df[group_col]).isdisjoint(set(test_df[group_col])), "Customer leakage across train/test!"
    return train_df, test_df


def evaluate_cv(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluate a sklearn Pipeline with StratifiedGroupKFold and return fold stats + OOF probs."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y), dtype=float)
    fold_metrics: List[Dict[str, float]] = []

    for tr_idx, va_idx in sgkf.split(X, y, groups):
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        m = compute_binary_metrics(y[va_idx], probs, threshold=0.30)
        fold_metrics.append(m)

    summary = {}
    for k in ["roc_auc", "pr_auc", "brier_score", "accuracy", "precision", "recall", "f1"]:
        vals = [fm[k] for fm in fold_metrics]
        summary[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return summary, oof_probs


def build_candidate_models(
    num_cols: List[str],
    cat_cols: List[str],
    seed: int = 42,
) -> Dict[str, Pipeline]:
    """Return baseline and advanced candidate pipelines (LR, DT, RF, XGB/GB)."""
    candidates: Dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_numeric=True)),
                ("clf", LogisticRegression(C=0.2, max_iter=1000, random_state=seed)),
            ]
        ),
        "decision_tree": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=25, random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=8,
                        min_samples_leaf=15,
                        max_features="sqrt",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    if HAS_XGB:
        candidates["xgboost"] = Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    else:
        candidates["gradient_boosting"] = Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.8,
                        min_samples_leaf=20,
                        random_state=seed,
                    ),
                ),
            ]
        )
    return candidates


def run_explainability(
    fitted_pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: List[str],
    reports_dir: Path,
    figures_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance, impurity/coef importance, and optional SHAP summary."""
    perm = permutation_importance(
        fitted_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=seed,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "permutation_importance": perm.importances_mean,
            "permutation_std": perm.importances_std,
        }
    )

    # Extract transformed feature importances aggregated back to raw feature names
    prep = fitted_pipe.named_steps["prep"]
    clf = fitted_pipe.named_steps["clf"]
    out_names = list(prep.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(clf.coef_[0])
    else:
        raw_imp = np.zeros(len(out_names))

    # Map one-hot expanded features back to original column name
    agg_imp: Dict[str, float] = {f: 0.0 for f in feature_cols}
    for name, val in zip(out_names, raw_imp):
        matched = next((f for f in feature_cols if name == f or name.startswith(f + "_")), None)
        if matched:
            agg_imp[matched] += float(val)
    imp_df["model_importance"] = imp_df["feature"].map(agg_imp).fillna(0.0)

    # Optional SHAP TreeExplainer if installed and tree-based
    if HAS_SHAP and hasattr(clf, "feature_importances_"):
        try:
            X_trans = prep.transform(X_test)
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                sv = sv[1]
            mean_abs = np.mean(np.abs(sv), axis=0)
            shap_map: Dict[str, float] = {f: 0.0 for f in feature_cols}
            for name, val in zip(out_names, mean_abs):
                matched = next((f for f in feature_cols if name == f or name.startswith(f + "_")), None)
                if matched:
                    shap_map[matched] += float(val)
            imp_df["mean_abs_shap"] = imp_df["feature"].map(shap_map).fillna(0.0)
        except Exception as exc:
            logger.warning("SHAP computation skipped: %s", exc)

    imp_df = imp_df.sort_values("permutation_importance", ascending=False).reset_index(drop=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    imp_df.to_csv(reports_dir / "feature_importance.csv", index=False)
    plot_feature_importance(imp_df, figures_dir)
    return imp_df


def train_and_evaluate(cfg: dict | None = None) -> Dict[str, Any]:
    """Execute Phases 3-6: features, ablation, CV, calibration, hold-out, and explainability."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["random_state"])
    cv_folds = int(cfg["modeling"]["cv_folds"])
    cost_fn = float(cfg["modeling"]["cost_fn"])
    cost_fp = float(cfg["modeling"]["cost_fp"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    dfs = load_raw_dataframes(cfg)
    plot_eda_figures(dfs, figures_dir)
    data_hash = compute_data_hash(dfs)

    # ADR-004: Transaction feature ablation on training CV only
    df_with, num_w, cat_w = build_application_features(dfs, include_transactions=True, training_only=True)
    df_without, num_wo, cat_wo = build_application_features(dfs, include_transactions=False, training_only=True)

    train_w, test_w = grouped_train_test_split(df_with, "customer_id", "loan_default", seed=seed)
    train_wo, test_wo = grouped_train_test_split(df_without, "customer_id", "loan_default", seed=seed)

    rf_w = build_candidate_models(num_w, cat_w, seed=seed)["random_forest"]
    rf_wo = build_candidate_models(num_wo, cat_wo, seed=seed)["random_forest"]

    ablation_with, _ = evaluate_cv(
        rf_w, train_w[num_w + cat_w], train_w["loan_default"].to_numpy(), train_w["customer_id"].to_numpy(), cv_folds, seed
    )
    ablation_without, _ = evaluate_cv(
        rf_wo, train_wo[num_wo + cat_wo], train_wo["loan_default"].to_numpy(), train_wo["customer_id"].to_numpy(), cv_folds, seed
    )
    ablation_lift = round(ablation_with["roc_auc"]["mean"] - ablation_without["roc_auc"]["mean"], 4)
    keep_txns = ablation_lift >= 0.005
    logger.info(
        "ADR-004 Transaction Ablation | With txns AUC=%.4f | Without txns AUC=%.4f | Lift=%+.4f | Keep=%s",
        ablation_with["roc_auc"]["mean"],
        ablation_without["roc_auc"]["mean"],
        ablation_lift,
        keep_txns,
    )

    if keep_txns:
        train_df, test_df, num_cols, cat_cols = train_w, test_w, num_w, cat_w
    else:
        train_df, test_df, num_cols, cat_cols = train_wo, test_wo, num_wo, cat_wo

    feature_cols = num_cols + cat_cols
    X_train = train_df[feature_cols]
    y_train = train_df["loan_default"].to_numpy()
    g_train = train_df["customer_id"].to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df["loan_default"].to_numpy()

    # Evaluate all candidate models via 5-fold StratifiedGroupKFold
    candidates = build_candidate_models(num_cols, cat_cols, seed=seed)
    cv_results: Dict[str, Any] = {}
    oof_store: Dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        summary, oof = evaluate_cv(pipe, X_train, y_train, g_train, n_splits=cv_folds, seed=seed)
        cv_results[name] = summary
        oof_store[name] = oof
        logger.info(
            "CV [%s] ROC-AUC=%.4f (+/-%.4f) | PR-AUC=%.4f | Brier=%.4f",
            name,
            summary["roc_auc"]["mean"],
            summary["roc_auc"]["std"],
            summary["pr_auc"]["mean"],
            summary["brier_score"]["mean"],
        )

    # Select champion by highest CV ROC-AUC
    champion_name = max(cv_results.keys(), key=lambda k: cv_results[k]["roc_auc"]["mean"])
    champion_pipe = build_candidate_models(num_cols, cat_cols, seed=seed)[champion_name]
    logger.info("Selected champion model on CV ROC-AUC: %s", champion_name)

    # Fit raw champion on full training set
    champion_pipe.fit(X_train, y_train)

    # Calibrate probabilities using CV on training set (ADR-005)
    cal_method = cfg["modeling"].get("calibration_method", "sigmoid")
    sgkf_cal = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cal_splits = list(sgkf_cal.split(X_train, y_train, g_train))
    calibrated_model = CalibratedClassifierCV(
        estimator=build_candidate_models(num_cols, cat_cols, seed=seed)[champion_name],
        method=cal_method,
        cv=cal_splits,
    )
    calibrated_model.fit(X_train, y_train)

    # Select cost-optimal threshold using OOF predictions on training set (never touch hold-out!)
    chosen_threshold, threshold_curve = select_cost_optimal_threshold(
        y_train, oof_store[champion_name], cost_fn=cost_fn, cost_fp=cost_fp
    )
    logger.info("Cost-optimal threshold on training OOF (FN=%.1f, FP=%.1f): %.4f", cost_fn, cost_fp, chosen_threshold)

    # Single-touch evaluation on grouped 20% hold-out
    y_prob_raw_test = champion_pipe.predict_proba(X_test)[:, 1]
    y_prob_cal_test = calibrated_model.predict_proba(X_test)[:, 1]

    holdout_metrics = compute_binary_metrics(y_test, y_prob_cal_test, threshold=chosen_threshold)
    holdout_at_030 = compute_binary_metrics(y_test, y_prob_cal_test, threshold=0.30)
    holdout_ci = bootstrap_ci(y_test, y_prob_cal_test, threshold=chosen_threshold, n_bootstrap=500, seed=seed)

    logger.info(
        "HOLD-OUT [%s calibrated] ROC-AUC=%.4f (95%% CI %s) | PR-AUC=%.4f | Brier=%.4f | Recall@%.2f=%.4f | Precision=%.4f",
        champion_name,
        holdout_metrics["roc_auc"],
        holdout_ci["roc_auc_95ci"],
        holdout_metrics["pr_auc"],
        holdout_metrics["brier_score"],
        chosen_threshold,
        holdout_metrics["recall"],
        holdout_metrics["precision"],
    )

    # Plots & explainability
    plot_evaluation_figures(
        y_test, y_prob_raw_test, y_prob_cal_test, chosen_threshold, cost_fn, cost_fp, figures_dir
    )
    imp_df = run_explainability(champion_pipe, X_test, y_test, feature_cols, reports_dir, figures_dir, seed=seed)

    # Persist model artifact bundle
    artifact = {
        "champion_name": champion_name,
        "calibrated_model": calibrated_model,
        "raw_pipeline": champion_pipe,
        "feature_cols": feature_cols,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "include_transactions": keep_txns,
        "decision_threshold": chosen_threshold,
        "feature_medians": {c: float(X_train[c].median()) for c in num_cols},
        "feature_stds": {c: float(X_train[c].std() or 1.0) for c in num_cols},
        "top_drivers": imp_df["feature"].head(12).tolist(),
        "model_version": f"crda-loan-{champion_name}-v1",
    }
    joblib.dump(artifact, models_dir / "default_model.pkl")

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_hash": data_hash,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "xgboost_installed": HAS_XGB,
            "shap_installed": HAS_SHAP,
        },
        "split": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_customers": int(train_df["customer_id"].nunique()),
            "test_customers": int(test_df["customer_id"].nunique()),
            "overlap_customers": 0,
            "train_default_rate": round(float(y_train.mean()), 4),
            "test_default_rate": round(float(y_test.mean()), 4),
        },
        "transaction_ablation": {
            "with_transactions_cv_auc": ablation_with["roc_auc"]["mean"],
            "without_transactions_cv_auc": ablation_without["roc_auc"]["mean"],
            "auc_lift": ablation_lift,
            "retained_in_champion": keep_txns,
        },
        "cv_results": cv_results,
        "champion_model": champion_name,
        "calibration_method": cal_method,
        "cost_matrix": {"cost_fn": cost_fn, "cost_fp": cost_fp},
        "chosen_threshold": chosen_threshold,
        "holdout_metrics": holdout_metrics,
        "holdout_metrics_at_030": holdout_at_030,
        "holdout_bootstrap_95ci": holdout_ci,
        "threshold_sensitivity_curve": threshold_curve,
        "top_10_features": imp_df.head(10).to_dict(orient="records"),
    }

    (models_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved model artifact to %s and metrics to %s", models_dir / "default_model.pkl", models_dir / "metrics.json")
    return metrics_payload


def main() -> None:
    train_and_evaluate()


if __name__ == "__main__":
    main()
