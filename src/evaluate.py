"""Evaluation metrics, bootstrap confidence intervals, cost thresholding, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute comprehensive classification and probability metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Compute 95% bootstrap confidence intervals for ROC-AUC, PR-AUC, Brier, and Recall."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs, pr_aucs, briers, recalls, precisions = [], [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        pr_aucs.append(average_precision_score(yt, yp))
        briers.append(brier_score_loss(yt, yp))
        pred = (yp >= threshold).astype(int)
        recalls.append(recall_score(yt, pred, zero_division=0))
        precisions.append(precision_score(yt, pred, zero_division=0))

    def ci(arr: List[float]) -> List[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "roc_auc_95ci": ci(aucs),
        "pr_auc_95ci": ci(pr_aucs),
        "brier_95ci": ci(briers),
        "recall_95ci": ci(recalls),
        "precision_95ci": ci(precisions),
    }


def select_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> Tuple[float, List[Dict[str, float]]]:
    """Select threshold minimizing expected credit cost (ADR-005) and return curve table."""
    grid = np.linspace(0.05, 0.70, 66)
    best_thr = 0.25
    best_cost = float("inf")
    curve_rows: List[Dict[str, float]] = []

    for thr in grid:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        expected_cost = (fn * cost_fn + fp * cost_fp) / len(y_true)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if expected_cost < best_cost:
            best_cost = expected_cost
            best_thr = float(thr)
        if int(round(thr * 100)) % 5 == 0:
            curve_rows.append(
                {
                    "threshold": round(float(thr), 2),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "expected_cost_per_loan": round(float(expected_cost), 4),
                }
            )
    return round(best_thr, 4), curve_rows


def plot_eda_figures(dfs: Dict[str, pd.DataFrame], figures_dir: Path) -> None:
    """Generate EDA figures: default rate by segment and DTI capping distribution (D5)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    loans = dfs["loan_applications"]
    cred = dfs["credit_history"]
    disb = loans[loans["loan_default"].notna()].merge(cred[["customer_id", "credit_score"]], on="customer_id", how="left")

    # 1. Default rate by credit score band & loan type
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bands = pd.cut(
        disb["credit_score"],
        bins=[299, 579, 649, 699, 749, 900],
        labels=["300-579", "580-649", "650-699", "700-749", "750+"],
    )
    band_rates = disb.groupby(bands, observed=False)["loan_default"].mean() * 100
    axes[0].bar(band_rates.index.astype(str), band_rates.values, color="#1f4e79")
    axes[0].set_title("Default Rate by Credit Score Band (%)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_ylim(0, 50)
    for i, v in enumerate(band_rates.values):
        axes[0].text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9)

    lt_rates = disb.groupby("loan_type")["loan_default"].mean().sort_values(ascending=False) * 100
    axes[1].bar(lt_rates.index, lt_rates.values, color="#2e75b6")
    axes[1].set_title("Default Rate by Loan Type (%)")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_ylim(0, 40)
    for i, v in enumerate(lt_rates.values):
        axes[1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_default_rates.png", dpi=150)
    plt.close()

    # 2. DTI Capping (D5)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(loans["debt_to_income_ratio"], bins=30, color="#4472c4", edgecolor="white")
    ax.axvline(3.0, color="#c00000", linestyle="--", linewidth=1.8, label="Capped at 3.0 (23.9% of rows)")
    ax.set_title("Debt-to-Income Ratio Distribution (D5 Censoring)")
    ax.set_xlabel("Debt-to-Income Ratio")
    ax.set_ylabel("Applications")
    ax.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "eda_dti_cap.png", dpi=150)
    plt.close()


def plot_evaluation_figures(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
    y_prob_cal: np.ndarray,
    chosen_threshold: float,
    cost_fn: float,
    cost_fp: float,
    figures_dir: Path,
) -> None:
    """Generate ROC/PR curves, calibration plot, and precision-recall-cost tradeoff."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y_true, y_prob_cal)
    auc_val = roc_auc_score(y_true, y_prob_cal)
    axes[0].plot(fpr, tpr, color="#1f4e79", lw=2, label=f"Calibrated Champion (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("Hold-Out ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_true, y_prob_cal)
    ap_val = average_precision_score(y_true, y_prob_cal)
    axes[1].plot(rec, prec, color="#2e75b6", lw=2, label=f"PR-AUC={ap_val:.3f}")
    axes[1].axhline(y_true.mean(), color="gray", linestyle="--", label=f"Base rate={y_true.mean():.3f}")
    axes[1].set_title("Hold-Out Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_pr_curves.png", dpi=150)
    plt.close()

    # 2. Calibration Curve
    fig, ax = plt.subplots(figsize=(6.5, 5))
    prob_true_raw, prob_pred_raw = calibration_curve(y_true, y_prob_raw, n_bins=8, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_prob_cal, n_bins=8, strategy="quantile")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(prob_pred_raw, prob_true_raw, "o-", color="#ed7d31", label="Raw Model")
    ax.plot(prob_pred_cal, prob_true_cal, "s-", color="#1f4e79", label="Calibrated Model")
    ax.set_title("Probability Calibration (Hold-Out)")
    ax.set_xlabel("Mean Predicted PD")
    ax.set_ylabel("Observed Default Fraction")
    ax.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_curve.png", dpi=150)
    plt.close()

    # 3. Threshold Tradeoff
    thrs = np.linspace(0.05, 0.65, 61)
    precs, recs, costs = [], [], []
    for t in thrs:
        yp = (y_prob_cal >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
        precs.append(precision_score(y_true, yp, zero_division=0))
        recs.append(recall_score(y_true, yp, zero_division=0))
        costs.append((fn * cost_fn + fp * cost_fp) / len(y_true))

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(thrs, recs, color="#1f4e79", lw=2, label="Recall (Defaulters)")
    ax1.plot(thrs, precs, color="#70ad47", lw=2, label="Precision")
    ax1.axvline(chosen_threshold, color="#c00000", linestyle="--", label=f"Chosen Threshold ({chosen_threshold:.2f})")
    ax1.set_xlabel("Decision Threshold")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="upper right")
    ax2 = ax1.twinx()
    ax2.plot(thrs, costs, color="#ed7d31", linestyle=":", lw=2, label="Expected Cost / Loan")
    ax2.set_ylabel("Expected Cost / Loan")
    ax1.set_title("Precision / Recall / Credit Cost vs. Decision Threshold")
    plt.tight_layout()
    plt.savefig(figures_dir / "threshold_tradeoff.png", dpi=150)
    plt.close()


def plot_feature_importance(imp_df: pd.DataFrame, figures_dir: Path, top_n: int = 15) -> None:
    """Plot top N features by permutation importance."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    top = imp_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top["feature"], top["permutation_importance"], color="#1f4e79")
    ax.set_title(f"Top {top_n} Credit Default Risk Drivers (Permutation Importance)")
    ax.set_xlabel("Mean ROC-AUC Decrease on Permutation")
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_importance.png", dpi=150)
    plt.close()
