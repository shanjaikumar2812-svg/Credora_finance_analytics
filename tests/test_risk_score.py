"""Tests for risk score bounds, monotonic hold-out bands, and customer coverage (ADR-002 & ADR-006)."""

import json
import pandas as pd

from src.config import load_config, resolve_path


def test_scored_outputs_and_monotonic_bands():
    cfg = load_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    scored_apps = pd.read_csv(reports_dir / "scored_applications.csv")
    scored_cust = pd.read_csv(reports_dir / "scored_customers.csv")

    assert len(scored_apps) == 7500
    assert scored_apps["application_id"].is_unique
    assert scored_apps["risk_score"].between(0, 100).all()

    assert len(scored_cust) == 5000
    assert scored_cust["customer_id"].is_unique
    assert scored_cust["risk_score"].between(0, 100).all()

    metrics = json.loads((models_dir / "metrics.json").read_text(encoding="utf-8"))
    bands = {b["risk_category"]: b for b in metrics["risk_scoring"]["holdout_band_validation"]}

    # Monotonic default rate across bands: Low < Medium < High
    assert bands["Low Risk"]["observed_default_rate_pct"] < bands["Medium Risk"]["observed_default_rate_pct"]
    assert bands["Medium Risk"]["observed_default_rate_pct"] < bands["High Risk"]["observed_default_rate_pct"]

    # High Risk share >= 10%
    assert bands["High Risk"]["holdout_share_pct"] >= 10.0
    assert metrics["risk_scoring"]["customer_high_risk_pct"] >= 10.0
