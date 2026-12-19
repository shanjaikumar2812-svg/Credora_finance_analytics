"""Tests for group-aware split (D8 / ADR-003) and persisted model artifacts."""

import json

from src.config import load_config, resolve_path
from src.data_load import load_raw_dataframes
from src.features import build_application_features
from src.train import grouped_train_test_split


def test_grouped_split_has_zero_customer_overlap():
    cfg = load_config()
    dfs = load_raw_dataframes(cfg)
    df, _, _ = build_application_features(dfs, include_transactions=False, training_only=True)
    train_df, test_df = grouped_train_test_split(df, "customer_id", "loan_default", seed=42)
    assert set(train_df["customer_id"]).isdisjoint(set(test_df["customer_id"]))
    assert len(train_df) + len(test_df) == 3403


def test_metrics_json_exists_and_beats_baseline():
    cfg = load_config()
    metrics_path = resolve_path(cfg["paths"]["models_dir"]) / "metrics.json"
    assert metrics_path.exists()
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert m["split"]["overlap_customers"] == 0
    assert m["holdout_metrics"]["roc_auc"] >= 0.70
