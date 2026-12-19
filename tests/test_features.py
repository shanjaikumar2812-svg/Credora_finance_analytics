"""Tests for feature grain, transaction aggregation, and leakage prevention (Phase 3)."""

from src.config import load_config
from src.data_load import load_raw_dataframes
from src.features import (
    EXCLUDED_COLUMNS,
    aggregate_transactions_customer_grain,
    build_application_features,
    build_customer_features,
)


def test_transaction_aggregation_is_one_row_per_customer():
    cfg = load_config()
    dfs = load_raw_dataframes(cfg)
    agg = aggregate_transactions_customer_grain(dfs["transactions"])
    assert len(agg) == 5000
    assert agg["customer_id"].is_unique


def test_application_training_table_grain_and_no_leakage():
    cfg = load_config()
    dfs = load_raw_dataframes(cfg)
    app_df, num_cols, cat_cols = build_application_features(dfs, include_transactions=True, training_only=True)

    assert len(app_df) == 3403
    assert app_df["application_id"].is_unique
    assert "dti_capped" in num_cols

    feature_cols = set(num_cols + cat_cols)
    assert feature_cols.isdisjoint(set(EXCLUDED_COLUMNS))


def test_customer_feature_table_covers_all_5000():
    cfg = load_config()
    dfs = load_raw_dataframes(cfg)
    cust_df, _, _ = build_customer_features(dfs)
    assert len(cust_df) == 5000
    assert cust_df["customer_id"].is_unique
    assert int(cust_df["has_disbursed_loan"].sum()) == 2309
