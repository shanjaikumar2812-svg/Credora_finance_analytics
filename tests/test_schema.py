"""Tests for raw data integrity, row counts, and referential integrity (Phase 1)."""

from src.config import load_config
from src.data_load import load_raw_dataframes, validate_dataframes


def test_row_counts_and_zero_orphans():
    cfg = load_config()
    dfs = load_raw_dataframes(cfg)
    summary = validate_dataframes(dfs)

    assert summary["row_counts"]["customers"] == 5000
    assert summary["row_counts"]["credit_history"] == 5000
    assert summary["row_counts"]["loan_applications"] == 7500
    assert summary["row_counts"]["transactions"] == 40079

    assert summary["orphans"]["credit_history"] == 0
    assert summary["orphans"]["loan_applications"] == 0
    assert summary["orphans"]["transactions"] == 0
    assert len(summary["duplicate_email_rows"]) == 4  # 2 duplicate email pairs (D1)
