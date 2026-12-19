"""Feature engineering with strict leakage control and grain enforcement."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, setup_logging
from src.data_load import load_raw_dataframes

logger = setup_logging()

# Explicitly forbidden leakage, identifier, PII, and redundant columns
EXCLUDED_COLUMNS: List[str] = [
    "approval_status",
    "approved_amount",
    "decision_date",
    "disbursed_flag",
    "first_name",
    "last_name",
    "email",
    "phone",
    "date_of_birth",
    "credit_id",
    "as_of_date",
    "loan_purpose",
    "application_date",
    "customer_since",
    "occupation",
    "city",
    "state",
]

TXN_FEATURE_COLS: List[str] = [
    "txn_count_6m",
    "txn_inflow_6m",
    "txn_outflow_6m",
    "txn_net_cashflow_6m",
    "txn_emi_outflow_6m",
    "txn_avg_balance_6m",
    "txn_inflow_outflow_ratio",
]


def aggregate_transactions_customer_grain(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to EXACTLY ONE row per customer_id before joining."""
    tx = transactions.copy()
    tx["inflow"] = np.where(tx["transaction_type"] == "Credit", tx["amount"], 0.0)
    tx["outflow"] = np.where(tx["transaction_type"] == "Debit", tx["amount"], 0.0)
    tx["emi_outflow"] = np.where(tx["category"] == "EMI", tx["amount"], 0.0)

    agg = (
        tx.groupby("customer_id", as_index=False)
        .agg(
            txn_count_6m=("transaction_id", "count"),
            txn_inflow_6m=("inflow", "sum"),
            txn_outflow_6m=("outflow", "sum"),
            txn_emi_outflow_6m=("emi_outflow", "sum"),
            txn_avg_balance_6m=("balance_after", "mean"),
        )
    )
    agg["txn_net_cashflow_6m"] = agg["txn_inflow_6m"] - agg["txn_outflow_6m"]
    agg["txn_inflow_outflow_ratio"] = agg["txn_inflow_6m"] / (agg["txn_outflow_6m"] + 1.0)
    assert agg["customer_id"].is_unique, "Transaction aggregation must be 1 row per customer_id"
    return agg


def build_application_features(
    dfs: Dict[str, pd.DataFrame],
    include_transactions: bool = True,
    training_only: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Build application-grain modelling table with strict leakage prevention.

    Note on interest_rate: retained as a modelling feature (application-time quoted rate),
    documented in the Model Card as a judgement call due to potential risk-based pricing.
    """
    cust = dfs["customers"].copy()
    cred = dfs["credit_history"].copy()
    loans = dfs["loan_applications"].copy()
    txns = dfs["transactions"].copy()

    # Reference date for tenure calculation
    ref_date = pd.to_datetime(loans["application_date"])
    cust_since = pd.to_datetime(cust["customer_since"])
    cust["customer_since_dt"] = cust_since

    # Merge loan applications with customer and bureau snapshots (1:1 on customer_id)
    df = loans.merge(cust, on="customer_id", how="left", validate="many_to_one")
    df = df.merge(cred, on="customer_id", how="left", validate="many_to_one")

    # Engineered customer & bureau features
    df["customer_tenure_months"] = (
        (pd.to_datetime(df["application_date"]) - df["customer_since_dt"]).dt.days / 30.44
    ).clip(lower=0.0)
    df["debt_to_limit"] = df["total_outstanding_debt"] / (df["total_credit_limit"] + 1.0)
    df["dti_capped"] = (df["debt_to_income_ratio"] >= 3.0).astype(int)
    df["loan_to_income"] = df["requested_amount"] / (df["annual_income"] + 1.0)
    df["emi_to_monthly_income"] = df["existing_emi"] / (df["applicant_monthly_income"] + 1.0)

    # Aggregate transactions to customer grain BEFORE joining
    if include_transactions:
        txn_agg = aggregate_transactions_customer_grain(txns)
        df = df.merge(txn_agg, on="customer_id", how="left", validate="many_to_one")

    if training_only:
        df = df[df["loan_default"].notna()].copy()
        df["loan_default"] = df["loan_default"].astype(int)

    numeric_features = [
        "age",
        "dependents",
        "annual_income",
        "years_at_residence",
        "customer_tenure_months",
        "credit_score",
        "num_open_accounts",
        "num_credit_inquiries_6m",
        "credit_utilization_ratio",
        "num_late_payments_30d",
        "num_late_payments_90d",
        "num_defaults_prior",
        "bankruptcies",
        "total_credit_limit",
        "total_outstanding_debt",
        "oldest_account_age_months",
        "debt_to_limit",
        "requested_amount",
        "loan_term_months",
        "interest_rate",
        "applicant_monthly_income",
        "existing_emi",
        "debt_to_income_ratio",
        "dti_capped",
        "collateral_flag",
        "loan_to_income",
        "emi_to_monthly_income",
    ]
    if include_transactions:
        numeric_features.extend(TXN_FEATURE_COLS)

    categorical_features = [
        "gender",
        "marital_status",
        "education",
        "employment_type",
        "residence_type",
        "kyc_status",
        "loan_type",
    ]

    keep_cols = ["application_id", "customer_id"] + numeric_features + categorical_features
    if "loan_default" in df.columns:
        keep_cols.append("loan_default")

    result = df[keep_cols].copy()

    # Safety assertion: ensure zero leakage columns slipped into feature lists
    feature_set = set(numeric_features + categorical_features)
    leaked = feature_set.intersection(set(EXCLUDED_COLUMNS))
    assert not leaked, f"Leakage columns detected in features: {leaked}"
    assert result["application_id"].is_unique, "Duplicate application_id detected!"

    return result, numeric_features, categorical_features


def build_customer_features(
    dfs: Dict[str, pd.DataFrame],
    include_transactions: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Build customer-grain feature table for all 5,000 customers (ADR-002).

    Target `any_default` is populated only for the 2,309 customers with >=1 disbursed loan.
    """
    cust = dfs["customers"].copy()
    cred = dfs["credit_history"].copy()
    loans = dfs["loan_applications"].copy()
    txns = dfs["transactions"].copy()

    df = cust.merge(cred, on="customer_id", how="left", validate="one_to_one")
    txn_agg = aggregate_transactions_customer_grain(txns)
    if include_transactions:
        df = df.merge(txn_agg, on="customer_id", how="left", validate="one_to_one")

    as_of = pd.to_datetime(df["as_of_date"])
    df["customer_tenure_months"] = (
        (as_of - pd.to_datetime(df["customer_since"])).dt.days / 30.44
    ).clip(lower=0.0)
    df["debt_to_limit"] = df["total_outstanding_debt"] / (df["total_credit_limit"] + 1.0)
    df["debt_to_annual_income"] = df["total_outstanding_debt"] / (df["annual_income"] + 1.0)

    # Customer-level target among disbursed loans
    disbursed = loans[loans["loan_default"].notna()].copy()
    cust_target = (
        disbursed.groupby("customer_id", as_index=False)["loan_default"]
        .max()
        .rename(columns={"loan_default": "any_default"})
    )
    cust_target["has_disbursed_loan"] = 1
    df = df.merge(cust_target, on="customer_id", how="left", validate="one_to_one")
    df["has_disbursed_loan"] = df["has_disbursed_loan"].fillna(0).astype(int)

    numeric_features = [
        "age",
        "dependents",
        "annual_income",
        "years_at_residence",
        "customer_tenure_months",
        "credit_score",
        "num_open_accounts",
        "num_credit_inquiries_6m",
        "credit_utilization_ratio",
        "num_late_payments_30d",
        "num_late_payments_90d",
        "num_defaults_prior",
        "bankruptcies",
        "total_credit_limit",
        "total_outstanding_debt",
        "oldest_account_age_months",
        "debt_to_limit",
        "debt_to_annual_income",
    ]
    if include_transactions:
        numeric_features.extend(TXN_FEATURE_COLS)

    categorical_features = [
        "gender",
        "marital_status",
        "education",
        "employment_type",
        "residence_type",
        "kyc_status",
    ]

    keep_cols = (
        ["customer_id", "has_disbursed_loan", "any_default"]
        + numeric_features
        + categorical_features
    )
    result = df[keep_cols].copy()
    assert len(result) == len(cust) and result["customer_id"].is_unique
    return result, numeric_features, categorical_features


def make_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create a leak-free scikit-learn ColumnTransformer fitted only inside CV/train."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_features),
            ("cat", cat_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main() -> None:
    cfg = load_config()
    dfs = load_raw_dataframes(cfg)
    app_df, num_cols, cat_cols = build_application_features(dfs, include_transactions=True, training_only=True)
    cust_df, _, _ = build_customer_features(dfs, include_transactions=True)
    logger.info(
        "Built application training table: %s (%d numeric, %d categorical)",
        app_df.shape, len(num_cols), len(cat_cols),
    )
    logger.info("Built customer scoring table: %s", cust_df.shape)


if __name__ == "__main__":
    main()
