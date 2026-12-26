"""Deterministic, synthetic data for deployments without private CSV files."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd


class DashboardData(TypedDict):
    source: str
    customers: pd.DataFrame
    credit_history: pd.DataFrame
    loan_applications: pd.DataFrame
    scored_applications: pd.DataFrame
    scored_customers: pd.DataFrame


def _risk_category(score: int) -> str:
    if score <= 20:
        return "Low Risk"
    if score <= 35:
        return "Medium Risk"
    return "High Risk"


def _reason(score: int) -> str:
    if score >= 36:
        return "Elevated synthetic risk indicators"
    if score <= 20:
        return "Strong synthetic credit profile"
    return "Moderate synthetic risk indicators"


def load_synthetic_dashboard_data() -> DashboardData:
    """Return synthetic dashboard tables with no real customer records."""
    rng = np.random.default_rng(20261226)
    customer_count = 72
    application_count = 144
    customer_ids = [f"DEMO-C-{index:04d}" for index in range(1, customer_count + 1)]
    customer_scores = []
    for index in range(customer_count):
        if index % 3 == 0:
            score = rng.integers(5, 21)
        elif index % 3 == 1:
            score = rng.integers(22, 36)
        else:
            score = rng.integers(36, 76)
        customer_scores.append(int(score))
    credit_scores = [
        int(np.clip(850 - score * 4 + rng.normal(0, 15), 500, 850))
        for score in customer_scores
    ]

    locations = [
        ("Karnataka", "Bengaluru"),
        ("Maharashtra", "Pune"),
        ("Telangana", "Hyderabad"),
        ("Tamil Nadu", "Chennai"),
        ("Gujarat", "Ahmedabad"),
        ("Delhi", "New Delhi"),
    ]
    location_indices = rng.integers(0, len(locations), size=customer_count)
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "gender": rng.choice(["Female", "Male"], size=customer_count),
            "age": rng.integers(21, 70, size=customer_count),
            "marital_status": rng.choice(["Single", "Married"], size=customer_count),
            "education": rng.choice(
                ["Graduate", "Postgraduate", "Undergraduate"], size=customer_count
            ),
            "employment_type": rng.choice(
                ["Salaried", "Self-Employed", "Business"], size=customer_count
            ),
            "annual_income": rng.integers(300_000, 2_500_000, size=customer_count),
            "city": [locations[index][1] for index in location_indices],
            "state": [locations[index][0] for index in location_indices],
            "kyc_status": "Verified",
            "customer_since": pd.date_range("2019-01-01", periods=customer_count, freq="14D"),
        }
    )

    credit_history = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "credit_score": credit_scores,
            "credit_utilization_ratio": np.clip(
                0.12 + np.asarray(customer_scores) / 100 + rng.normal(0, 0.08, customer_count),
                0.05,
                0.95,
            ),
            "num_defaults_prior": rng.binomial(
                2, np.asarray(customer_scores) / 180, customer_count
            ),
        }
    )

    statuses = ["Approved", "Rejected", "Under Review"]
    loan_types = ["Personal", "Home", "Auto", "Education"]
    months = pd.date_range("2024-01-01", periods=24, freq="MS")
    loan_rows = []
    scored_application_rows = []
    for index in range(application_count):
        customer_index = int(rng.integers(0, customer_count))
        customer_score = customer_scores[customer_index]
        risk_score = int(np.clip(customer_score + rng.normal(0, 12), 3, 95))
        probability = risk_score / 100
        status = statuses[index % len(statuses)]
        application_id = f"DEMO-A-{index + 1:05d}"
        requested_amount = int(rng.integers(50_000, 2_000_000))
        application_date = months[int(rng.integers(0, len(months)))] + pd.Timedelta(
            days=int(rng.integers(0, 28))
        )
        loan_rows.append(
            {
                "application_id": application_id,
                "customer_id": customer_ids[customer_index],
                "application_date": application_date,
                "loan_type": loan_types[index % len(loan_types)],
                "loan_purpose": "Synthetic demo",
                "requested_amount": requested_amount,
                "loan_term_months": int(rng.choice([12, 24, 36, 60])),
                "interest_rate": round(float(rng.uniform(8.0, 18.0)), 2),
                "applicant_monthly_income": int(rng.integers(25_000, 180_000)),
                "existing_emi": int(rng.integers(0, 40_000)),
                "debt_to_income_ratio": round(float(rng.uniform(0.1, 2.8)), 2),
                "collateral_flag": bool(index % 2),
                "approval_status": status,
                "approved_amount": int(requested_amount * rng.uniform(0.7, 1.0))
                if status == "Approved"
                else 0,
                "decision_date": application_date + pd.Timedelta(days=7)
                if status != "Under Review"
                else pd.NaT,
                "disbursed_flag": status == "Approved",
                "loan_default": int(rng.random() < probability)
                if status == "Approved"
                else pd.NA,
            }
        )
        scored_application_rows.append(
            {
                "application_id": application_id,
                "customer_id": customer_ids[customer_index],
                "approval_status": status,
                "pd_calibrated": probability,
                "predicted_default": int(probability >= 0.35),
                "risk_score": risk_score,
                "risk_category": _risk_category(risk_score),
                "top_reason_1": _reason(risk_score),
                "top_reason_2": "Synthetic credit utilization",
                "top_reason_3": "Synthetic repayment history",
                "model_version": "synthetic-demo",
            }
        )

    loans = pd.DataFrame(loan_rows)
    loans["loan_default"] = pd.array(loans["loan_default"], dtype="Int64")
    disbursed_customer_ids = set(loans.loc[loans["disbursed_flag"], "customer_id"])
    scored_customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "pd_calibrated": np.asarray(customer_scores) / 100,
            "risk_score": customer_scores,
            "risk_category": [_risk_category(score) for score in customer_scores],
            "has_disbursed_loan": [
                customer_id in disbursed_customer_ids for customer_id in customer_ids
            ],
            "top_reason_1": [_reason(score) for score in customer_scores],
            "top_reason_2": "Synthetic credit utilization",
            "top_reason_3": "Synthetic repayment history",
            "model_version": "synthetic-demo",
        }
    )

    return {
        "source": "Synthetic demo data (no real customer records)",
        "customers": customers,
        "credit_history": credit_history,
        "loan_applications": loans,
        "scored_applications": pd.DataFrame(scored_application_rows),
        "scored_customers": scored_customers,
    }
