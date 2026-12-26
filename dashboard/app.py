"""Credora Finance Credit Risk & Loan Approval Analytics Dashboard (Streamlit + Plotly).

Implements all 8 required BI components and 4 global filters.
Reads from PostgreSQL (DATABASE_URL_POOLED / DATABASE_URL) with automatic CSV fallback.
Strict PII Hygiene (D13): No names, emails, or phone numbers are ever loaded or displayed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_database_url, load_config, resolve_path
from src.data_load import load_raw_dataframes
from src.demo_data import DashboardData, load_synthetic_dashboard_data

st.set_page_config(
    page_title="Credora Finance | Credit Risk Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=600)
def load_dashboard_data() -> DashboardData:
    """Load non-PII tables from PostgreSQL (with retry) or fallback to local CSVs."""
    cfg = load_config()
    db_url = get_database_url(pooled=True)

    if db_url:
        from sqlalchemy import create_engine

        retries = int(cfg["database"]["connect_retries"])
        backoff = int(cfg["database"]["retry_backoff_seconds"])
        for attempt in range(1, retries + 1):
            try:
                engine = create_engine(db_url, pool_pre_ping=True)
                with engine.connect() as conn:
                    customers = pd.read_sql(
                        "SELECT customer_id, gender, age, marital_status, education, "
                        "employment_type, annual_income, city, state, kyc_status, customer_since "
                        "FROM customers",
                        conn,
                    )
                    credit = pd.read_sql("SELECT * FROM credit_history", conn)
                    loans = pd.read_sql("SELECT * FROM loan_applications", conn)
                    scored_apps = pd.read_sql("SELECT * FROM scored_applications", conn)
                    scored_cust = pd.read_sql("SELECT * FROM scored_customers", conn)
                return {
                    "source": "PostgreSQL",
                    "customers": customers,
                    "credit_history": credit,
                    "loan_applications": loans,
                    "scored_applications": scored_apps,
                    "scored_customers": scored_cust,
                }
            except Exception:
                if attempt == retries:
                    break
                time.sleep(backoff * attempt)

    data_path_keys = (
        "credit_history_csv",
        "loan_applications_csv",
        "transactions_csv",
    )
    data_paths = [
        resolve_path(cfg["paths"][key])
        for key in data_path_keys
    ]
    missing_files = [path for path in data_paths if not path.is_file()]
    customers_path = resolve_path(cfg["paths"]["customers_csv"])
    customers_raw_path = resolve_path(cfg["paths"]["customers_raw"])
    if not customers_path.is_file() and not customers_raw_path.is_file():
        missing_files.append(customers_path)

    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    scored_apps_path = reports_dir / "scored_applications.csv"
    scored_customers_path = reports_dir / "scored_customers.csv"
    missing_files.extend(
        path for path in (scored_apps_path, scored_customers_path) if not path.is_file()
    )
    if missing_files:
        if db_url:
            missing = ", ".join(path.name for path in missing_files)
            raise FileNotFoundError(
                "The configured database could not be reached and local CSV files are "
                f"missing: {missing}"
            )
        return load_synthetic_dashboard_data()

    # Fallback: local CSV mode (still drops all PII columns immediately)
    dfs = load_raw_dataframes(cfg)
    customers = dfs["customers"].drop(columns=["first_name", "last_name", "email", "phone"], errors="ignore")
    scored_apps = pd.read_csv(scored_apps_path)
    scored_cust = pd.read_csv(scored_customers_path)
    return {
        "source": "Local CSV (set DATABASE_URL in .env for PostgreSQL)",
        "customers": customers,
        "credit_history": dfs["credit_history"],
        "loan_applications": dfs["loan_applications"],
        "scored_applications": scored_apps,
        "scored_customers": scored_cust,
    }


def main() -> None:
    data = load_dashboard_data()
    customers = data["customers"]
    credit = data["credit_history"]
    loans = data["loan_applications"].copy()
    scored_apps = data["scored_applications"]
    scored_cust = data["scored_customers"]

    loans["application_date"] = pd.to_datetime(loans["application_date"])
    loans["app_month"] = loans["application_date"].dt.strftime("%Y-%m")

    # Join non-PII attributes for unified filtering
    app_view = (
        loans.merge(customers[["customer_id", "state", "city", "employment_type"]], on="customer_id", how="left")
        .merge(credit[["customer_id", "credit_score", "credit_utilization_ratio", "num_defaults_prior"]], on="customer_id", how="left")
        .merge(scored_apps[["application_id", "pd_calibrated", "risk_score", "risk_category", "top_reason_1"]], on="application_id", how="left")
    )

    cust_view = (
        customers.merge(credit, on="customer_id", how="left")
        .merge(scored_cust, on="customer_id", how="left")
    )

    # Sidebar Global Filters
    st.sidebar.title("Global Filters")
    st.sidebar.caption(f"Data Source: {data['source']}")

    loan_types = sorted(app_view["loan_type"].dropna().unique().tolist())
    sel_loan_types = st.sidebar.multiselect("Loan Type", loan_types, default=loan_types)

    states = sorted(customers["state"].dropna().unique().tolist())
    sel_states = st.sidebar.multiselect("State", states, default=states)

    risk_cats = ["Low Risk", "Medium Risk", "High Risk"]
    sel_risk = st.sidebar.multiselect("Risk Category", risk_cats, default=risk_cats)

    months = sorted(app_view["app_month"].dropna().unique().tolist())
    sel_months = st.sidebar.multiselect("Application Month", months, default=months)

    # Apply filters
    f_apps = app_view[
        app_view["loan_type"].isin(sel_loan_types)
        & app_view["state"].isin(sel_states)
        & app_view["risk_category"].isin(sel_risk)
        & app_view["app_month"].isin(sel_months)
    ].copy()

    f_cust = cust_view[
        cust_view["state"].isin(sel_states)
        & cust_view["risk_category"].isin(sel_risk)
    ].copy()

    # Header & KPI Row (Components 1 & 2 KPI Cards)
    st.title("Credora Finance | Credit Risk & Loan Approval Analytics")
    st.caption("CRDA-RISK-2024 | Advisory Decision-Support Platform | PII-Free View")

    decided = f_apps[f_apps["approval_status"].isin(["Approved", "Rejected"])]
    disbursed = f_apps[f_apps["loan_default"].notna()]
    approval_rate = (100.0 * (decided["approval_status"] == "Approved").mean()) if len(decided) else 0.0
    default_rate = (100.0 * disbursed["loan_default"].mean()) if len(disbursed) else 0.0
    disbursed_cr = f_apps["approved_amount"].sum() / 1e7
    high_risk_cust_pct = (100.0 * (f_cust["risk_category"] == "High Risk").mean()) if len(f_cust) else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Loan Approval Rate (Decided)", f"{approval_rate:.1f}%", f"{len(decided):,} decided apps")
    k2.metric("Portfolio Default Rate", f"{default_rate:.1f}%", f"{int(disbursed['loan_default'].sum()):,} / {len(disbursed):,} disbursed")
    k3.metric("Total Disbursed Value", f"INR {disbursed_cr:.1f} Cr", f"{len(f_apps):,} total apps")
    k4.metric("High-Risk Customers", f"{high_risk_cust_pct:.1f}%", f"{(f_cust['risk_category'] == 'High Risk').sum():,} customers")

    st.divider()

    # Row 1: Component 1 (Monthly Approval Rate Trend) & Component 2 (Default Rate by Loan Type)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Monthly Loan Approval Rate Trend")
        m_dec = decided.groupby("app_month").agg(
            approved=("approval_status", lambda s: (s == "Approved").sum()),
            total=("approval_status", "count"),
        ).reset_index()
        m_dec["approval_rate_pct"] = 100.0 * m_dec["approved"] / m_dec["total"]
        fig1 = px.line(
            m_dec, x="app_month", y="approval_rate_pct", markers=True,
            labels={"app_month": "Month", "approval_rate_pct": "Approval Rate (%)"},
        )
        fig1.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        st.subheader("2. Default Rate by Loan Type")
        lt_def = disbursed.groupby("loan_type").agg(
            default_rate_pct=("loan_default", lambda s: 100.0 * s.mean()),
            disbursed_loans=("loan_default", "count"),
        ).reset_index().sort_values("default_rate_pct", ascending=False)
        fig2 = px.bar(
            lt_def, x="loan_type", y="default_rate_pct", text_auto=".1f",
            hover_data=["disbursed_loans"],
            labels={"loan_type": "Loan Type", "default_rate_pct": "Default Rate (%)"},
        )
        fig2.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: Component 3 (Customer Risk Distribution Donut) & Component 4 (Credit Score Cohort/Band)
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("3. Customer Risk Distribution (scored_customers)")
        rc_counts = f_cust["risk_category"].value_counts().reindex(risk_cats, fill_value=0).reset_index()
        rc_counts.columns = ["risk_category", "customers"]
        fig3 = px.pie(
            rc_counts, names="risk_category", values="customers", hole=0.45,
            color="risk_category",
            color_discrete_map={"Low Risk": "#2e7d32", "Medium Risk": "#f9a825", "High Risk": "#c62828"},
        )
        fig3.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.subheader("4. Credit Score Distribution by Band & Cohort")
        st.caption("Note (D6): Bureau snapshot is a single point-in-time extract (2024-06-30), shown by band and application cohort.")
        fig4 = px.histogram(
            f_cust, x="credit_score", nbins=25, color="risk_category",
            color_discrete_map={"Low Risk": "#2e7d32", "Medium Risk": "#f9a825", "High Risk": "#c62828"},
            labels={"credit_score": "Credit Score (as of 2024-06-30)"},
        )
        fig4.update_layout(height=310, margin=dict(l=20, r=20, t=10, b=20))
        st.plotly_chart(fig4, use_container_width=True)

    # Row 3: Component 5 (Geographic Distribution) & Component 6 (Monthly Loan Applications)
    c5, c6 = st.columns(2)
    with c5:
        st.subheader("5. Geographic Distribution (Disbursed Value by State)")
        geo = f_apps.groupby("state").agg(
            applications=("application_id", "count"),
            disbursed_cr=("approved_amount", lambda s: s.sum() / 1e7),
        ).reset_index().sort_values("disbursed_cr", ascending=True)
        fig5 = px.bar(
            geo, x="disbursed_cr", y="state", orientation="h",
            hover_data=["applications"],
            labels={"disbursed_cr": "Disbursed Value (INR Cr)", "state": "State"},
        )
        fig5.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig5, use_container_width=True)

    with c6:
        st.subheader("6. Monthly Loan Applications Volume")
        m_vol = f_apps.groupby("app_month").size().reset_index(name="applications")
        fig6 = px.bar(
            m_vol, x="app_month", y="applications",
            labels={"app_month": "Month", "applications": "Applications"},
        )
        fig6.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig6, use_container_width=True)

    # Row 4: Component 7 (Approval vs Rejection Trends)
    st.subheader("7. Approval vs. Rejection vs. Under Review Trends")
    m_status = f_apps.groupby(["app_month", "approval_status"]).size().reset_index(name="count")
    fig7 = px.area(
        m_status, x="app_month", y="count", color="approval_status",
        color_discrete_map={"Approved": "#2e7d32", "Rejected": "#c62828", "Under Review": "#f9a825"},
        labels={"app_month": "Month", "count": "Applications"},
    )
    fig7.update_layout(height=330, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig7, use_container_width=True)

    st.divider()

    # Row 5: Component 8 (High-Risk Customer Watchlist — Strictly PII-Free, customer_id only)
    st.subheader("8. High-Risk Customer Watchlist (PII-Free: customer_id Only)")
    watchlist_cols = [
        "customer_id", "state", "city", "employment_type", "credit_score",
        "credit_utilization_ratio", "num_defaults_prior", "pd_calibrated",
        "risk_score", "risk_category", "top_reason_1", "top_reason_2",
    ]
    watchlist = (
        f_cust[watchlist_cols]
        .sort_values(["risk_score", "credit_score"], ascending=[False, True])
        .head(200)
    )
    st.dataframe(watchlist, use_container_width=True, hide_index=True)

    # Bonus Underwriting Queue tab (D14: 173 Under Review applications scored)
    with st.expander("Live Underwriting Queue — 'Under Review' Applications (D14)"):
        ur = f_apps[f_apps["approval_status"] == "Under Review"][
            ["application_id", "customer_id", "loan_type", "requested_amount", "debt_to_income_ratio",
             "credit_score", "pd_calibrated", "risk_score", "risk_category", "top_reason_1"]
        ].sort_values("risk_score", ascending=False)
        st.dataframe(ur, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
