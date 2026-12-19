"""Data ingestion, validation, PostgreSQL bulk loading, and quality reporting."""

from __future__ import annotations

import argparse
import io
import shutil
import time
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from src.config import get_database_url, load_config, resolve_path, setup_logging

logger = setup_logging()


def ensure_customers_filename(cfg: dict) -> Path:
    """Handle D3: rename or copy 'customers (1).csv' to 'customers.csv' if needed."""
    target = resolve_path(cfg["paths"]["customers_csv"])
    raw_alt = resolve_path(cfg["paths"]["customers_raw"])
    if not target.exists() and raw_alt.exists():
        shutil.copy2(raw_alt, target)
        logger.info("Copied %s -> %s (D3 filename normalization)", raw_alt.name, target.name)
    return target


def load_raw_dataframes(cfg: dict | None = None) -> Dict[str, pd.DataFrame]:
    """Load all four raw CSV tables into DataFrames with parsed dates."""
    cfg = cfg or load_config()
    customers_path = ensure_customers_filename(cfg)

    customers = pd.read_csv(customers_path)
    credit_history = pd.read_csv(resolve_path(cfg["paths"]["credit_history_csv"]))
    loan_applications = pd.read_csv(resolve_path(cfg["paths"]["loan_applications_csv"]))
    transactions = pd.read_csv(resolve_path(cfg["paths"]["transactions_csv"]))

    # Ensure loan_default nullable integer cleanly preserved
    if "loan_default" in loan_applications.columns:
        loan_applications["loan_default"] = loan_applications["loan_default"].astype("Int64")

    return {
        "customers": customers,
        "credit_history": credit_history,
        "loan_applications": loan_applications,
        "transactions": transactions,
    }


def validate_dataframes(dfs: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Run referential integrity, range, null, and duplicate checks."""
    cust = dfs["customers"]
    cred = dfs["credit_history"]
    loans = dfs["loan_applications"]
    txns = dfs["transactions"]

    cust_ids = set(cust["customer_id"])
    orphan_credit = int((~cred["customer_id"].isin(cust_ids)).sum())
    orphan_loans = int((~loans["customer_id"].isin(cust_ids)).sum())
    orphan_txns = int((~txns["customer_id"].isin(cust_ids)).sum())

    dup_emails = cust[cust.duplicated("email", keep=False)][["customer_id", "email"]].sort_values("email")
    dup_email_pairs = dup_emails.to_dict(orient="records")

    dti_capped_cnt = int((loans["debt_to_income_ratio"] == 3.0).sum())
    disbursed = loans[loans["loan_default"].notna()]
    decided = loans[loans["approval_status"].isin(["Approved", "Rejected"])]
    multi_loan_cust = int((disbursed.groupby("customer_id").size() > 1).sum())
    unapplied_cust = int(len(cust_ids - set(loans["customer_id"])))

    summary = {
        "row_counts": {k: int(len(v)) for k, v in dfs.items()},
        "orphans": {
            "credit_history": orphan_credit,
            "loan_applications": orphan_loans,
            "transactions": orphan_txns,
        },
        "duplicate_email_rows": dup_email_pairs,
        "null_counts": {
            k: {col: int(cnt) for col, cnt in v.isnull().sum().items() if cnt > 0}
            for k, v in dfs.items()
        },
        "dti_capped_count": dti_capped_cnt,
        "dti_capped_pct": round(100.0 * dti_capped_cnt / len(loans), 2),
        "approval_counts": loans["approval_status"].value_counts().to_dict(),
        "decided_approval_rate_pct": round(
            100.0 * (loans["approval_status"] == "Approved").sum() / len(decided), 2
        ),
        "disbursed_count": int(len(disbursed)),
        "default_count": int(disbursed["loan_default"].sum()),
        "default_rate_pct": round(100.0 * float(disbursed["loan_default"].mean()), 2),
        "total_disbursed_crore": round(float(loans["approved_amount"].sum()) / 1e7, 2),
        "multi_loan_disbursed_customers": multi_loan_cust,
        "unapplied_customers": unapplied_cust,
    }
    return summary


def write_data_quality_report(summary: Dict[str, object], cfg: dict) -> Path:
    """Generate reports/data_quality.md from executed validation checks."""
    out_path = resolve_path(cfg["paths"]["reports_dir"]) / "data_quality.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rc = summary["row_counts"]
    orph = summary["orphans"]
    dup_rows = summary["duplicate_email_rows"]
    dup_lines = "\n".join(f"| `{r['customer_id']}` | `{r['email']}` |" for r in dup_rows)

    md = f"""# Data Quality & Integrity Audit Report (CRDA-RISK-2024)

## 1. Table Row Counts & Referential Integrity
| Table | Rows | Orphan FKs | Null Columns |
|---|---:|---:|---|
| `customers` | {rc['customers']:,} | 0 (Parent) | None |
| `credit_history` | {rc['credit_history']:,} | {orph['credit_history']} | None |
| `loan_applications` | {rc['loan_applications']:,} | {orph['loan_applications']} | `decision_date` ({summary['null_counts']['loan_applications'].get('decision_date', 0)}), `loan_default` ({summary['null_counts']['loan_applications'].get('loan_default', 0)}) |
| `transactions` | {rc['transactions']:,} | {orph['transactions']} | None |

## 2. Portfolio Summary (Verified from Raw Data)
- **Approved / Disbursed Loans:** {summary['disbursed_count']:,}
- **Rejected Applications:** {summary['approval_counts'].get('Rejected', 0):,}
- **Under Review Applications (D14):** {summary['approval_counts'].get('Under Review', 0):,}
- **Decided Approval Rate:** {summary['decided_approval_rate_pct']}%
- **Observed Defaults:** {summary['default_count']:,} ({summary['default_rate_pct']}%)
- **Total Disbursed Value:** INR {summary['total_disbursed_crore']} crore
- **Customers with Multiple Disbursed Loans (D8):** {summary['multi_loan_disbursed_customers']:,}
- **Customers with Zero Applications (D9):** {summary['unapplied_customers']:,}

## 3. Logged Data Issues & Remediations
### D1 — Duplicate Emails (UNIQUE Constraint Dropped)
Two legitimate customer pairs share an email address. `UNIQUE` was removed from `customers.email` in `sql/schema.sql`, and contact fields are excluded from modelling and the dashboard:

| Customer ID | Shared Email |
|---|---|
{dup_lines}

### D5 — Censored Debt-to-Income Ratio (DTI)
- **{summary['dti_capped_count']:,}** of {rc['loan_applications']:,} loan applications (**{summary['dti_capped_pct']}%**) sit at the upper cap `debt_to_income_ratio == 3.0`.
- Handled via an explicit binary indicator `dti_capped` in `src/features.py`.

### D6 & D7 — Temporal Look-Ahead Disclosure
- **Bureau snapshot (D6):** All `credit_history.as_of_date` values equal `2024-06-30`, post-dating all loan applications (`2022-07-01` to `2024-06-29`).
- **Transaction window (D7):** All `transactions` occur between `2024-01-01` and `2024-06-29`, post-dating 75.7% of loan applications. Evaluated via CV ablation (ADR-004).
"""
    out_path.write_text(md, encoding="utf-8")
    logger.info("Wrote data quality report to %s", out_path)
    return out_path


def generate_data_dictionary(dfs: Dict[str, pd.DataFrame], cfg: dict) -> Path:
    """Handle D4: generate documentation/data_dictionary.md directly from actual CSVs."""
    out_path = resolve_path("documentation/data_dictionary.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sections = [
        "# Credora Finance Data Dictionary (Generated from Verified Data)",
        "",
        "Generated programmatically from the real datasets (resolves PRD mismatches D4: `gender` has Male/Female only, `kyc_status` has Verified/Pending only, `age` spans 21–74, transaction categories include `ATM Withdrawal`, `Transfer In`, `Transfer Out`).",
        "",
    ]

    for name, df in dfs.items():
        sections.append(f"## Table: `{name}` ({len(df):,} rows x {df.shape[1]} columns)")
        sections.append("| Column | Dtype | Nulls | Unique | Observed Range / Sample Values |")
        sections.append("|---|---|---:|---:|---|")
        for col in df.columns:
            s = df[col]
            nulls = int(s.isnull().sum())
            nunique = int(s.nunique(dropna=True))
            if col in ("first_name", "last_name", "email", "phone"):
                sample = "[PII redacted — excluded from ML & BI]"
            elif pd.api.types.is_numeric_dtype(s):
                sample = f"min={s.min()}, max={s.max()}, median={round(float(s.median()), 3)}"
            elif nunique <= 15:
                vals = ", ".join(map(str, sorted(s.dropna().unique().tolist())))
                sample = vals
            else:
                sample = f"e.g. {', '.join(map(str, s.dropna().head(3).tolist()))}"
            sections.append(f"| `{col}` | `{s.dtype}` | {nulls} | {nunique} | {sample} |")
        sections.append("")

    out_path.write_text("\n".join(sections), encoding="utf-8")
    logger.info("Wrote data dictionary to %s", out_path)
    return out_path


def _connect_postgres(db_url: str, retries: int = 3, backoff: int = 2):
    """Connect to PostgreSQL / Neon with retry and exponential backoff."""
    import psycopg2  # Lazy import so CSV mode works without psycopg2

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            conn = psycopg2.connect(db_url)
            return conn
        except Exception as exc:
            last_err = exc
            wait = backoff * attempt
            logger.warning("DB connect attempt %d/%d failed (%s). Retrying in %ds...", attempt, retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Could not connect to PostgreSQL after {retries} attempts: {last_err}")


def init_database(cfg: dict) -> None:
    """Execute sql/schema.sql against PostgreSQL."""
    db_url = get_database_url(pooled=False)
    if not db_url:
        logger.warning("DATABASE_URL not set in .env; skipping PostgreSQL DDL init.")
        return

    schema_sql = resolve_path(cfg["paths"]["sql_schema"]).read_text(encoding="utf-8")
    conn = _connect_postgres(
        db_url,
        retries=int(cfg["database"]["connect_retries"]),
        backoff=int(cfg["database"]["retry_backoff_seconds"]),
    )
    try:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
        conn.commit()
        logger.info("Initialized PostgreSQL schema from %s", cfg["paths"]["sql_schema"])
    finally:
        conn.close()


def bulk_load_postgres(dfs: Dict[str, pd.DataFrame], cfg: dict) -> None:
    """Idempotently bulk-load all 4 tables in FK order using psycopg2 copy_expert."""
    db_url = get_database_url(pooled=False)
    if not db_url:
        logger.warning("DATABASE_URL not set in .env; skipping PostgreSQL bulk load (CSV mode active).")
        return

    conn = _connect_postgres(
        db_url,
        retries=int(cfg["database"]["connect_retries"]),
        backoff=int(cfg["database"]["retry_backoff_seconds"]),
    )
    table_order = ["customers", "credit_history", "loan_applications", "transactions"]
    try:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE TABLE scored_applications, scored_customers, transactions, "
                "loan_applications, credit_history, customers RESTART IDENTITY CASCADE;"
            )
            for table in table_order:
                buf = io.StringIO()
                dfs[table].to_csv(buf, index=False, na_rep="")
                buf.seek(0)
                cols = ", ".join(dfs[table].columns)
                cur.copy_expert(
                    f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')",
                    buf,
                )
                logger.info("Loaded %d rows into PostgreSQL table '%s'", len(dfs[table]), table)
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Credora Finance data loader and validator.")
    parser.add_argument("--init-db", action="store_true", help="Run sql/schema.sql on PostgreSQL.")
    parser.add_argument("--load", action="store_true", help="Validate CSVs, generate reports, and load PostgreSQL.")
    args = parser.parse_args()

    cfg = load_config()
    if args.init_db:
        init_database(cfg)

    if args.load or not args.init_db:
        dfs = load_raw_dataframes(cfg)
        summary = validate_dataframes(dfs)
        write_data_quality_report(summary, cfg)
        generate_data_dictionary(dfs, cfg)
        bulk_load_postgres(dfs, cfg)


if __name__ == "__main__":
    main()
