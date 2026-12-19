# Data Quality & Integrity Audit Report (CRDA-RISK-2024)

## 1. Table Row Counts & Referential Integrity
| Table | Rows | Orphan FKs | Null Columns |
|---|---:|---:|---|
| `customers` | 5,000 | 0 (Parent) | None |
| `credit_history` | 5,000 | 0 | None |
| `loan_applications` | 7,500 | 0 | `decision_date` (173), `loan_default` (4097) |
| `transactions` | 40,079 | 0 | None |

## 2. Portfolio Summary (Verified from Raw Data)
- **Approved / Disbursed Loans:** 3,403
- **Rejected Applications:** 3,924
- **Under Review Applications (D14):** 173
- **Decided Approval Rate:** 46.44%
- **Observed Defaults:** 797 (23.42%)
- **Total Disbursed Value:** INR 441.23 crore
- **Customers with Multiple Disbursed Loans (D8):** 809
- **Customers with Zero Applications (D9):** 1,096

## 3. Logged Data Issues & Remediations
### D1 — Duplicate Emails (UNIQUE Constraint Dropped)
Two legitimate customer pairs share an email address. `UNIQUE` was removed from `customers.email` in `sql/schema.sql`, and contact fields are excluded from modelling and the dashboard:

| Customer ID | Shared Email |
|---|---|
| `CUST101069` | `divya.mukherjee158@rediffmail.com` |
| `CUST104628` | `divya.mukherjee158@rediffmail.com` |
| `CUST101324` | `nikhil.nair968@gmail.com` |
| `CUST104915` | `nikhil.nair968@gmail.com` |

### D5 — Censored Debt-to-Income Ratio (DTI)
- **1,793** of 7,500 loan applications (**23.91%**) sit at the upper cap `debt_to_income_ratio == 3.0`.
- Handled via an explicit binary indicator `dti_capped` in `src/features.py`.

### D6 & D7 — Temporal Look-Ahead Disclosure
- **Bureau snapshot (D6):** All `credit_history.as_of_date` values equal `2024-06-30`, post-dating all loan applications (`2022-07-01` to `2024-06-29`).
- **Transaction window (D7):** All `transactions` occur between `2024-01-01` and `2024-06-29`, post-dating 75.7% of loan applications. Evaluated via CV ablation (ADR-004).
