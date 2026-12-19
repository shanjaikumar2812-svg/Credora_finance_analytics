# Credora Finance Data Dictionary (Generated from Verified Data)

Generated programmatically from the real datasets (resolves PRD mismatches D4: `gender` has Male/Female only, `kyc_status` has Verified/Pending only, `age` spans 21–74, transaction categories include `ATM Withdrawal`, `Transfer In`, `Transfer Out`).

## Table: `customers` (5,000 rows x 20 columns)
| Column | Dtype | Nulls | Unique | Observed Range / Sample Values |
|---|---|---:|---:|---|
| `customer_id` | `str` | 0 | 5000 | e.g. CUST100001, CUST100002, CUST100003 |
| `first_name` | `str` | 0 | 60 | [PII redacted — excluded from ML & BI] |
| `last_name` | `str` | 0 | 30 | [PII redacted — excluded from ML & BI] |
| `gender` | `str` | 0 | 2 | Female, Male |
| `date_of_birth` | `str` | 0 | 4115 | e.g. 2004-09-09, 1997-03-06, 2001-08-02 |
| `age` | `int64` | 0 | 54 | min=21, max=74, median=38.0 |
| `marital_status` | `str` | 0 | 4 | Divorced, Married, Single, Widowed |
| `dependents` | `int64` | 0 | 7 | min=0, max=6, median=1.0 |
| `education` | `str` | 0 | 5 | Diploma, Graduate, High School, Post Graduate, Professional Degree |
| `employment_type` | `str` | 0 | 5 | Business Owner, Retired, Salaried, Self-Employed, Unemployed |
| `occupation` | `str` | 0 | 25 | e.g. Software Engineer, Student, Nurse |
| `annual_income` | `int64` | 0 | 3817 | min=120000, max=4636900, median=474800.0 |
| `city` | `str` | 0 | 20 | e.g. Noida, Mysuru, Kochi |
| `state` | `str` | 0 | 13 | Chandigarh, Delhi, Gujarat, Haryana, Karnataka, Kerala, Madhya Pradesh, Maharashtra, Rajasthan, Tamil Nadu, Telangana, Uttar Pradesh, West Bengal |
| `residence_type` | `str` | 0 | 4 | Family Owned, Mortgaged, Owned, Rented |
| `years_at_residence` | `int64` | 0 | 25 | min=0, max=24, median=9.0 |
| `email` | `str` | 0 | 4998 | [PII redacted — excluded from ML & BI] |
| `phone` | `str` | 0 | 5000 | [PII redacted — excluded from ML & BI] |
| `kyc_status` | `str` | 0 | 2 | Pending, Verified |
| `customer_since` | `str` | 0 | 2842 | e.g. 2023-06-16, 2014-08-15, 2023-04-29 |

## Table: `credit_history` (5,000 rows x 14 columns)
| Column | Dtype | Nulls | Unique | Observed Range / Sample Values |
|---|---|---:|---:|---|
| `credit_id` | `str` | 0 | 5000 | e.g. CR500001, CR500002, CR500003 |
| `customer_id` | `str` | 0 | 5000 | e.g. CUST100001, CUST100002, CUST100003 |
| `as_of_date` | `str` | 0 | 1 | 2024-06-30 |
| `credit_score` | `int64` | 0 | 469 | min=300, max=900, median=652.0 |
| `num_open_accounts` | `int64` | 0 | 13 | min=0, max=14, median=3.0 |
| `num_credit_inquiries_6m` | `int64` | 0 | 9 | min=0, max=8, median=1.0 |
| `credit_utilization_ratio` | `float64` | 0 | 813 | min=0.02, max=0.99, median=0.353 |
| `num_late_payments_30d` | `int64` | 0 | 10 | min=0, max=9, median=1.0 |
| `num_late_payments_90d` | `int64` | 0 | 6 | min=0, max=5, median=0.0 |
| `num_defaults_prior` | `int64` | 0 | 5 | min=0, max=4, median=0.0 |
| `bankruptcies` | `int64` | 0 | 2 | min=0, max=1, median=0.0 |
| `total_credit_limit` | `int64` | 0 | 933 | min=25000, max=3651000, median=243500.0 |
| `total_outstanding_debt` | `int64` | 0 | 2173 | min=2500, max=1682000, median=75300.0 |
| `oldest_account_age_months` | `int64` | 0 | 464 | min=6, max=480, median=190.0 |

## Table: `loan_applications` (7,500 rows x 17 columns)
| Column | Dtype | Nulls | Unique | Observed Range / Sample Values |
|---|---|---:|---:|---|
| `application_id` | `str` | 0 | 7500 | e.g. APP800001, APP800002, APP800003 |
| `customer_id` | `str` | 0 | 3904 | e.g. CUST101595, CUST104584, CUST103833 |
| `application_date` | `str` | 0 | 730 | e.g. 2022-12-20, 2022-12-15, 2022-10-05 |
| `loan_type` | `str` | 0 | 6 | Auto, Business, Education, Gold, Home, Personal |
| `loan_purpose` | `str` | 0 | 19 | e.g. Equipment Purchase, Balance Transfer, Equipment Purchase |
| `requested_amount` | `int64` | 0 | 3867 | min=31000, max=12000000, median=1288000.0 |
| `loan_term_months` | `int64` | 0 | 9 | min=12, max=240, median=36.0 |
| `interest_rate` | `float64` | 0 | 1518 | min=8.01, max=24.0, median=12.74 |
| `applicant_monthly_income` | `int64` | 0 | 1055 | min=10000, max=386400, median=39900.0 |
| `existing_emi` | `int64` | 0 | 441 | min=0, max=108200, median=5900.0 |
| `debt_to_income_ratio` | `float64` | 0 | 2243 | min=0.036, max=3.0, median=1.314 |
| `collateral_flag` | `int64` | 0 | 2 | min=0, max=1, median=1.0 |
| `approval_status` | `str` | 0 | 3 | Approved, Rejected, Under Review |
| `approved_amount` | `int64` | 0 | 1862 | min=0, max=11716000, median=0.0 |
| `decision_date` | `str` | 173 | 743 | e.g. 2022-12-27, 2022-12-31, 2022-10-19 |
| `disbursed_flag` | `int64` | 0 | 2 | min=0, max=1, median=0.0 |
| `loan_default` | `Int64` | 4097 | 2 | min=0, max=1, median=0.0 |

## Table: `transactions` (40,079 rows x 8 columns)
| Column | Dtype | Nulls | Unique | Observed Range / Sample Values |
|---|---|---:|---:|---|
| `transaction_id` | `str` | 0 | 40079 | e.g. TXN1004290, TXN1024738, TXN1029304 |
| `customer_id` | `str` | 0 | 5000 | e.g. CUST100532, CUST103082, CUST103653 |
| `transaction_date` | `str` | 0 | 181 | e.g. 2024-01-01, 2024-01-01, 2024-01-01 |
| `transaction_type` | `str` | 0 | 2 | Credit, Debit |
| `category` | `str` | 0 | 12 | ATM Withdrawal, Dining, EMI, Insurance, Investment, Refund, Salary, Shopping, Transfer In, Transfer Out, Travel, Utilities |
| `channel` | `str` | 0 | 6 | ATM, Branch, Credit Card, Debit Card, Net Banking, UPI |
| `amount` | `float64` | 0 | 39749 | min=100.39, max=359766.32, median=7928.11 |
| `balance_after` | `float64` | 0 | 39975 | min=100.0, max=1268815.88, median=57571.7 |
