# Airtel Customer Experience Analytics — Part A

All data in this project is synthetic. The four source files are preserved verbatim:
`data/raw_subscribers.csv`, `data/plans.csv`, `data/monthly_usage.csv`, and
`data/ticket_store.json`.

## How to run

Run these commands from the repository root, in this order.

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python part_a_clean.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python part_a_clean.py
```

`part_a_clean.py` runs the full cleaning pipeline twice, hashes the subscriber
output after each run, and writes the reports and clean datasets. Running it
again produces the same results.

## Outputs

- `data/clean/subscribers.csv` — 2,388 clean subscriber records, 19 columns.
- `data/clean/tickets.csv` — 3,568 tickets, including 76 unresolved tickets
  with blank `resolution_hours`.
- `data/clean/monthly_usage.csv` — 14,328 usage rows.
- `outputs/ingest_report.json` — deterministic pagination / retry replay metrics.
- `outputs/audit_report.csv` and `outputs/validation_report.csv`.
- `outputs/rejected_rows.csv`, `outputs/clean_log.json`, and
  `outputs/imputation_experiment.csv`.

## Ingestion implementation and limitation

The supplied project contains `ticket_store.json`, a static ticket-store
snapshot, but no live API URL or credentials. To keep the project runnable
offline and repeatable, `fetch_tickets()` replays the documented service
behavior locally: 72 data pages, nine HTTP 429 responses, one timeout, and one
unauthorized (401) probe that is not retried. It uses the supplied ticket
snapshot and models 12 at-least-once duplicate deliveries. The report's wait
time is simulated, not wall-clock sleep. A production deployment should replace
this adapter with an authenticated HTTP client, persist pagination cursors,
honor `Retry-After`, use bounded exponential backoff, and record actual response
metadata. No live API call is claimed by this local exercise.

## Cleaning decisions

The pipeline reads CSV inputs as strings, trims and collapses whitespace,
normalizes null tokens (except a legitimate empty cancellation reason), then
normalizes subscriber fields. It removes exact duplicates before resolving
duplicate subscriber keys by latest `last_updated` (later file row wins ties).
Rows with missing or unknown plans are rejected. Tenure outside 1–72 and
non-positive charges are made missing; tenure and support calls use global
medians, while charges use the median within `plan_id`. Imputation flags retain
whether a value was missing or invalid before imputation. Dates are parsed with
coercion, and billing mismatches are flagged without changing billed totals.

## README answers — Part A

### A-1. Audit findings

Three findings that would materially distort a churn model are the **50
duplicate records** (30 exact duplicates and 20 repeated subscriber keys after
exact deduplication), **90 missing tenure values**, and **90 billing-total
mismatches**. Duplicates can overweight particular subscribers, missing tenure
can distort the relationship between customer age and churn, and inconsistent
billing totals can make charge-related signals unreliable. The audit also found
60 missing monthly charges and 25 missing support-call values, which require
explicit treatment rather than silently dropping those records.

### A-2. Imputation trade-off

I used the **median within `plan_id`** for `monthly_charges_inr`: its MAE was
**₹50.25**. The global median MAE was ₹187.15, a penalty of **₹136.90 per
subscriber** versus the selected method; the global mean MAE was ₹194.38, a
penalty of **₹144.13 per subscriber**. A global median could be preferable for
a new or very small plan group with too few trustworthy observations to
estimate a stable plan-specific median; it trades plan-level accuracy for a
larger, more stable reference population.
