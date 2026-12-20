# Part B — Relational database, SQL analysis and reconciliation

## Run order

From this directory, install the packages in `requirements.txt`, then run:

```bash
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

The scripts create `data/care.db` and all requested files under `outputs/`.
`build_db.py`, `run_queries.py`, and `part_b_reconcile.py` each enable
`PRAGMA foreign_keys = ON` on every SQLite connection they open.

## Implementation notes

- The bookkeeping columns ending in `_imputed`, plus `billing_mismatch` and
  `signup_date_invalid`, are deliberately excluded from the relational schema.
- `autopay` is converted from `Yes`/`No` to `1`/`0`.
- `country` and `support_calls_30d` have the requested defaults.
- The six constraint checks are isolated with savepoints and rolled back.
- `q09_features` is also exported as `outputs/subscriber_features.csv` in the
  required 15-column order. The q08/q09 usage metrics and q09 average
  resolution time are rounded in SQL to two decimal places.
- Reconciliation compares numeric values using
  `abs(a - b) <= 0.01 + 1e-9` and requires nulls to match nulls.
- The comment at the top of `part_b_reconcile.py` explains the SQL/pandas
  half-rounding difference.

## B-1. Engine trade-off and set operations

For a nightly analytical job over 100 million rows, I would choose **DuckDB**.
It is designed for analytical scans, aggregations and window operations and
can execute them in a vectorized, columnar manner. SQLite is a good fit for
the constrained relational store and transactional integrity in this task,
but it is not my first choice for very large analytical workloads. Pandas is
convenient for analysis but generally requires the working data to fit in
memory and has higher object/materialization overhead at this scale.

The timings in `outputs/engine_comparison.csv` are measurements on this small
2,388-subscriber / 14,328-usage-row dataset, not estimates for 100 million
rows. In this run, SQLite took approximately 0.0070 s for q07 and 0.0275 s
for q08; pandas took approximately 0.0046 s for q07 and 0.2153 s for q08.
DuckDB was not installed in the execution environment, so no DuckDB timing
or runtime reconciliation result could honestly be recorded here. Install
`duckdb` from `requirements.txt` and rerun `part_b_reconcile.py` to populate
the DuckDB q07 reconciliation row and both DuckDB timings. The script uses
`duckdb.sql(...).df()` over registered pandas DataFrames when the package is
available. The small-table timings should not be extrapolated to 100 million
rows; the recommendation is based on engine design and workload fit.

From q05, `UNION ALL` returns **1,501** rows because it preserves duplicates
between the billing and router subscriber sets, while `UNION` returns
**1,261** distinct subscriber IDs. `UNION ALL` is appropriate when duplicate
occurrences are meaningful or should be preserved and avoids the cost of
deduplication. `UNION` is appropriate when the desired result is a distinct
combined set. The 240-row difference is the overlap counted a second time by
`UNION ALL`; q05 also reports an intersection of 240.

## B-2. What each failed insert prevents

- **fk_unknown_plan:** Prevents a subscriber from referencing nonexistent plan `P99`; without it, plan joins and plan-level revenue/churn reports would lose or misclassify that subscriber.
- **pk_duplicate:** Prevents a second subscriber row with ID `S0001`; without it, the same customer could be counted twice and ticket/usage relationships would become ambiguous.
- **unique_phone:** Prevents two subscriber records from sharing one phone number; without it, customer identity, contact and account recovery could target the wrong record.
- **not_null_name:** Prevents a subscriber record with no name; without it, customer-facing lists and support workflows would contain an unidentified customer.
- **fk_unknown_subscriber:** Prevents a ticket for nonexistent subscriber `S9999`; without it, ticket history and support metrics could not be reliably attributed to a customer.


## Part C — Statistical analysis

### C-1. Hypothesis tests

- **T1:** H0: the mean closed-ticket resolution time is 24 hours; H1: it differs from 24 hours. A one-sample t-test is appropriate because one sample mean is compared with a fixed benchmark. Reject H0: average resolution time is significantly above 24 hours.
- **T2:** H0: weekday and weekend mean resolution times are equal; H1: they differ. An independent two-sample t-test is appropriate because the two groups contain different tickets, not matched observations. Fail to reject H0: the data do not show a statistically significant weekday/weekend difference.
- **T3:** H0: the mean agent-level difference (hours_before − hours_after) is zero; H1: it is not zero. A paired t-test is appropriate because each agent contributes a before-and-after pair. Reject H0: the agents' average after value is significantly lower than before.
- **T4:** H0: the four metro cities have equal mean resolution times; H1: at least one city mean differs. One-way ANOVA is appropriate for comparing means across more than two independent groups. Reject H0: resolution times are not the same across all four metro cities.
- **T5:** H0: channel mix is independent of metro city; H1: channel mix depends on city. A chi-square independence test is appropriate because both variables are categorical and form a count table. Reject H0: the channel distribution differs by metro city.

### C-2. Sample-size trade-off

At sample size 40, the measured Type I error rate is **6.85%**; at sample size 160 it is **5.55%**. At a true mean of 28 hours, power is **26.0%** with 40 tickets and **89.15%** with 160 tickets. Increasing from 40 to 160 tickets costs **120 extra tickets per study** (four times the review volume), for a 63.15 percentage-point gain in power.

### C-3. Chart communication

- **Metro-city bar chart — audience:** care operations managers. **Message:** mean resolution time ranges from **23.5 hours in Bengaluru** to **30.1 hours in Hyderabad**. A bar chart supports direct comparison of the four city means using a common zero baseline.
- **Resolution-time histogram — audience:** service quality and workforce planners. **Message:** the mean is **26.1 hours**, while the distribution has a long right tail (skew **2.06**). A histogram is suited to a continuous measurement and reveals its spread and tail.
- **Feature correlation heatmap — audience:** analysts preparing the retention model. **Message:** the matrix compares **10 numeric features** and highlights positive and negative pairwise associations. A heatmap is suitable for a dense correlation matrix.

### C-4. Outlier-review trade-off

The **1.5×IQR rule** is a practical starting point: it sends **160 tickets** for manual review. The looser 1.0×IQR rule sends **254** (94 extra reviews); the stricter 3.0×IQR rule sends only **34** (126 fewer reviews), but misses tickets that are unusually slow under the 1.5× threshold. The z-score rule flags **64**. Because resolution times are right-skewed (skew 2.06), the IQR rule is easier to explain operationally than a symmetric z-score cutoff.
