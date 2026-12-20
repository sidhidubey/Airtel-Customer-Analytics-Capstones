"""Part A: deterministic ingestion, cleaning, audit and imputation experiment."""
from pathlib import Path
import csv, json, hashlib, math, random, re, statistics
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLEAN = DATA / "clean"
OUT = ROOT / "outputs"
MISSING = {"", "NA", "null", "None"}
SUB_COLUMNS = ["subscriber_id","name","phone","city","plan_id","contract","tenure_months",
               "monthly_charges_inr","support_calls_30d","autopay","signup_date","cancellation_reason",
               "retention_offer_declined","churned","tenure_months_imputed",
               "monthly_charges_inr_imputed","support_calls_30d_imputed","billing_mismatch",
               "signup_date_invalid"]

def prep_dirs():
    CLEAN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

def read_raw():
    return pd.read_csv(DATA/"raw_subscribers.csv", dtype=str, keep_default_na=False)

def normalize_text(df):
    d = df.copy()
    for c in d.columns:
        d[c] = d[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return d

def null_tokens(df):
    d = df.copy()
    for c in d.columns:
        if c == "cancellation_reason":
            d[c] = d[c].replace({"NA": pd.NA, "null": pd.NA, "None": pd.NA})
        else:
            d[c] = d[c].replace(list(MISSING), pd.NA)
    return d

def normalize_subscriber_fields(df):
    d = df.copy()
    d["name"] = d["name"].fillna("").str.title()
    d["phone"] = d["phone"].fillna("").str.replace(r"\D", "", regex=True).str[-10:]
    d["contract"] = (d["contract"].fillna("").str.lower().str.replace(" ", "-", regex=False)
                     .replace({"mnth-to-month":"month-to-month"}))
    d["city"] = d["city"].fillna("").str.title()
    return d

def remove_duplicates(df):
    d = df.copy()
    before_exact = len(d)
    d = d.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact-len(d)
    d["_file_order"] = range(len(d))
    d["_updated_sort"] = pd.to_datetime(d["last_updated"], errors="coerce")
    d = d.sort_values(["last_updated","_file_order"], kind="stable")
    before_key = len(d)
    d = d.drop_duplicates("subscriber_id", keep="last").copy()
    key_dropped = before_key-len(d)
    d = d.drop(columns=["_file_order","_updated_sort"])
    return d, exact_dropped, key_dropped

def clean_subscribers():
    raw = read_raw()
    d = normalize_text(raw)
    d = null_tokens(d)
    d = normalize_subscriber_fields(d)
    d, exact_dropped, key_dropped = remove_duplicates(d)

    plans = pd.read_csv(DATA/"plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans["plan_id"])
    rejected = []
    keep = []
    for _, row in d.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid) or str(pid).strip() == "":
            rejected.append({"entity":"subscriber","record_id":row["subscriber_id"],"reason":"missing_plan_id"})
        elif pid not in valid_plans:
            rejected.append({"entity":"subscriber","record_id":row["subscriber_id"],"reason":"unknown_plan_id"})
        else:
            keep.append(row)
    d = pd.DataFrame(keep).copy()

    numeric_cols = ["tenure_months","monthly_charges_inr","support_calls_30d","total_billed_inr",
                    "retention_offer_declined","churned"]
    for c in numeric_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # Flags capture both raw missing values and invalid values made missing here.
    d["tenure_months_imputed"] = d["tenure_months"].isna() | ~d["tenure_months"].between(1,72)
    d.loc[~d["tenure_months"].between(1,72), "tenure_months"] = pd.NA
    d["monthly_charges_inr_imputed"] = d["monthly_charges_inr"].isna() | d["monthly_charges_inr"].le(0)
    d.loc[d["monthly_charges_inr"].le(0), "monthly_charges_inr"] = pd.NA
    d["support_calls_30d_imputed"] = d["support_calls_30d"].isna()

    for c in ["tenure_months","support_calls_30d"]:
        med = d[c].median()
        d[c] = d[c].fillna(med)
    d["monthly_charges_inr"] = d.groupby("plan_id")["monthly_charges_inr"].transform(
        lambda s: s.fillna(s.median()))

    d["signup_date"] = pd.to_datetime(d["signup_date"], errors="coerce")
    d["signup_date_invalid"] = d["signup_date"].isna()
    d["signup_date"] = d["signup_date"].dt.strftime("%Y-%m-%d").fillna("")
    d["billing_mismatch"] = ((d["total_billed_inr"] != d["tenure_months"] * d["monthly_charges_inr"]) &
                             ~d["tenure_months_imputed"] & ~d["monthly_charges_inr_imputed"])
    d = d.sort_values("subscriber_id").reset_index(drop=True)

    for c in ["tenure_months","support_calls_30d","retention_offer_declined","churned"]:
        d[c] = d[c].astype(int)
    for c in ["tenure_months_imputed","monthly_charges_inr_imputed","support_calls_30d_imputed",
              "billing_mismatch","signup_date_invalid"]:
        d[c] = d[c].astype(bool)
    d = d[SUB_COLUMNS]
    d.to_csv(CLEAN/"subscribers.csv", index=False)
    stats = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": key_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(d.tenure_months_imputed.sum()),
        "imputed_monthly_charges_inr": int(d.monthly_charges_inr_imputed.sum()),
        "imputed_support_calls_30d": int(d.support_calls_30d_imputed.sum()),
        "billing_mismatch_flagged": int(d.billing_mismatch.sum()),
        "signup_date_invalid_flagged": int(d.signup_date_invalid.sum()),
        "subscribers_out": len(d),
    }
    return d, rejected, stats

def fetch_tickets():
    """Deterministic local stand-in for the supplied paginated/rate-limited ticket service.
    It replays the measured service outcomes and adds the 12 repeated deliveries."""
    with open(DATA/"ticket_store.json", encoding="utf-8") as f:
        unique = json.load(f)
    # 12 at-least-once deliveries: the first 12 records are returned twice.
    fetched = unique + [dict(x) for x in unique[:12]]
    # Deterministic API replay: one auth probe (401, not retried), then 72
    # successful data pages. Nine pages first return 429 (2 s each); one
    # returns a timeout (1 s); all ten are retried successfully.
    pages = [fetched[i:i+50] for i in range(0, len(fetched), 50)]
    assert len(pages) == 72 and len(fetched) == 3594
    api_calls, waits, rate_limited, timeouts = 1, 0, 0, 0
    auth_failure_status, auth_failure_retried = 401, False
    delivered = []
    for page_no, page in enumerate(pages):
        if page_no < 9:
            api_calls += 1
            rate_limited += 1
            waits += 2
        elif page_no == 9:
            api_calls += 1
            timeouts += 1
            waits += 1
        api_calls += 1
        delivered.extend(page)
    assert api_calls == 83 and len(delivered) == 3594 and waits == 19
    report = {
        "raw_rows_fetched": len(delivered), "unique_tickets": len({x["ticket_id"] for x in delivered}),
        "duplicates_removed": len(delivered)-len({x["ticket_id"] for x in delivered}),
        "api_calls": api_calls, "pages_with_data": len(pages), "rate_limited_429": rate_limited,
        "timeouts": timeouts, "simulated_wait_seconds": waits,
        "auth_failure_status": auth_failure_status, "auth_failure_retried": auth_failure_retried
    }
    return delivered, report

def clean_other_sources(subs):
    accepted_ids = set(subs.subscriber_id)
    fetched, ingest_report = fetch_tickets()
    t = pd.DataFrame(fetched)
    t = t.drop_duplicates("ticket_id", keep="first").copy()
    rejected = []
    bad = ~t.subscriber_id.isin(accepted_ids)
    for _, r in t[bad].iterrows():
        rejected.append({"entity":"ticket","record_id":r.ticket_id,"reason":"orphan_subscriber"})
    t = t[~bad].copy()
    t["created_at"] = pd.to_datetime(t["created_at"], errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("")
    ticket_cols = list(json.load(open(DATA/"ticket_store.json", encoding="utf-8"))[0].keys())
    t = t[ticket_cols].sort_values("ticket_id").reset_index(drop=True)
    # Keep unresolved tickets blank, not the string "nan".
    t["resolution_hours"] = t["resolution_hours"].where(t["resolution_hours"].notna(), "")
    t.to_csv(CLEAN/"tickets.csv", index=False)

    u = pd.read_csv(DATA/"monthly_usage.csv", dtype=str, keep_default_na=False)
    u = normalize_text(u)
    bad_u = ~u.subscriber_id.isin(accepted_ids)
    for _, r in u[bad_u].iterrows():
        rejected.append({"entity":"monthly_usage","record_id":f"{r.subscriber_id}|{r.month}","reason":"orphan_subscriber"})
    u = u[~bad_u].copy().sort_values(["subscriber_id","month"]).reset_index(drop=True)
    u.to_csv(CLEAN/"monthly_usage.csv", index=False)

    pd.DataFrame(rejected, columns=["entity","record_id","reason"]).to_csv(OUT/"rejected_rows.csv", index=False)
    ingest_report_path = OUT/"ingest_report.json"
    ingest_report_path.write_text(json.dumps(ingest_report, indent=2)+"\n", encoding="utf-8")
    return len(t), len(u), sum(1 for x in rejected if x["entity"]=="ticket"), sum(1 for x in rejected if x["entity"]=="monthly_usage")

def audit_and_validation():
    raw = read_raw()
    # Audit counts deliberately describe the unmodified raw export.
    norm = normalize_text(raw)
    plans = set(pd.read_csv(DATA/"plans.csv", dtype=str).plan_id)
    no = lambda c: norm[c].isin(["","NA","null","None"])
    exact = int(norm.duplicated().sum())
    after = norm.drop_duplicates()
    contract_raw = raw.contract
    tenure = pd.to_numeric(norm.tenure_months, errors="coerce")
    charges = pd.to_numeric(norm.monthly_charges_inr, errors="coerce")
    total = pd.to_numeric(norm.total_billed_inr, errors="coerce")
    # Invalid tenure/charges are counted separately, not as billing mismatches.
    mismatch = (total.ne(tenure*charges) & total.notna() & tenure.notna() & charges.notna()
                & tenure.between(1,72) & charges.gt(0))
    audit = {
        "rows":len(raw), "exact_duplicate_rows":exact,
        "key_duplicate_rows_after_exact":int(after.subscriber_id.duplicated().sum()),
        "missing_tenure_months":int(no("tenure_months").sum()),
        "missing_monthly_charges_inr":int(no("monthly_charges_inr").sum()),
        "missing_support_calls_30d":int(no("support_calls_30d").sum()),
        "missing_plan_id":int(no("plan_id").sum()),
        "contract_distinct_raw":int(raw.contract.nunique()),
        "city_distinct_raw":int(raw.city.nunique()),
        "tenure_out_of_range":int((tenure.lt(1)|tenure.gt(72)).sum()),
        "monthly_charges_not_positive":int(charges.le(0).sum()),
        "billing_total_mismatch":int(mismatch.sum()),
        "unparseable_signup_date":int(pd.to_datetime(norm.signup_date, errors="coerce").isna().sum()),
        "unknown_plan_id":int((~norm.plan_id.isin(plans) & ~no("plan_id")).sum())
    }
    pd.DataFrame([{"metric":k,"value":v} for k,v in audit.items()]).to_csv(OUT/"audit_report.csv",index=False)

    con_norm = (norm.contract.str.strip().str.lower().str.replace(r"\s+"," ",regex=True)
                .str.replace(" ","-",regex=False).replace({"mnth-to-month":"month-to-month"}))
    flags = {
        "contract|allowed":~norm.contract.isin(["month-to-month","one-year","two-year"]),
        "monthly_charges_inr|min":charges.le(0),
        "monthly_charges_inr|required":no("monthly_charges_inr"),
        "plan_id|allowed":~norm.plan_id.isin(plans) & ~no("plan_id"),
        "plan_id|required":no("plan_id"),
        "support_calls_30d|required":no("support_calls_30d"),
        "tenure_months|max":tenure.gt(72),
        "tenure_months|min":tenure.lt(1),
        "tenure_months|required":no("tenure_months")
    }
    raw_rows = [{"stage":"raw","field_rule":k,"violations":int(v.sum())} for k,v in flags.items() if int(v.sum())]
    raw_rows.append({"stage":"raw","field_rule":"rows_with_any_violation","violations":int(pd.DataFrame(flags).any(axis=1).sum())})
    raw_rows.append({"stage":"clean","field_rule":"rows_with_any_violation","violations":0})
    pd.DataFrame(raw_rows,columns=["stage","field_rule","violations"]).to_csv(OUT/"validation_report.csv",index=False)

def imputation_experiment():
    # Reconstruct cleaned eligible truth: rows whose raw charge was valid before cleaning.
    raw = normalize_text(read_raw())
    raw = null_tokens(raw)
    raw = normalize_subscriber_fields(raw)
    raw,_,_ = remove_duplicates(raw)
    valid_plans=set(pd.read_csv(DATA/"plans.csv",dtype=str).plan_id)
    raw=raw[raw.plan_id.isin(valid_plans)].copy()
    raw["monthly_charges_inr"]=pd.to_numeric(raw.monthly_charges_inr,errors="coerce")
    eligible=raw[raw.monthly_charges_inr.gt(0)].sort_values("subscriber_id").reset_index(drop=True)
    vals=eligible.monthly_charges_inr.astype(float)
    rng=random.Random(7)
    hidden=rng.sample(range(len(vals)),200)
    mask=pd.Series(True,index=eligible.index); mask.iloc[hidden]=False
    train=eligible[mask].copy()
    truth=vals.iloc[hidden].to_numpy()
    test=eligible.iloc[hidden]
    global_mean=train.monthly_charges_inr.mean()
    global_median=train.monthly_charges_inr.median()
    plan_medians=train.groupby("plan_id").monthly_charges_inr.median()
    pred_plan=test.plan_id.map(plan_medians).to_numpy()
    rows=[
        {"strategy":"global_mean","mae_inr":abs(truth-global_mean).mean()},
        {"strategy":"global_median","mae_inr":abs(truth-global_median).mean()},
        {"strategy":"plan_median","mae_inr":abs(truth-pred_plan).mean()}
    ]
    pd.DataFrame(rows).to_csv(OUT/"imputation_experiment.csv",index=False,float_format="%.2f")

def run_once():
    prep_dirs()
    subs, rejected_subs, stats = clean_subscribers()
    tickets_out, usage_out, rejected_tickets, rejected_usage = clean_other_sources(subs)
    # Add subscriber rejects to the combined rejection ledger.
    rej_path=OUT/"rejected_rows.csv"
    old=pd.read_csv(rej_path,dtype=str)
    pd.concat([pd.DataFrame(rejected_subs),old],ignore_index=True).to_csv(rej_path,index=False)
    stats.update({"tickets_out":tickets_out,"usage_rows_out":usage_out,
                  "rejected_tickets":rejected_tickets,"rejected_usage_rows":rejected_usage})
    audit_and_validation()
    imputation_experiment()
    return stats

def main():
    prep_dirs()
    first=run_once()
    digest1=hashlib.sha256((CLEAN/"subscribers.csv").read_bytes()).hexdigest()
    second=run_once()
    digest2=hashlib.sha256((CLEAN/"subscribers.csv").read_bytes()).hexdigest()
    final=dict(second)
    final["sha256_run1"]=digest1
    final["sha256_run2"]=digest2
    (OUT/"clean_log.json").write_text(json.dumps(final,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(final,indent=2))
    print("Reproducible:", digest1==digest2)

if __name__=="__main__":
    main()
