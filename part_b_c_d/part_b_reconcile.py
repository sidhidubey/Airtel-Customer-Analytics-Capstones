# SQL ROUND uses half-away-from-zero while pandas rounds exact halves to even;
# therefore a few rounded values can differ by exactly 0.01 across engines.
from pathlib import Path
import sqlite3
import time
import numpy as np
import pandas as pd
try:
    import duckdb
except ImportError:
    duckdb = None

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DB = ROOT / "data" / "care.db"
OUT.mkdir(exist_ok=True)

def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start

def compare_frames(a, b, numeric_cols):
    if len(a) != len(b):
        return False
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    for col in a.columns:
        if col in numeric_cols:
            av = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
            bv = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
            if not np.all((np.isnan(av) & np.isnan(bv)) | (np.isfinite(av) & np.isfinite(bv) & (np.abs(av-bv) <= 0.01 + 1e-9))):
                return False
        else:
            if not a[col].fillna("<NULL>").astype(str).equals(b[col].fillna("<NULL>").astype(str)):
                return False
    return True

def main():
    plans = pd.read_csv(ROOT/"plans.csv")
    subs = pd.read_csv(ROOT/"subscribers.csv")
    agents = pd.read_csv(ROOT/"agents.csv")
    tickets = pd.read_csv(ROOT/"tickets.csv")
    usage = pd.read_csv(ROOT/"monthly_usage(1).csv")
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    qsql = {}
    text = (ROOT/"queries.sql").read_text()
    current, lines = None, []
    for line in text.splitlines():
        if line.startswith("-- name: "):
            if current: qsql[current] = "\n".join(lines).strip()
            current, lines = line[9:].strip(), []
        elif current: lines.append(line)
    if current: qsql[current] = "\n".join(lines).strip()

    sqlite_results = {q: pd.read_sql_query(sql, con) for q, sql in qsql.items()}
    # q01's complete predicate, before LIMIT/OFFSET.
    q01_unpaged = pd.read_sql_query("""SELECT subscriber_id, name, city, monthly_charges_inr
        FROM subscribers WHERE city IN ('Delhi','Pune')
        AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%'
        ORDER BY monthly_charges_inr DESC, subscriber_id""", con)
    (OUT/"q01_unpaged_rows.txt").write_text(f"{len(q01_unpaged)}\n")

    # pandas q02
    def pandas_q02():
        x = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
        return (x.groupby("plan_id", as_index=False)
                .agg(subscribers=("subscriber_id","count"),
                     avg_charges_inr=("monthly_charges_inr","mean"),
                     churn_sum=("churned","sum"))
                .assign(churn_rate_pct=lambda d: 100*d.churn_sum/d.subscribers)
                [["plan_id","subscribers","avg_charges_inr","churn_rate_pct"]]
                .sort_values("plan_id").reset_index(drop=True))
    # pandas q03
    def pandas_q03():
        counts = subs.groupby("plan_id").subscriber_id.count().rename("subscribers").reset_index()
        return (plans[["plan_id","plan_name"]].merge(counts,on="plan_id",how="left")
                .assign(subscribers=lambda d:d.subscribers.fillna(0).astype(int))
                .sort_values("plan_id").reset_index(drop=True))
    # pandas q05 with literal sets
    def pandas_q05():
        b=set(tickets.loc[tickets.category.eq("billing"),"subscriber_id"].unique())
        r=set(tickets.loc[tickets.category.eq("router"),"subscriber_id"].unique())
        return pd.DataFrame([{"n_union_all":len(b)+len(r),"n_union":len(b|r),
                              "n_intersect":len(b&r),"n_billing_only":len(b-r)}])
    # pandas q07
    def pandas_q07():
        x=subs[["city","subscriber_id","monthly_charges_inr"]].copy()
        x=x.sort_values(["city","monthly_charges_inr","subscriber_id"],ascending=[True,False,True])
        x["row_num"]=x.groupby("city").cumcount()+1
        x["rnk"]=x.groupby("city").monthly_charges_inr.rank(method="min",ascending=False).astype(int)
        x["dense_rnk"]=x.groupby("city").monthly_charges_inr.rank(method="dense",ascending=False).astype(int)
        x["city_avg_charges_inr"]=x.groupby("city").monthly_charges_inr.transform("mean")
        return x.loc[x.row_num<=3,["city","subscriber_id","monthly_charges_inr","row_num","rnk","dense_rnk","city_avg_charges_inr"]].reset_index(drop=True)
    # pandas q08
    def pandas_q08():
        x=usage.sort_values(["subscriber_id","month"]).copy()
        g=x.groupby("subscriber_id",sort=False)
        x["prev_month_gb"]=g.data_gb.shift(1)
        x["moving_avg_gb"]=g.data_gb.transform(lambda s:s.rolling(3,min_periods=1).mean())
        x=x[x.month.eq("2026-10")].copy()
        x["usage_change_pct"]=(100*(x.data_gb-x.prev_month_gb)/x.prev_month_gb).round(2)
        x["usage_3m_avg_gb"]=x.moving_avg_gb.round(2)
        return (x.rename(columns={"data_gb":"usage_oct_gb","prev_month_gb":"usage_sep_gb"})
                [["subscriber_id","usage_oct_gb","usage_sep_gb","usage_change_pct","usage_3m_avg_gb"]]
                .sort_values("subscriber_id").reset_index(drop=True))

    pandas_fns={"q02_plan_summary":pandas_q02,"q03_plan_leftjoin":pandas_q03,
                "q05_set_operations":pandas_q05,"q07_top_per_city":pandas_q07,
                "q08_usage_trend":pandas_q08}
    numeric={
        "q02_plan_summary":["subscribers","avg_charges_inr","churn_rate_pct"],
        "q03_plan_leftjoin":["subscribers"],
        "q05_set_operations":["n_union_all","n_union","n_intersect","n_billing_only"],
        "q07_top_per_city":["monthly_charges_inr","row_num","rnk","dense_rnk","city_avg_charges_inr"],
        "q08_usage_trend":["usage_oct_gb","usage_sep_gb","usage_change_pct","usage_3m_avg_gb"]}
    reconciliation=[]
    pandas_results={}
    timings=[]
    for q,fn in pandas_fns.items():
        result,seconds=timed(fn)
        pandas_results[q]=result
        reconciliation.append({"query":q,"engine":"pandas","rows_sql":len(sqlite_results[q]),"rows_other":len(result),
                               "match":compare_frames(sqlite_results[q],result,numeric[q])})
        if q in ("q07_top_per_city","q08_usage_trend"):
            timings.append({"engine":"pandas","query":q,"seconds":seconds})

    # DuckDB q07 and q08 from the input DataFrames.
    if duckdb is not None:
        duckdb.register("subscribers_df",subs)
        duckdb.register("usage_df",usage)
    duck_q07_sql="""WITH ranked AS (
        SELECT city, subscriber_id, monthly_charges_inr,
        ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) row_num,
        RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) rnk,
        DENSE_RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) dense_rnk,
        AVG(monthly_charges_inr) OVER(PARTITION BY city) city_avg_charges_inr
        FROM subscribers_df)
        SELECT city,subscriber_id,monthly_charges_inr,row_num,rnk,dense_rnk,city_avg_charges_inr
        FROM ranked WHERE row_num<=3 ORDER BY city,row_num"""
    duck_q08_sql="""WITH w AS (
        SELECT subscriber_id,month,data_gb,
        LAG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month) prev_month_gb,
        AVG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) moving_avg_gb
        FROM usage_df)
        SELECT subscriber_id,data_gb usage_oct_gb,prev_month_gb usage_sep_gb,
        ROUND(100.0*(data_gb-prev_month_gb)/NULLIF(prev_month_gb,0),2) usage_change_pct,
        ROUND(moving_avg_gb,2) usage_3m_avg_gb
        FROM w WHERE month='2026-10' ORDER BY subscriber_id"""
    duck_results={}
    for q,sql in [("q07_top_per_city",duck_q07_sql),("q08_usage_trend",duck_q08_sql)]:
        if duckdb is not None:
            result,seconds=timed(lambda sql=sql:duckdb.sql(sql).df())
            duck_results[q]=result
            if q=="q07_top_per_city":
                reconciliation.append({"query":q,"engine":"duckdb","rows_sql":len(sqlite_results[q]),"rows_other":len(result),
                                       "match":compare_frames(sqlite_results[q],result,numeric[q])})
            timings.append({"engine":"duckdb","query":q,"seconds":seconds})
        else:
            if q=="q07_top_per_city":
                reconciliation.append({"query":q,"engine":"duckdb","rows_sql":len(sqlite_results[q]),"rows_other":np.nan,
                                       "match":"not run (duckdb package unavailable)"})
            timings.append({"engine":"duckdb","query":q,"seconds":np.nan})

    # SQLite timings, measured against the same database and SQL text.
    for q in ["q07_top_per_city","q08_usage_trend"]:
        def run_sql(sql=qsql[q]):
            return pd.read_sql_query(sql,con)
        _,seconds=timed(run_sql)
        timings.append({"engine":"SQLite","query":q,"seconds":seconds})

    # Stable requested output order: SQLite, pandas, DuckDB rows for q07/q08.
    pd.DataFrame(reconciliation,columns=["query","engine","rows_sql","rows_other","match"]).to_csv(OUT/"sql_pandas_reconciliation.csv",index=False)
    order={"SQLite":0,"pandas":1,"duckdb":2}
    pd.DataFrame(timings,columns=["engine","query","seconds"]).assign(_o=lambda d:d.engine.map(order)).sort_values(["query","_o"]).drop(columns="_o").to_csv(OUT/"engine_comparison.csv",index=False)
    con.close()

if __name__=="__main__":
    main()
