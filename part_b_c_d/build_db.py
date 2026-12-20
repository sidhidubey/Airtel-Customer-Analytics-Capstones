from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT
OUT = ROOT / "outputs"
DB = ROOT / "data" / "care.db"
OUT.mkdir(exist_ok=True)
DB.parent.mkdir(exist_ok=True)

def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con

def main():
    con = connect()
    try:
        con.executescript((ROOT / "schema.sql").read_text())
        plans = pd.read_csv(DATA / "plans.csv")
        subscribers = pd.read_csv(DATA / "subscribers.csv")
        agents = pd.read_csv(DATA / "agents.csv")
        tickets = pd.read_csv(DATA / "tickets.csv")
        usage = pd.read_csv(DATA / "monthly_usage(1).csv")

        plans.to_sql("plans", con, if_exists="append", index=False)
        agents[["agent_id","agent_name","city","hours_before","hours_after"]].to_sql("agents", con, if_exists="append", index=False)

        sub_cols = ["subscriber_id","name","phone","city","plan_id","contract","tenure_months",
                    "monthly_charges_inr","support_calls_30d","autopay","signup_date",
                    "cancellation_reason","retention_offer_declined","churned"]
        subs = subscribers[sub_cols].copy()
        subs["phone"] = subs["phone"].astype(str)
        subs["autopay"] = subs["autopay"].map({"Yes":1,"No":0})
        subs.to_sql("subscribers", con, if_exists="append", index=False)

        ticket_cols = ["ticket_id","subscriber_id","created_at","category","channel","priority","city","agent_id","resolution_hours","text"]
        tickets[ticket_cols].to_sql("tickets", con, if_exists="append", index=False)
        usage.to_sql("monthly_usage", con, if_exists="append", index=False)

        counts = []
        for table in ["plans","subscribers","agents","tickets","monthly_usage"]:
            counts.append({"table":table,"rows":con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]})
        pd.DataFrame(counts).to_csv(OUT/"db_counts.csv", index=False)

        results = []
        # Every attempted insert runs in its own savepoint and is rolled back.
        base_sub = con.execute("""SELECT subscriber_id,name,phone,city,plan_id,contract,tenure_months,
            monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,
            retention_offer_declined,churned FROM subscribers ORDER BY subscriber_id LIMIT 1""").fetchone()
        def record_failure(test, sql, params):
            con.execute("SAVEPOINT constraint_test")
            try:
                con.execute(sql, params)
                results.append({"test":test,"raised":False,"message":"no error"})
            except sqlite3.IntegrityError as exc:
                results.append({"test":test,"raised":True,"message":str(exc)})
            finally:
                con.execute("ROLLBACK TO constraint_test")
                con.execute("RELEASE constraint_test")

        insert_sub = """INSERT INTO subscribers
            (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,
             support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""
        vals = list(base_sub)
        vals[0] = "S_TEST_FK"; vals[2] = "999999999991"; vals[4] = "P99"
        record_failure("fk_unknown_plan", insert_sub, vals)

        vals = list(base_sub)
        vals[2] = "999999999992"
        record_failure("pk_duplicate", insert_sub, vals)

        vals = list(base_sub)
        vals[0] = "S_TEST_PHONE"
        record_failure("unique_phone", insert_sub, vals)

        vals = list(base_sub)
        vals[0] = "S_TEST_NULL"; vals[1] = None; vals[2] = "999999999999"
        record_failure("not_null_name", insert_sub, vals)

        record_failure("fk_unknown_subscriber",
            """INSERT INTO tickets (ticket_id,subscriber_id,created_at,category,channel,priority,city,agent_id,resolution_hours,text)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            ("T_TEST_FK","S9999","2026-10-31T12:00:00","billing","app","Low","Delhi","A01",1.0,"test"))

        con.execute("SAVEPOINT defaults_test")
        con.execute(insert_sub, ("S_TEST_DEFAULT","Defaults Test","999999999998","Delhi","P01",
                                 "month-to-month",1,299,0,0,None,None,0,0))
        country, calls = con.execute("SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='S_TEST_DEFAULT'").fetchone()
        results.append({"test":"defaults","raised":False,
                        "message":f"country={country};support_calls_30d={calls}"})
        con.execute("ROLLBACK TO defaults_test")
        con.execute("RELEASE defaults_test")
        pd.DataFrame(results, columns=["test","raised","message"]).to_csv(OUT/"constraint_tests.csv", index=False)
        con.commit()
    finally:
        con.close()

if __name__ == "__main__":
    main()
