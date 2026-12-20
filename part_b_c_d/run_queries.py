from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "care.db"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def parse_queries(text):
    result = {}
    current = None
    lines = []
    for line in text.splitlines():
        if line.startswith("-- name: "):
            if current:
                result[current] = "\n".join(lines).strip()
            current = line[len("-- name: "):].strip()
            lines = []
        elif current:
            lines.append(line)
    if current:
        result[current] = "\n".join(lines).strip()
    return result

def main():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        queries = parse_queries((ROOT/"queries.sql").read_text())
        for name, sql in queries.items():
            df = pd.read_sql_query(sql, con)
            df.to_csv(OUT/f"{name}.csv", index=False)
            if name == "q09_features":
                df.to_csv(OUT/"subscriber_features.csv", index=False)
            print(f"{name}: {len(df)} rows")
    finally:
        con.close()

if __name__ == "__main__":
    main()
