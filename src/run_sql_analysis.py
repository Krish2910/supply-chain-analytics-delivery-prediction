"""Execute SQL business analysis queries against a local SQLite database."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "supply_chain_clean.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "supply_chain.db"
SQL_PATH = BASE_DIR / "sql" / "business_analysis.sql"
RESULTS_PATH = BASE_DIR / "data" / "processed" / "sql_results.json"


def parse_named_queries(sql_text: str) -> dict[str, str]:
    """Parse queries annotated with `-- name: <query_name>`."""
    queries: dict[str, str] = {}
    blocks = re.split(r"--\s*name:\s*", sql_text)
    for block in blocks[1:]:
        lines = block.strip().splitlines()
        name = lines[0].strip()
        sql = "\n".join(lines[1:]).strip()
        # Keep only up to the first semicolon
        if ";" in sql:
            sql = sql.split(";")[0] + ";"
        queries[name] = sql
    return queries


def run_sql_analysis() -> dict[str, list[dict]]:
    df = pd.read_csv(CLEAN_DATA_PATH)
    conn = sqlite3.connect(DB_PATH)
    try:
        df.to_sql("supply_chain_orders", conn, if_exists="replace", index=False)
        sql_text = SQL_PATH.read_text(encoding="utf-8")
        queries = parse_named_queries(sql_text)
        results: dict[str, list[dict]] = {}
        for name, sql in queries.items():
            qdf = pd.read_sql_query(sql, conn)
            results[name] = qdf.to_dict(orient="records")
    finally:
        conn.close()

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    res = run_sql_analysis()
    print(f"Executed {len(res)} SQL queries against {DB_PATH}")
    for k, rows in res.items():
        print(f"  - {k}: {len(rows)} row(s)")
    print("KPI Summary:", res.get("kpi_summary", [{}])[0])
