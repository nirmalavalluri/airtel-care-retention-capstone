# Why the tolerance is 0.01 + 1e-9 and not 0.01: SQLite's ROUND rounds a half away from zero, while pandas
# (NumPy) rounds a half to the even digit, so on an exact half the two engines can differ by 0.01
# (S1861 in q08: SQLite -15.63, pandas -15.62). abs(-15.63 - -15.62) is 0.010000000000001563 in floating
# point, so a literal "<= 0.01" would fail; the 1e-9 absorbs that floating-point error.
"""Part B, Task 4: recompute q02, q03, q05, q07 and q08 in pandas (and q07 in DuckDB) and compare with SQLite.

Run after run_queries.py:  python part_b_reconcile.py
Writes outputs/sql_pandas_reconciliation.csv, outputs/q01_unpaged_rows.txt, outputs/engine_comparison.csv
and copies the q09 output to outputs/subscriber_features.csv.
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def frames_match(a, b):
    """Same shape, same columns, equal text, numbers within TOL (row order as produced by each engine)."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.isclose(x.astype(float), y.astype(float), atol=TOL, rtol=0, equal_nan=True).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


# ------------------------------------------------------------------ pandas versions of the queries
def pd_q02(subs, plans):
    m = subs.merge(plans, on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"), churned=("churned", "sum"))
    g["churn_rate_pct"] = 100.0 * g["churned"] / g["subscribers"]
    g = g.reset_index()[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]
    return g.round({"avg_charges_inr": 2, "churn_rate_pct": 2}).sort_values("plan_id").reset_index(drop=True)


def pd_q03(subs, plans):
    n = subs.groupby("plan_id").size().rename("subscribers")
    out = plans[["plan_id", "plan_name"]].merge(n, left_on="plan_id", right_index=True, how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def pd_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean").round(2)
    return d[d["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def pd_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = g.shift(1)
    u["usage_3m_avg_gb"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    u = u[u["month"] == "2026-10"].copy()
    u["usage_change_pct"] = (100.0 * (u["data_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
    u["usage_3m_avg_gb"] = u["usage_3m_avg_gb"].round(2)
    u = u.rename(columns={"data_gb": "usage_oct_gb"})
    return u[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct",
              "usage_3m_avg_gb"]].reset_index(drop=True)


DUCK_Q07 = """
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK()       OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subs
)
SELECT * FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
"""

DUCK_Q08 = """
WITH trend AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS a3
    FROM usage
)
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct, ROUND(a3, 2) AS usage_3m_avg_gb
FROM trend WHERE month = '2026-10' ORDER BY subscriber_id
"""


def timed(fn, repeats=3):
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return out, best


def main():
    con = connect()
    q = named_queries()
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    duck = duckdb.connect()                     # DuckDB queries the pandas DataFrames directly
    duck.register("subs", subs)
    duck.register("usage", usage)
    sql = {n: pd.read_sql_query(q[n], con) for n in ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations",
                                                       "q07_top_per_city", "q08_usage_trend"]}

    others = [("q02_plan_summary", "pandas", pd_q02(subs, plans)),
              ("q03_plan_leftjoin", "pandas", pd_q03(subs, plans)),
              ("q05_set_operations", "pandas", pd_q05(tickets)),
              ("q07_top_per_city", "pandas", pd_q07(subs)),
              ("q08_usage_trend", "pandas", pd_q08(usage)),
              ("q07_top_per_city", "duckdb", duck.sql(DUCK_Q07).df())]
    rows = [(name, eng, len(sql[name]), len(df), frames_match(sql[name], df)) for name, eng, df in others]
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)
    for r in rows:
        print(r)

    # q01 without its LIMIT / OFFSET clause
    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", q["q01_filter"], flags=re.I)
    n_unpaged = len(pd.read_sql_query(unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n_unpaged)
    print("q01 unpaged rows:", n_unpaged)

    # informational timings (small tables; best of 3)
    timings = []
    for name, duck_sql, pd_fn in [("q07_top_per_city", DUCK_Q07, lambda: pd_q07(subs)),
                                  ("q08_usage_trend", DUCK_Q08, lambda: pd_q08(usage))]:
        _, s_sql = timed(lambda: pd.read_sql_query(q[name], con))
        _, s_pd = timed(pd_fn)
        _, s_duck = timed(lambda: duck.sql(duck_sql).df())
        timings += [("sqlite", name, round(s_sql, 5)), ("pandas", name, round(s_pd, 5)),
                    ("duckdb", name, round(s_duck, 5))]
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    con.close()


if __name__ == "__main__":
    main()
