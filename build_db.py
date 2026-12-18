"""Part B, Tasks 1-2: build data/care.db from the clean files and prove that the constraints work.

Run after part_a_clean.py:  python build_db.py
Writes outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
SUB_DB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
               "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
               "retention_offer_declined", "churned"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")      # foreign keys are only enforced when this runs
    return con


def none_if_blank(df):
    return df.astype(object).where(df.notna() & (df.astype(str) != ""), None)


def load(con):
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    subs = subs[SUB_DB_COLS].copy()
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    subs = none_if_blank(subs)
    tickets = none_if_blank(pd.read_csv("data/clean/tickets.csv"))
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    def insert(table, df):
        cols = ",".join(df.columns)
        marks = ",".join("?" * len(df.columns))
        con.executemany("INSERT INTO %s (%s) VALUES (%s)" % (table, cols, marks),
                        df.astype(object).where(df.notna(), None).values.tolist())

    insert("plans", plans)            # parents first, so every foreign key resolves
    insert("agents", agents)
    insert("subscribers", subs)
    insert("tickets", tickets)
    insert("monthly_usage", usage)
    con.commit()


def counts(con):
    rows = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0])
            for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]]
    return pd.DataFrame(rows, columns=["table", "rows"])


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0002'").fetchone()[0]
    sub_sql = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
               "monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) "
               "VALUES (?, ?, ?, 'Delhi', ?, 'one-year', 12, 499, 0, 1, 0, 0)")
    tests = {
        "fk_unknown_plan": (sub_sql, ("S9001", "Test User", "9000000001", "P99")),
        "pk_duplicate": (sub_sql, ("S0001", "Test User", "9000000002", "P01")),
        "unique_phone": (sub_sql, ("S9003", "Test User", existing_phone, "P01")),
        "not_null_name": (sub_sql, ("S9004", None, "9000000004", "P01")),
        "fk_unknown_subscriber": ("INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, "
                                  "priority, city, agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', "
                                  "'2026-10-01 10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 5.0, 'test')", ()),
    }
    rows = []
    for name, (sql, params) in tests.items():
        try:
            con.execute(sql, params)
            rows.append((name, False, "no error raised"))
        except sqlite3.IntegrityError as e:
            rows.append((name, True, str(e)))
        con.rollback()

    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9005', 'Default Test', '9000000005', 'Pune', 'P01', 'one-year', 12, 299, 0, 0, 0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9005'").fetchone()
    rows.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    con.rollback()
    return pd.DataFrame(rows, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    load(con)
    before = counts(con)
    tests = constraint_tests(con)
    after = counts(con)
    assert before.equals(after), "a constraint test insert was not rolled back"
    after.to_csv("outputs/db_counts.csv", index=False)
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    con.close()
    print(after.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
