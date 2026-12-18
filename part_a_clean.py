"""Part A, Tasks 3-6: audit the raw subscribers, validate against the schema, clean all three sources,
and measure the cost of the imputation choice.

Run after part_a_ingest.py:  python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and outputs/audit_report.csv,
validation_report.csv, rejected_rows.csv, clean_log.json, imputation_experiment.csv.
"""
import hashlib
import json
import os
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import dedupe, fetch_all
from schema_check import SCHEMA, validate_record

RAW = "data/raw_subscribers.csv"
MISSING = {"", "NA", "null", "None"}
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
               "resolution_hours", "text"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def known_plans():
    return set(pd.read_csv("data/plans.csv", dtype=str)["plan_id"])


# --------------------------------------------------------------------------- Task 3: audit
def is_missing_series(s):
    return s.str.strip().isin(MISSING)


def audit(raw, plans):
    num = lambda c: pd.to_numeric(raw[c].str.strip(), errors="coerce")
    tenure, charges, total = num("tenure_months"), num("monthly_charges_inr"), num("total_billed_inr")
    in_range = tenure.between(1, 72)
    positive = charges > 0
    ok = in_range & positive
    mismatch = (total[ok] != tenure[ok] * charges[ok]).sum()
    dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    plan = raw["plan_id"].str.strip()
    no_exact = raw.drop_duplicates()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(is_missing_series(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing_series(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing_series(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing_series(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~in_range).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~positive).sum())),
        ("billing_total_mismatch", int(mismatch)),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int(((plan != "") & ~plan.isin(plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# --------------------------------------------------------------------------- Task 4: validation report
def validation_rows(df, stage):
    counts, bad_rows = Counter(), 0
    for rec in df.astype(str).to_dict("records"):
        problems = validate_record(rec, SCHEMA)
        counts.update(problems)
        bad_rows += bool(problems)
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# --------------------------------------------------------------------------- Task 5: cleaning steps
def step_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].map(lambda v: re.sub(r"\s+", " ", v.strip()))
    return df


def step_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].where(~df[c].isin(MISSING), np.nan)
    return df


def step_standardise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def step_dedupe(df, log):
    n0 = len(df)
    df = df.drop_duplicates(keep="first")
    log["exact_duplicates_dropped"] = n0 - len(df)
    n1 = len(df)
    df = df.reset_index(drop=True)
    df["_pos"] = np.arange(len(df))
    df = df.sort_values(["last_updated", "_pos"], kind="stable")       # latest date last; ties: later in file last
    df = df.drop_duplicates("subscriber_id", keep="last").sort_values("_pos").drop(columns="_pos")
    log["stale_key_duplicates_dropped"] = n1 - len(df)
    return df.reset_index(drop=True)


def step_reject_plans(df, plans, rejected):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans)
    for sid in df.loc[missing, "subscriber_id"]:
        rejected.append(("subscriber", sid, "missing_plan_id"))
    for sid in df.loc[unknown, "subscriber_id"]:
        rejected.append(("subscriber", sid, "unknown_plan_id"))
    return df[~missing & ~unknown].reset_index(drop=True)


def step_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()                 # missing in the raw file
    bad_tenure = ~df["tenure_months"].between(1, 72) & df["tenure_months"].notna()
    bad_charges = (df["monthly_charges_inr"] <= 0) & df["monthly_charges_inr"].notna()
    df.loc[bad_tenure, "tenure_months"] = np.nan
    df.loc[bad_charges, "monthly_charges_inr"] = np.nan
    df["tenure_months_imputed"] |= bad_tenure             # made missing by the range rule
    df["monthly_charges_inr_imputed"] |= bad_charges
    return df


def step_impute(df):
    df = df.copy()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step_billing(df):
    df = df.copy()
    trusted = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = trusted & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def step_finalise(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    if (df["monthly_charges_inr"] == df["monthly_charges_inr"].round()).all():
        df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df[OUT_COLS]


def clean_subscribers():
    """Every rule in order, on copies; returns (clean_df, log, rejected)."""
    log, rejected = {}, []
    plans = known_plans()
    df = read_raw()
    df = step_trim(df)
    df = step_missing(df)
    df = step_standardise(df)
    df = step_dedupe(df, log)
    df = step_reject_plans(df, plans, rejected)
    df = step_numeric(df)
    df = step_impute(df)
    df = step_dates(df)
    df = step_billing(df)
    log["rejected_subscribers"] = len(rejected)
    log["imputed_tenure_months"] = int(df["tenure_months_imputed"].sum())
    log["imputed_monthly_charges_inr"] = int(df["monthly_charges_inr_imputed"].sum())
    log["imputed_support_calls_30d"] = int(df["support_calls_30d_imputed"].sum())
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    log["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())
    return step_finalise(df), log, rejected


def clean_tickets(valid_ids, rejected):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t = pd.DataFrame(dedupe(rows), columns=TICKET_COLS)
    orphan = ~t["subscriber_id"].isin(valid_ids)
    for tid in t.loc[orphan, "ticket_id"]:
        rejected.append(("ticket", tid, "orphan_subscriber"))
    t = t[~orphan].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return t.sort_values("ticket_id").reset_index(drop=True)


def clean_usage(valid_ids, rejected):
    u = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan = ~u["subscriber_id"].isin(valid_ids)
    for _, r in u[orphan].iterrows():
        rejected.append(("monthly_usage", "%s|%s" % (r["subscriber_id"], r["month"]), "orphan_subscriber"))
    return u[~orphan].reset_index(drop=True)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def full_run():
    subs, log, rejected = clean_subscribers()
    os.makedirs("data/clean", exist_ok=True)
    subs.to_csv("data/clean/subscribers.csv", index=False)
    ids = set(subs["subscriber_id"])
    tickets = clean_tickets(ids, rejected)
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage = clean_usage(ids, rejected)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)
    log["subscribers_out"] = len(subs)
    log["tickets_out"] = len(tickets)
    log["usage_rows_out"] = len(usage)
    log["rejected_tickets"] = sum(1 for r in rejected if r[0] == "ticket")
    log["rejected_usage_rows"] = sum(1 for r in rejected if r[0] == "monthly_usage")
    return subs, log, rejected


# --------------------------------------------------------------------------- Task 6: imputation experiment
def imputation_experiment(subs):
    known = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(known)
    rng = random.Random(7)
    hidden = rng.sample(range(n), 200)
    mask = np.zeros(n, dtype=bool)
    mask[hidden] = True
    train, test = known[~mask], known[mask]
    truth = test["monthly_charges_inr"].astype(float)
    plan_med = train.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {"global_mean": pd.Series(train["monthly_charges_inr"].mean(), index=test.index),
             "global_median": pd.Series(train["monthly_charges_inr"].median(), index=test.index),
             "plan_median": test["plan_id"].map(plan_med)}
    rows = [(k, round(float((p - truth).abs().mean()), 2)) for k, p in preds.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    raw = read_raw()
    audit(raw, known_plans()).to_csv("outputs/audit_report.csv", index=False)

    subs, log, rejected = full_run()
    h1 = sha256("data/clean/subscribers.csv")
    subs, log, rejected = full_run()                       # second full run: must be byte-identical
    h2 = sha256("data/clean/subscribers.csv")
    log["sha256_run1"], log["sha256_run2"] = h1, h2

    val = validation_rows(raw, "raw") + validation_rows(subs[list(SCHEMA)].astype(str), "clean")
    pd.DataFrame(val, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    imputation_experiment(subs).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
