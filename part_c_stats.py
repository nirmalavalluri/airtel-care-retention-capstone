"""Part C: statistical evidence on the clean tickets and the agents file.

Run after part_a_clean.py:  python part_c_stats.py
Writes outputs/descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv and error_rates.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv")
    return t[t["resolution_hours"].notna()].reset_index(drop=True)


def one_sample_t(x, mu0):
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = (x.mean() - mu0) / (x.std(ddof=1) / np.sqrt(n))
    return t, n - 1


def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


# ------------------------------------------------------------------ Task 1
def descriptives(h):
    rows = [("n", len(h)), ("mean", h.mean()), ("median", h.median()), ("std_sample", h.std(ddof=1)),
            ("std_population", h.std(ddof=0)), ("skew", h.skew()), ("q1", h.quantile(0.25)),
            ("q3", h.quantile(0.75))]
    out = [(m, int(v) if m == "n" else round(float(v), 4)) for m, v in rows]
    return pd.DataFrame(out, columns=["metric", "value"], dtype=object)


def outliers(h):
    q1, q3 = h.quantile(0.25), h.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((h > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (h - h.mean()) / h.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


# ------------------------------------------------------------------ Task 2
def city_tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    s = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0)
    return 0.5 * (s - p).abs().sum()


def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = [(m, len(s), round(abs(s["resolution_hours"].mean() - pop_mean), 4), round(city_tvd(s, df), 4))
            for m, s in samples.items()]
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(h):
    values = h.to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    emp = means.std(ddof=1)
    theo = values.std(ddof=0) / np.sqrt(50)
    return {"empirical_sd_of_means": round(float(emp), 4), "theoretical_se": round(float(theo), 4),
            "ratio": round(float(emp / theo), 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
            "skew_of_population": round(float(h.skew()), 4)}


# ------------------------------------------------------------------ Task 3
def hypothesis_tests(df, agents):
    h = df["resolution_hours"]
    rows = []

    t, dof = one_sample_t(h, 24)
    p = 2 * stats.t.sf(abs(t), dof)
    rows.append(("T1", "one-sample t: mean resolution hours = 24", t, dof, p))

    weekday = pd.to_datetime(df["created_at"]).dt.dayofweek < 5
    a, b = h[weekday].to_numpy(), h[~weekday].to_numpy()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = (a.mean() - b.mean()) / se
    dof = len(a) + len(b) - 2
    p = 2 * stats.t.sf(abs(t), dof)
    rows.append(("T2", "two-sample t: weekday vs weekend mean resolution hours", t, dof, p))

    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t, dof = one_sample_t(d, 0)
    p = 2 * stats.t.sf(abs(t), dof)
    rows.append(("T3", "paired t: agent hours before - after training = 0", t, dof, p))

    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f, p = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: equal mean hours in 4 metro cities (df between groups)", f,
                 len(groups) - 1, p))

    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square independence: city x channel in 4 metro cities", chi2, dof, p))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out["df"] = out["df"].astype(int)
    out["decision"] = out["p_value"].map(decision)
    return out


# ------------------------------------------------------------------ Task 4
def confidence_intervals(df):
    rows = []
    for c in METROS:
        x = df.loc[df["city"] == c, "resolution_hours"].to_numpy()
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, round(m, 2), round(m - half, 2), round(m + half, 2)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(h, studies=2000):
    values = h.to_numpy()
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)                    # fresh generator for every scenario
        crit = stats.t.ppf(0.975, n - 1)
        rejections = 0
        for _ in range(studies):
            x = rng.choice(pop, size=n, replace=True)
            t = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
            rejections += abs(t) > crit
        rows.append((true_mean, n, rejections / studies))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def supporting_details(df, agents):
    """Group means behind T2-T5, written so the README can cite them from a file."""
    h = df["resolution_hours"]
    weekday = pd.to_datetime(df["created_at"]).dt.dayofweek < 5
    d = agents["hours_before"] - agents["hours_after"]
    rows = [("T2", "weekday", int(weekday.sum()), h[weekday].mean()),
            ("T2", "weekend", int((~weekday).sum()), h[~weekday].mean()),
            ("T3", "agents_hours_before", len(agents), agents["hours_before"].mean()),
            ("T3", "agents_hours_after", len(agents), agents["hours_after"].mean()),
            ("T3", "mean_difference_before_minus_after", len(agents), d.mean())]
    metro = df[df["city"].isin(METROS)]
    rows += [("T4", c, int((metro["city"] == c).sum()), metro.loc[metro["city"] == c, "resolution_hours"].mean())
             for c in METROS]
    details = pd.DataFrame(rows, columns=["test_id", "group", "n", "mean_hours"]).round({"mean_hours": 2})
    mix = (pd.crosstab(metro["city"], metro["channel"], normalize="index").round(3).reset_index())
    return details, mix


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    h = df["resolution_hours"]
    agents = pd.read_csv("data/agents.csv")
    descriptives(h).to_csv("outputs/descriptives.csv", index=False)
    outliers(h).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(h), f, indent=2)
    hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    details, mix = supporting_details(df, agents)
    details.to_csv("outputs/test_group_means.csv", index=False)
    mix.to_csv("outputs/city_channel_mix.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(h).to_csv("outputs/error_rates.csv", index=False)


if __name__ == "__main__":
    main()
