"""Part E5: who should the care team call first? Two queues of 25 tickets compared on churn.

Run after part_d_model.py and part_e_extract.py:  python part_e_queue.py
Writes outputs/priority_queue.csv (risk-aware order) and outputs/queue_evaluation.json.
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def build():
    res = pd.read_csv("outputs/extraction_results.csv")
    acc = res[res["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    df = acc.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["u"] = df["urgency"].map(URGENCY_ORDER)
    df["b"] = df["risk_band"].map(BAND_ORDER)
    return df


def main():
    os.makedirs("outputs", exist_ok=True)
    df = build()
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]
    churned = dict(zip(features["subscriber_id"], features["churned"]))

    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    def rate(q):
        subs = q["subscriber_id"].unique()
        return len(subs), sum(churned[s] for s in subs) / len(subs)

    base = float(features["churned"].mean())
    n_u, r_u = rate(urgency_only)
    n_r, r_r = rate(risk_aware)
    out = {"base_churn_rate": round(base, 4),
           "urgency_only_distinct_subscribers": n_u, "urgency_only_churn_rate": round(r_u, 4),
           "risk_aware_distinct_subscribers": n_r, "risk_aware_churn_rate": round(r_r, 4),
           "risk_aware_lift": round(r_r / base, 2),
           "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
