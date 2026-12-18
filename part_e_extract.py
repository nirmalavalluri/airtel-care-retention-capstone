"""Part E1: validated ticket extraction with retry-with-feedback, measured at max_attempts 1, 2 and 3.

Run after part_a_clean.py:  python part_e_extract.py
Writes outputs/extraction_tradeoff.csv, extraction_results.csv, prompt_cleaning.json, extraction_quality.json.
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_SIZE = 300
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts, log_prompt=None):
    """Return dict(status, attempts, failure_reason, result). Never repairs a reply; retries with feedback."""
    feedback = ""
    reason = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        if log_prompt is not None:
            log_prompt(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            reason = "parse"
            feedback = "Your previous response was invalid: it was not a single JSON object (%s). " \
                       "Reply with the JSON object only, no code fence and no prose." % type(e).__name__
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None}


def load_sample():
    t = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE_SIZE).reset_index(drop=True)
    t["clean_text"] = t["text"].map(clean_for_prompt)
    return t


def run(sample, max_attempts):
    prompt_chars = [0]

    def log(p):
        prompt_chars[0] += len(p)

    outcomes = [extract(r.ticket_id, r.clean_text, max_attempts, log) for r in sample.itertuples()]
    return outcomes, prompt_chars[0]


def main():
    os.makedirs("outputs", exist_ok=True)
    sample = load_sample()

    rows, results_at_2 = [], None
    for m in (1, 2, 3):
        outcomes, chars = run(sample, m)
        accepted = sum(o["status"] == "accepted" for o in outcomes)
        calls = sum(o["attempts"] for o in outcomes)          # a rejected ticket counts max_attempts calls
        rows.append({"max_attempts": m, "accepted": accepted, "rejected": len(outcomes) - accepted,
                     "mean_attempts": round(calls / len(outcomes), 4), "prompt_chars": chars})
        if m == 2:
            results_at_2 = outcomes
    pd.DataFrame(rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    res = pd.DataFrame([{"ticket_id": tid, "status": o["status"], "attempts": o["attempts"],
                         "failure_reason": o["failure_reason"],
                         "issue_type": o["result"]["issue_type"] if o["result"] else "",
                         "urgency": o["result"]["urgency"] if o["result"] else ""}
                        for tid, o in zip(sample["ticket_id"], results_at_2)])
    res.to_csv("outputs/extraction_results.csv", index=False)

    before, after = int(sample["text"].str.len().sum()), int(sample["clean_text"].str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    acc = res[res["status"] == "accepted"].merge(sample[["ticket_id", "category"]], on="ticket_id")
    agree = (acc["issue_type"] == acc["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(acc), "issue_type_agreement": round(float(agree), 4)}, f, indent=2)


if __name__ == "__main__":
    main()
