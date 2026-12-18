"""Part A, Task 2: ingest the tickets from the paginated, rate-limited service (mock_api.py).

Run:  python part_a_ingest.py   -> writes outputs/ingest_report.json
fetch_all() is also imported by part_a_clean.py so the clean tickets come from the same code path.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


def _auth_headers():
    # The token is read from the environment; the public demo-key is the only default.
    # It is never printed, logged or written to any file.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch every page until the first empty page. Returns (rows, stats).

    - 429: wait Retry-After seconds (read by exactly that key) or 1, 2, 4, ... and retry the same page.
    - Timeout: wait 1, 2, 4, ... and retry the same page.
    - 5 consecutive failures on one page: raise.
    - 400 / 401: raise RuntimeError at once, no retry.
    Every wait goes through the injected sleep() and is recorded in stats.
    """
    if headers is None:
        headers = _auth_headers()
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
             "simulated_wait_seconds": 0.0, "waits": []}
    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("page %d failed %d times in a row" % (page, failures))
                wait = 2 ** (failures - 1)
                stats["waits"].append(wait)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if resp.status_code in (400, 401):
                raise RuntimeError("HTTP %d from ticket service (not retried)" % resp.status_code)
            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("page %d failed %d times in a row" % (page, failures))
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
                stats["waits"].append(wait)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if not resp.ok:
                raise RuntimeError("HTTP %d from ticket service" % resp.status_code)
            break
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        stats["pages_with_data"] += 1
        page += 1
    return rows, stats


def dedupe(rows):
    """Drop repeated ticket_id values, keeping the first occurrence."""
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def auth_failure_check():
    """Call a fresh API once without the Authorization header through the same error handling."""
    api = MockTicketAPI()
    try:
        fetch_all(api, sleep=lambda s: None, headers={})
    except RuntimeError as e:
        status = int(str(e).split("HTTP ")[1].split()[0])
        return status, api.calls > 1          # retried only if more than one call was made
    return None, False


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique = dedupe(rows)
    status, retried = auth_failure_check()
    wait = stats["simulated_wait_seconds"]
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique), "api_calls": stats["api_calls"],
              "pages_with_data": stats["pages_with_data"], "rate_limited_429": stats["rate_limited_429"],
              "timeouts": stats["timeouts"], "simulated_wait_seconds": int(wait) if wait == int(wait) else wait,
              "auth_failure_status": status, "auth_failure_retried": retried}
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
