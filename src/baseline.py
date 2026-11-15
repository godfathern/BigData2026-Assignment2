"""Copy-last-week baseline: predict 1 for an activity if the user did it in the 7 days
before the prediction time.

Usage:
    python -m src.baseline --week 2026-10-04 [--fallback] [--out outputs/baseline]
    python -m src.baseline --test --out output_{studentID}.csv     # the real test week

Only rows visible before the prediction time are used: a row counts only if its row time
(SCHEMA.md) is before the start of the predicted week.

--fallback: when GH Archive is missing an activity in the last week, copy the most recent
earlier week that has that activity's data instead (looking back up to 8 weeks).
"""
import argparse
from pathlib import Path

import pandas as pd

from src.common import (ACTIVITIES, TEST_WEEK_START, WEEK, activity_events, daily_coverage,
                        load_db, load_users, parse_week, to_output, user_lookup, week_coverage,
                        week_name)

MAX_LOOKBACK_WEEKS = 8


def predict(events, cov, user_rows, t, fallback=False):
    """0/1 per user (row ids) and activity, using only events visible before time t."""
    table = {}
    for act in ACTIVITIES:
        e = events[act]
        e = e[e["row_time"] < t]
        src = t - WEEK
        if fallback:
            for k in range(1, MAX_LOOKBACK_WEEKS + 1):
                if week_coverage(cov, t - k * WEEK)[act]:
                    src = t - k * WEEK
                    break
        did = set(e.loc[(e["t"] >= src) & (e["t"] < src + WEEK), "user_id"])
        table[act] = pd.Series([u in did for u in user_rows]).astype(int)
    return table


def build(db, t, github_ids, fallback=False, events=None, cov=None):
    events = events if events is not None else activity_events(db)
    cov = cov if cov is not None else daily_coverage(events, db)
    to_row, _ = user_lookup(db)
    rows = [to_row.get(g, -1) for g in github_ids]
    return to_output(github_ids, predict(events, cov, rows, t, fallback))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--week", help="Sunday that starts the predicted week (Taiwan date)")
    g.add_argument("--test", action="store_true", help="predict the test week 2026-11-22")
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--users", default=None, help="CSV with a UserID column (default: test users)")
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", default="outputs/baseline",
                    help="output folder, or a .csv file name")
    args = ap.parse_args()
    db = load_db(args.db) if args.db else load_db()
    users = load_users(args.users) if args.users else load_users()
    t = TEST_WEEK_START if args.test else parse_week(args.week)
    pred = build(db, t, users, args.fallback)
    out = Path(args.out)
    if out.suffix != ".csv":
        out.mkdir(parents=True, exist_ok=True)
        out = out / f"pred_{week_name(t)}{'_fallback' if args.fallback else ''}.csv"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out, index=False)
    print(f"wrote {out}: {len(pred)} users")
    print("predicted 1s:", {a: int(pred[a].sum()) for a in ACTIVITIES})


if __name__ == "__main__":
    main()
