"""Build the answer file of a week: which users did each activity during that week.

Usage:
    python -m src.make_labels --week 2026-10-04 [--users submission/test_input.csv]
                              [--db data/processed/db] [--out outputs/labels]

--week is the Taiwan date of the Sunday that starts the week. The answer file has the
same format as the output file, so the course's scripts/evaluate.py can score against it.
Activities whose data is missing in GH Archive for that week are listed in a side file
<out>/truth_<week>.skip.txt (one per line), to pass to evaluate.py --skip.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.common import (ACTIVITIES, WEEK, activity_events, daily_coverage, load_db, load_users,
                        parse_week, to_output, user_lookup, week_coverage, week_name)


def week_labels(events, user_rows, week_start):
    """0/1 per user (row ids) and activity for events with week_start <= t < week_start + 7 days."""
    end = week_start + WEEK
    table = {}
    for act in ACTIVITIES:
        e = events[act]
        did = set(e.loc[(e["t"] >= week_start) & (e["t"] < end), "user_id"])
        table[act] = pd.Series([u in did for u in user_rows]).astype(int)
    return table


def build(db, week_start, github_ids, events=None, cov=None):
    """Answer frame (output format) and the list of activities to skip for this week."""
    events = events if events is not None else activity_events(db)
    cov = cov if cov is not None else daily_coverage(events, db)
    to_row, _ = user_lookup(db)
    rows = [to_row.get(g, -1) for g in github_ids]  # -1: user never seen, did nothing
    truth = to_output(github_ids, week_labels(events, rows, week_start))
    covered = week_coverage(cov, week_start)
    skip = [a for a in ACTIVITIES if not covered[a]]
    return truth, skip


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--week", required=True, help="Sunday that starts the week (Taiwan date)")
    ap.add_argument("--users", default=None, help="CSV with a UserID column (default: test users)")
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", default="outputs/labels")
    args = ap.parse_args()
    db = load_db(args.db) if args.db else load_db()
    users = load_users(args.users) if args.users else load_users()
    week_start = parse_week(args.week)
    truth, skip = build(db, week_start, users)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"truth_{week_name(week_start)}.csv"
    truth.to_csv(path, index=False)
    (out / f"truth_{week_name(week_start)}.skip.txt").write_text("".join(a + "\n" for a in skip))
    print(f"wrote {path}: {len(truth)} users")
    print("users with each activity:", {a: int(truth[a].sum()) for a in ACTIVITIES})
    print("missing data (not scored):", skip or "none")


if __name__ == "__main__":
    main()
