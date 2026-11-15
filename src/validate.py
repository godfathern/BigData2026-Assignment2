"""Score a predictor on past weeks with the course's scoring (scripts/evaluate.py).

Usage:
    python -m src.validate [--first 2026-09-06] [--last 2026-11-08] [--out outputs/validation]

For each week it builds the answers, runs the copy-last-week baseline (plain and with
--fallback), skips the activities whose data is missing that week, and writes one row per
(week, method) to <out>/scores.csv. It also writes the answer and prediction files, so any
week can be re-checked with:
    python scripts/evaluate.py --pred <pred.csv> --truth <truth.csv> --skip <activities>
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from src import baseline, make_labels
from src.common import (ACTIVITIES, ROOT, WEEK, activity_events, daily_coverage, load_db,
                        load_users, parse_week, week_name)


def course_scores():
    """The scores() function of the course's scripts/evaluate.py, so results match it exactly."""
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.scores


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--first", default="2026-09-06", help="first week (Sunday, Taiwan date)")
    ap.add_argument("--last", default="2026-11-08", help="last week (Sunday, Taiwan date)")
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", default="outputs/validation")
    args = ap.parse_args()

    scores = course_scores()
    db = load_db(args.db) if args.db else load_db()
    users = load_users()
    events = activity_events(db)
    cov = daily_coverage(events, db)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    methods = {"copy_last_week": False, "copy_last_covered_week": True}
    rows = []
    w, last = parse_week(args.first), parse_week(args.last)
    while w <= last:
        name = week_name(w)
        truth, skip = make_labels.build(db, w, users, events, cov)
        truth.to_csv(out / f"truth_{name}.csv", index=False)
        scored = [a for a in ACTIVITIES if a not in skip]
        for method, fallback in methods.items():
            pred = baseline.build(db, w, users, fallback, events, cov)
            pred.to_csv(out / f"pred_{name}_{method}.csv", index=False)
            if not scored:
                continue
            s = scores(pred, truth, scored)
            rows.append({"week": name, "method": method, "score": s["score"],
                         "macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"],
                         "skipped": " ".join(skip),
                         **{a: s["per_event"].get(a) for a in ACTIVITIES}})
        w += WEEK

    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    pct = df.copy()
    for c in ["score", "macro_f1", "micro_f1"] + ACTIVITIES:
        pct[c] = (100 * pct[c]).round(1)
    print(pct.to_string(index=False))
    print("\nMean over weeks:")
    print((100 * df.groupby("method")[["score", "macro_f1", "micro_f1"]].mean()).round(2).to_string())


if __name__ == "__main__":
    main()
