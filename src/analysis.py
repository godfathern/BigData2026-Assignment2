"""Feature-group importance for the report: how much ranking quality (ROC AUC) drops on a
held-out week when the columns of one feature group are shuffled together.

Usage:
    python -m src.analysis --week 2026-10-18 [--repeats 3] [--out outputs/analysis]

The model of each activity is trained on the covered weeks before --week, as in validation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.common import ACTIVITIES, WEEK, parse_week, week_coverage, week_name
from src.model import Data, make_model, training_weeks

GROUPS = {
    "own: last 1-2 weeks": lambda c: c.startswith("own_n_") and (c.endswith("_7d") or c.endswith("_14d")),
    "own: last 4-8 weeks and lifetime": lambda c: c.startswith("own_n_") and (
        c.endswith("_28d") or c.endswith("_56d") or c.endswith("_all")),
    "own: recency, decay, active days/weeks": lambda c: c.startswith(
        ("own_days_since", "own_decay", "own_active_days", "own_active_weeks")),
    "own: coverage-aware rates": lambda c: c.endswith(("_per_covered_week", "_last_covered_week")),
    "all activities together": lambda c: c.startswith("tot_"),
    "rel: repositories and co-workers": lambda c: c.startswith(("rel_n_repos", "rel_others", "rel_active")),
    "rel: owned repositories": lambda c: c.startswith(("rel_n_owned", "rel_others_in_owned")),
    "rel: open PRs/issues, assignments": lambda c: c.startswith(("rel_open", "rel_merged", "rel_assigned")),
    "rel: feedback received": lambda c: c.startswith("rel_feedback"),
    "GH Archive coverage": lambda c: c.startswith("cov_"),
    "time in data": lambda c: c.startswith("acct_"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--week", default="2026-10-18")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()
    data, t = Data(), parse_week(args.week)
    cols = list(data.features(t).columns)
    groups = {g: [c for c in cols if rule(c)] for g, rule in GROUPS.items()}
    X_t = data.features(t)
    truth = data.labels(t, t + 10 * WEEK)
    rng = np.random.default_rng(0)
    rows = []
    for act in ACTIVITIES:
        if not week_coverage(data.cov, t)[act]:
            continue
        weeks = [w for w in training_weeks(t) if week_coverage(data.cov, w)[act]]
        X = pd.concat([data.features(w)[cols] for w in weeks])
        y = np.concatenate([data.labels(w, t)[act].to_numpy() for w in weeks])
        model = make_model().fit(X, y)
        y_t = truth[act].to_numpy()
        base = roc_auc_score(y_t, model.predict_proba(X_t[cols])[:, 1])
        rows.append({"activity": act, "group": "(AUC with all features)", "value": base})
        for g, gcols in groups.items():
            drops = []
            for _ in range(args.repeats):
                Xp = X_t[cols].copy()
                perm = rng.permutation(len(Xp))
                Xp[gcols] = Xp[gcols].to_numpy()[perm]
                drops.append(base - roc_auc_score(y_t, model.predict_proba(Xp)[:, 1]))
            rows.append({"activity": act, "group": g, "value": float(np.mean(drops))})
    df = pd.DataFrame(rows)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    table = df.pivot(index="group", columns="activity", values="value")
    table = table[[a for a in ACTIVITIES if a in table.columns]]
    table.to_csv(out / f"group_importance_{week_name(t)}.csv")
    print(f"AUC drop when a feature group is shuffled (week {week_name(t)}):")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
