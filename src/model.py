"""Gradient-boosted tree model: one binary classifier per activity on user-week examples.

A training example is (user, week w): features at time w (src/features.py) and the label
"did the user do the activity during [w, w + 7 days)". For an activity, only weeks in which
GH Archive has that activity's data are used, so missing data is never learned as inactivity.

Usage:
    python -m src.model --validate --first 2026-09-20 --last 2026-11-08 [--features full]
    python -m src.model --test --out output_{studentID}.csv

--validate: for each week V, train only on weeks that end before V (labels visible before V),
            predict V, and score with the course's scoring; the baseline is scored alongside.
--test:     train on every complete week and predict the test week (2026-11-22, Taiwan time).
--features: full | no_relational | no_temporal (ablations for the report); with --gnn DIR
            also full_gnn | no_relational_gnn, which add the 16 GNN embedding columns
            (src/gnn.py), and full_gnn_except_push (GNN columns for every activity but push).
            Without _gnn in the name the GNN columns are never used.
--threshold: week | lowo | rank, how the 0/1 decision is chosen (see fit_activity).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src import baseline, make_labels
from src.common import (ACTIVITIES, TEST_WEEK_START, WEEK, activity_events, daily_coverage,
                        load_db, load_users, parse_week, to_output, user_lookup, week_coverage,
                        week_name)
from src.features import STATIC_FEATURES, build_features
from src.validate import course_scores

FIRST_TRAIN_WEEK = "2026-08-09"   # one week after the data starts, so features have history
SEED = 0


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)


def activity_feature_set(feature_set, act):
    """full_gnn_except_push: the trees of push use the features without the GNN columns."""
    if feature_set == "full_gnn_except_push":
        return "full" if act == "push" else "full_gnn"
    return feature_set


def select_columns(columns, feature_set):
    if feature_set.endswith("_gnn"):
        base = select_columns([c for c in columns if not c.startswith("gnn_")], feature_set[:-4])
        return base + [c for c in columns if c.startswith("gnn_")]
    columns = [c for c in columns if not c.startswith("gnn_")]
    if feature_set == "full":
        return list(columns)
    if feature_set == "no_relational":
        return [c for c in columns if not c.startswith("rel_")]
    if feature_set == "no_temporal":
        return [c for c in columns if c in STATIC_FEATURES]
    raise ValueError(feature_set)


def best_threshold(y, p):
    """Probability threshold with the highest F1 on (y, p)."""
    order = np.argsort(-p)
    y_sorted, p_sorted = y[order], p[order]
    tp = np.cumsum(y_sorted)
    k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum())
    i = int(np.argmax(f1))
    return float(p_sorted[i]) if y.sum() else 0.5


class Data:
    """Tables, events, coverage and a cache of features per prediction time."""

    def __init__(self, db_dir=None, gnn_dir=None):
        self.db = load_db(db_dir) if db_dir else load_db()
        self.gnn_dir = Path(gnn_dir) if gnn_dir else None
        self.events = activity_events(self.db)
        self.cov = daily_coverage(self.events, self.db)
        U = self.db["Users"]
        self.cohort = U.loc[U["is_cohort"].astype(bool), "user_id"].to_numpy()
        self.to_row, _ = user_lookup(self.db)
        self._feat = {}

    def features(self, t):
        if t not in self._feat:
            f = build_features(self.db, self.events, self.cov, self.cohort, t)
            if self.gnn_dir is not None:   # frozen GNN embeddings of the week (src/gnn.py)
                emb = pd.read_parquet(self.gnn_dir / "emb" / f"{week_name(t)}.parquet")
                f = f.join(emb[[c for c in emb.columns if c.startswith("gnn_")]])
            self._feat[t] = f
        return self._feat[t]

    def labels(self, week, visible_before):
        """0/1 frame (cohort users x activities) for the week, from rows visible before cutoff."""
        out = {}
        for a in ACTIVITIES:
            e = self.events[a]
            e = e[(e["t"] >= week) & (e["t"] < week + WEEK) & (e["row_time"] < visible_before)]
            out[a] = np.isin(self.cohort, e["user_id"].unique()).astype(int)
        return pd.DataFrame(out, index=pd.Index(self.cohort, name="user_id"))


def training_weeks(cutoff):
    w, weeks = parse_week(FIRST_TRAIN_WEEK), []
    while w + WEEK <= cutoff:
        weeks.append(w)
        w += WEEK
    return weeks


def active_count(data, act, t, rows):
    """Users (of `rows`) active in `act` during the most recent covered week before t."""
    for k in range(1, 9):
        w = t - k * WEEK
        if week_coverage(data.cov, w)[act]:
            e = data.events[act]
            e = e[(e["t"] >= w) & (e["t"] < w + WEEK) & (e["row_time"] < t)]
            return int(np.isin(rows, e["user_id"].unique()).sum())
    return 0


def best_count(y, p):
    """Number of top-ranked users to predict 1 that maximizes F1."""
    tp = np.cumsum(y[np.argsort(-p)])
    k = np.arange(1, len(y) + 1)
    return int(np.argmax(2 * tp / (k + y.sum()))) + 1 if y.sum() else 0


def fit_activity(data, act, weeks, cutoff, cols, threshold_rule="rank", holdout_weeks=4):
    """Train the classifier of one activity on the covered weeks before `cutoff`.

    The decision rule is chosen on held-out weeks (model trained without that week):
      week:  probability threshold with the best F1 on the most recent covered week
      lowo:  probability threshold with the best F1 on the last `holdout_weeks` weeks pooled
      rank:  predict the top r * (users active in the last covered week), r = median of the
             best ratio on the held-out weeks; adapts to how much data GH Archive captured
    Returns (model, rule) where rule = ("prob", threshold) or ("rank", ratio).
    """
    covered = [w for w in weeks if week_coverage(data.cov, w)[act]]

    def stack(ws):
        X = pd.concat([data.features(w)[cols] for w in ws])
        y = np.concatenate([data.labels(w, cutoff)[act].to_numpy() for w in ws])
        return X, y

    if not covered:
        return None, ("prob", 0.5), 0
    X, y = stack(covered)
    if not y.sum():
        return None, ("prob", 0.5), len(covered)
    final = make_model().fit(X, y)
    if len(covered) < 2:
        return final, ("prob", 0.5), len(covered)

    held = covered[-1:] if threshold_rule == "week" else covered[-holdout_weeks:]
    ys, ps, ratios = [], [], []
    for w in held:
        rest = [v for v in covered if v != w]
        X_tr, y_tr = stack(rest)
        if not y_tr.sum():
            continue
        X_h, y_h = stack([w])
        p = make_model().fit(X_tr, y_tr).predict_proba(X_h)[:, 1]
        ys.append(y_h); ps.append(p)
        active = active_count(data, act, w, data.cohort)
        if active:
            ratios.append(best_count(y_h, p) / active)
    if not ys:
        return final, ("prob", 0.5), len(covered)
    if threshold_rule == "rank" and ratios:
        return final, ("rank", float(np.median(ratios))), len(covered)
    return final, ("prob", best_threshold(np.concatenate(ys), np.concatenate(ps))), len(covered)


def fit_predict(data, t, github_ids, feature_set="full", threshold_rule="rank", verbose=False):
    """Train on every week that ends before t and predict the week starting at t."""
    weeks = training_weeks(t)
    rows = np.array([data.to_row.get(g, -1) for g in github_ids])
    table, info = {}, {}
    for act in ACTIVITIES:
        cols = select_columns(data.features(t).columns, activity_feature_set(feature_set, act))
        X_t = data.features(t).reindex(rows)[cols]
        model, rule, n_weeks = fit_activity(data, act, weeks, t, cols, threshold_rule)
        if model is None:
            pred = np.zeros(len(rows), dtype=int)
        else:
            p = model.predict_proba(X_t)[:, 1]
            if rule[0] == "rank":
                k = int(round(rule[1] * active_count(data, act, t, rows)))
                pred = np.zeros(len(rows), dtype=int)
                pred[np.argsort(-p)[:k]] = 1
            else:
                pred = (p >= rule[1]).astype(int)
        table[act] = pd.Series(pred)
        info[act] = {"rule": rule, "train_weeks": n_weeks, "model": model}
        if verbose:
            print(f"  {act:18s} trained on {n_weeks:2d} weeks, rule {rule[0]} {rule[1]:.3f}, "
                  f"predicted 1s {int(pred.sum())}")
    return to_output(github_ids, table), info


def validate(data, first, last, feature_sets, out, threshold_rules=("rank",)):
    scores = course_scores()
    users = load_users()
    rows = []
    w = parse_week(first)
    while w <= parse_week(last):
        truth, skip = make_labels.build(data.db, w, users, data.events, data.cov)
        scored = [a for a in ACTIVITIES if a not in skip]
        if not scored:
            w += WEEK
            continue
        preds = {"copy_last_week": baseline.build(data.db, w, users, False, data.events, data.cov)}
        for fs in feature_sets:
            for rule in threshold_rules:
                name = f"model_{fs}" + (f"_{rule}" if len(threshold_rules) > 1 else "")
                preds[name], _ = fit_predict(data, w, users, fs, rule)
        for method, pred in preds.items():
            s = scores(pred, truth, scored)
            rows.append({"week": week_name(w), "method": method, "score": s["score"],
                         "macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"],
                         "skipped": " ".join(skip), **{a: s["per_event"].get(a) for a in ACTIVITIES}})
        print(f"{week_name(w)}: " + ", ".join(f"{r['method']} {100 * r['score']:.1f}"
                                            for r in rows if r["week"] == week_name(w)))
        w += WEEK
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "model_scores.csv", index=False)
    pct = df.copy()
    for c in ["score", "macro_f1", "micro_f1"] + ACTIVITIES:
        pct[c] = (100 * pct[c]).round(1)
    print()
    print(pct.to_string(index=False))
    print("\nMean over weeks:")
    print((100 * df.groupby("method")[["score", "macro_f1", "micro_f1"] + ACTIVITIES].mean()).round(2).to_string())
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate", action="store_true")
    g.add_argument("--test", action="store_true")
    ap.add_argument("--first", default="2026-09-20")
    ap.add_argument("--last", default="2026-11-08")
    ap.add_argument("--features", nargs="+", default=["full"],
                    choices=["full", "no_relational", "no_temporal", "full_gnn",
                             "no_relational_gnn", "full_gnn_except_push"])
    ap.add_argument("--threshold", nargs="+", default=["rank"], choices=["week", "lowo", "rank"])
    ap.add_argument("--db", default=None)
    ap.add_argument("--gnn", default=None, help="folder written by src.gnn --train")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    start = time.time()
    if any("_gnn" in f for f in args.features) and not args.gnn:
        ap.error("the _gnn feature sets need --gnn DIR")
    data = Data(args.db, args.gnn)
    if args.validate:
        validate(data, args.first, args.last, args.features, Path(args.out or "outputs/validation"),
                 args.threshold)
    else:
        users = load_users()
        pred, _ = fit_predict(data, TEST_WEEK_START, users, args.features[0], args.threshold[0],
                              verbose=True)
        out = Path(args.out or "outputs/output.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out, index=False)
        print(f"wrote {out}: {len(pred)} users")
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
