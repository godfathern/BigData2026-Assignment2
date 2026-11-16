"""Graph neural network on the relational entity graph, used as extra features for the trees.

At each prediction time t (a week start) the 8 tables become one heterogeneous graph, built
only from rows visible before t (row time < t):

  nodes   user (its ~120 features from src/features.py), repo, pr, issue
  edges   user -opens-> pr, user -reviews-> pr, user -review_comments-> pr, user -opens-> issue,
          user -comments-> issue, user -pushes-> repo, pr -in-> repo, issue -in-> repo,
          and the reverse of each one; only actions of the last 56 days.
  edge    time encoding: age of the most recent action (days / 56), exp(-age / 7) and the
  features number of actions between the two nodes (log)

Two message-passing layers (mean over the neighbors of each relation, one weight matrix per
relation) give each user a 64-number state, reduced to a 16-number embedding and then to 6
probabilities, one per activity. Training is multi-task binary cross-entropy on the weeks
2026-08-09 to 2026-09-13 (labels end before the first validation week, 2026-09-20), only for
activities that GH Archive covers that week.

The cohort is split into 2 folds of users; the model trained on one fold gives the embeddings
of the other fold, so no user's embedding comes from a model that saw that user's labels.
The models are then frozen and embed every week up to the test week. src/model.py --gnn adds
the 16 numbers (columns gnn_0 .. gnn_15) to the features of the trees.

Training uses 1 CPU thread: PyTorch's multi-threaded scatter-add sums in a varying order,
and over 80 epochs those last-digit differences give a different model. With 1 thread the
run is exactly reproducible.

Usage (needs PyTorch, CPU only):
    python -m src.gnn --train --out outputs/gnn        # graphs, training, embeddings
    python -m src.gnn --evaluate --out outputs/gnn     # the GNN alone on the validation weeks
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import make_labels
from src.common import (ACTIVITIES, TEST_WEEK_START, WEEK, activity_events, daily_coverage,
                        load_db, load_users, parse_week, user_lookup, week_coverage, week_name)
from src.features import build_features

DAY = pd.Timedelta(days=1)
EDGE_WINDOW = 56            # days of actions that become edges
FIRST_WEEK = "2026-08-09"   # first snapshot (one week of history before it)
LAST_TRAIN_WEEK = "2026-09-13"
HIDDEN, EMB = 64, 16
EPOCHS, LR, WEIGHT_DECAY, DROPOUT = 80, 3e-3, 1e-4, 0.2
SEED = 0


# ---------------------------------------------------------------- graph of one snapshot

def _edges(src, dst, when, t):
    """Multi-edges -> one edge per (src, dst) with [age/56, decay, log count]."""
    d = pd.DataFrame({"s": src, "d": dst, "age": (t - when) / DAY}).dropna()
    d = d.groupby(["s", "d"]).agg(age=("age", "min"), n=("age", "size")).reset_index()
    feat = np.stack([d["age"] / EDGE_WINDOW, np.exp(-d["age"] / 7.0), np.log1p(d["n"])], 1)
    return (np.stack([d["s"].to_numpy(np.int64), d["d"].to_numpy(np.int64)]),
            feat.astype(np.float32))


def _user_matrix(feat):
    """log-scale the features; 'days since' that never happened become 365."""
    x = feat.copy()
    for c in x.columns:
        if "days_since" in c:
            x[c] = x[c].fillna(365.0)
    x = x.fillna(0.0)
    return np.sign(x.to_numpy()) * np.log1p(np.abs(x.to_numpy()))


def build_graph(db, events, cov, t):
    """Heterogeneous graph at time t: node features and edges, from rows visible before t."""
    lo = t - EDGE_WINDOW * DAY
    U, R = db["Users"], db["Repositories"]
    pr, iss = db["PullRequests"], db["Issues"]
    n = {"user": len(U), "repo": len(R), "pr": len(pr), "issue": len(iss)}

    def recent(df, tcol, vcol):
        return df[(df[vcol] < t) & (df[tcol] < t) & (df[tcol] >= lo)]

    rels = {}
    p = recent(pr, "created_at", "first_seen_at").dropna(subset=["author_id"])
    rels["opens_pr"] = ("user", "pr", *_edges(p["author_id"], p["pr_id"], p["created_at"], t))
    i = recent(iss[~iss["is_pull_request"].astype(bool)], "created_at", "first_seen_at")
    i = i.dropna(subset=["author_id"])
    rels["opens_issue"] = ("user", "issue", *_edges(i["author_id"], i["issue_id"], i["created_at"], t))
    c = recent(db["IssueComments"], "created_at", "created_at").dropna(subset=["author_id"])
    rels["comments"] = ("user", "issue", *_edges(c["author_id"], c["issue_id"], c["created_at"], t))
    r = recent(db["PRReviews"], "submitted_at", "first_seen_at").dropna(subset=["reviewer_id"])
    rels["reviews"] = ("user", "pr", *_edges(r["reviewer_id"], r["pr_id"], r["submitted_at"], t))
    rc = recent(db["PRReviewComments"], "created_at", "created_at").dropna(subset=["author_id"])
    rels["review_comments"] = ("user", "pr", *_edges(rc["author_id"], rc["pr_id"], rc["created_at"], t))
    pu = recent(db["Pushes"], "created_at", "created_at").dropna(subset=["user_id"])
    rels["pushes"] = ("user", "repo", *_edges(pu["user_id"], pu["repo_id"], pu["created_at"], t))
    # PRs and issues that have an edge belong to their repository
    prs = np.unique(np.concatenate([rels[k][2][1] for k in ("opens_pr", "reviews", "review_comments")]))
    pp = pr.set_index("pr_id").loc[prs].reset_index()
    rels["pr_in"] = ("pr", "repo", *_edges(pp["pr_id"], pp["repo_id"], pp["created_at"], t))
    issues = np.unique(np.concatenate([rels[k][2][1] for k in ("opens_issue", "comments")]))
    ii = iss.set_index("issue_id").loc[issues].reset_index()
    rels["issue_in"] = ("issue", "repo", *_edges(ii["issue_id"], ii["repo_id"], ii["created_at"], t))

    # node features
    x = {"user": _user_matrix(build_features(db, events, cov, U["user_id"].to_numpy(), t))}
    rf = []
    for a in ACTIVITIES:
        e = events[a]
        e = e[(e["row_time"] < t) & (e["t"] < t)].dropna(subset=["repo_id"])
        for days in (7, 28):
            w = e[e["t"] >= t - days * DAY]
            rf.append(w.groupby("repo_id").size().reindex(range(n["repo"]), fill_value=0).to_numpy())
    e28 = pd.concat([events[a][["user_id", "repo_id", "t", "row_time"]] for a in ACTIVITIES])
    e28 = e28[(e28["row_time"] < t) & (e28["t"] < t) & (e28["t"] >= t - 28 * DAY)]
    rf.append(e28.groupby("repo_id")["user_id"].nunique().reindex(range(n["repo"]), fill_value=0).to_numpy())
    x["repo"] = np.log1p(np.stack(rf, 1).astype(float))
    seen = pr["first_seen_at"] < t
    x["pr"] = np.stack([np.log1p(((t - pr["created_at"]) / DAY).clip(lower=0).fillna(0)) * seen,
                        (pr["merged_at"] < t).astype(float), (pr["closed_at"] < t).astype(float),
                        pr["draft"].fillna(False).astype(float) * seen,
                        pr["is_cross_repo"].fillna(False).astype(float) * seen], 1)
    seen = iss["first_seen_at"] < t
    x["issue"] = np.stack([np.log1p(((t - iss["created_at"]) / DAY).clip(lower=0).fillna(0)) * seen,
                           (iss["closed_at"] < t).astype(float),
                           iss["is_pull_request"].astype(float) * seen,
                           np.log1p(iss["num_labels"].fillna(0).astype(float)) * seen], 1)
    return {"x": {k: torch.tensor(np.asarray(v, dtype=np.float32)) for k, v in x.items()},
            "rels": {k: (s, d, torch.tensor(ei), torch.tensor(ef)) for k, (s, d, ei, ef) in rels.items()},
            "n": n}


# ---------------------------------------------------------------- model

class HeteroLayer(nn.Module):
    """h'(v) = ReLU(LayerNorm(W_self h(v) + sum over relations r of mean over neighbors u of
    W_r [h(u), edge features]))  -- one message-passing step, in both directions of each edge."""

    def __init__(self, node_types, rel_names, dim, edim=3):
        super().__init__()
        self.self_lin = nn.ModuleDict({t: nn.Linear(dim, dim) for t in node_types})
        self.msg = nn.ModuleDict({r: nn.Linear(dim + edim, dim)
                                  for name in rel_names for r in (name, "rev_" + name)})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in node_types})
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, h, rels):
        out = {t: self.self_lin[t](v) for t, v in h.items()}
        for name, (s, d, ei, ef) in rels.items():
            for r, src, dst, a, b in ((name, s, d, ei[0], ei[1]), ("rev_" + name, d, s, ei[1], ei[0])):
                m = self.msg[r](torch.cat([h[src][a], ef], 1))
                agg = torch.zeros_like(out[dst]).index_add_(0, b, m)
                deg = torch.bincount(b, minlength=out[dst].shape[0]).clamp(min=1).unsqueeze(1)
                out[dst] = out[dst] + agg / deg
        return {t: self.drop(torch.relu(self.norm[t](v))) for t, v in out.items()}


class RelGNN(nn.Module):
    def __init__(self, in_dims, rel_names):
        super().__init__()
        self.inp = nn.ModuleDict({t: nn.Linear(d, HIDDEN) for t, d in in_dims.items()})
        self.layers = nn.ModuleList([HeteroLayer(list(in_dims), rel_names, HIDDEN) for _ in range(2)])
        self.emb = nn.Linear(HIDDEN, EMB)
        self.head = nn.Linear(EMB, len(ACTIVITIES))

    def forward(self, g):
        h = {t: self.inp[t](x) for t, x in g["x"].items()}
        for layer in self.layers:
            h = layer(h, g["rels"])
        z = self.emb(h["user"])
        return z, self.head(torch.relu(z))


# ---------------------------------------------------------------- training and embeddings

def snapshot_weeks():
    w, weeks = parse_week(FIRST_WEEK), []
    while w + WEEK <= TEST_WEEK_START:
        weeks.append(w)
        w += WEEK
    return weeks + [TEST_WEEK_START]


def normalize(graphs, train_keys):
    """Standardize node features with the mean and std of the training snapshots."""
    stats = {}
    for t in graphs[train_keys[0]]["x"]:
        allx = torch.cat([graphs[k]["x"][t] for k in train_keys])
        stats[t] = (allx.mean(0), allx.std(0).clamp(min=1e-3))
    for g in graphs.values():
        g["x"] = {t: (x - stats[t][0]) / stats[t][1] for t, x in g["x"].items()}


def labels_and_mask(db, events, cov, cohort, w, cutoff):
    y = np.zeros((len(cohort), len(ACTIVITIES)), dtype=np.float32)
    covered = week_coverage(cov, w)
    for j, a in enumerate(ACTIVITIES):
        e = events[a]
        e = e[(e["t"] >= w) & (e["t"] < w + WEEK) & (e["row_time"] < cutoff)]
        y[:, j] = np.isin(cohort, e["user_id"].unique())
    mask = np.array([covered[a] for a in ACTIVITIES], dtype=np.float32)
    return torch.tensor(y), torch.tensor(mask)


def train(out, threads=1):
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    start = time.time()
    db = load_db()
    events = activity_events(db)
    cov = daily_coverage(events, db)
    U = db["Users"]
    cohort = U.loc[U["is_cohort"].astype(bool), "user_id"].to_numpy()
    weeks = snapshot_weeks()
    train_weeks = [w for w in weeks if w <= parse_week(LAST_TRAIN_WEEK)]
    cutoff = train_weeks[-1] + WEEK            # labels must be visible before this time

    graphs = {}
    for w in weeks:
        graphs[w] = build_graph(db, events, cov, w)
        print(f"graph {week_name(w)}: " + ", ".join(
            f"{k} {v[2].shape[1]}" for k, v in graphs[w]["rels"].items()), flush=True)
    print(f"graphs built in {time.time() - start:.0f}s", flush=True)
    normalize(graphs, train_weeks)
    lab = {w: labels_and_mask(db, events, cov, cohort, w, cutoff) for w in train_weeks}
    coh = torch.tensor(cohort)

    rng = np.random.default_rng(SEED)
    fold = rng.random(len(cohort)) < 0.5       # True: fold 1
    in_dims = {t: x.shape[1] for t, x in graphs[weeks[0]]["x"].items()}
    rel_names = list(graphs[weeks[0]]["rels"])
    history, models = [], []
    for k in (0, 1):
        own = torch.tensor(fold == bool(k))     # users whose labels train this model
        model = RelGNN(in_dims, rel_names)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        lossf = nn.BCEWithLogitsLoss(reduction="none")

        def loss_on(w, users):
            _, logits = model(graphs[w])
            y, m = lab[w]
            l = lossf(logits[coh][users], y[users]) * m
            return l.sum() / (m.sum() * users.sum()).clamp(min=1)

        for epoch in range(EPOCHS):
            model.train()
            tr = []
            for i in rng.permutation(len(train_weeks)):
                opt.zero_grad()
                loss = loss_on(train_weeks[i], own)
                loss.backward()
                opt.step()
                tr.append(loss.item())
            model.eval()
            with torch.no_grad():
                other = float(np.mean([loss_on(w, ~own).item() for w in train_weeks]))
            history.append({"fold": k, "epoch": epoch + 1, "train_loss": float(np.mean(tr)),
                            "other_fold_loss": other})
            if (epoch + 1) % 10 == 0:
                print(f"fold {k} epoch {epoch + 1}: train {np.mean(tr):.4f}, "
                      f"other fold {other:.4f}", flush=True)
        model.eval()
        models.append(model)
        torch.save(model.state_dict(), out / f"model_fold{k}.pt")

    # embeddings: each user from the model trained on the other fold
    emb_dir = out / "emb"
    emb_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for w in weeks:
            z0, l0 = models[0](graphs[w])
            z1, l1 = models[1](graphs[w])
            use0 = torch.tensor(fold)[:, None]   # fold-1 users come from model 0
            z = torch.where(use0, z0[coh], z1[coh]).numpy()
            p = torch.sigmoid(torch.where(use0, l0[coh], l1[coh])).numpy()
            df = pd.DataFrame(z, columns=[f"gnn_{j}" for j in range(EMB)],
                              index=pd.Index(cohort, name="user_id"))
            for j, a in enumerate(ACTIVITIES):
                df[f"gnnp_{a}"] = p[:, j]
            df.to_parquet(emb_dir / f"{week_name(w)}.parquet")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    meta = {"train_weeks": [week_name(w) for w in train_weeks], "label_cutoff": str(cutoff),
            "embedded_weeks": [week_name(w) for w in weeks], "hidden": HIDDEN, "emb": EMB,
            "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT,
            "edge_window_days": EDGE_WINDOW, "relations": rel_names, "node_inputs": in_dims,
            "parameters": sum(p.numel() for p in models[0].parameters()),
            "threads": threads, "seconds": round(time.time() - start)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['seconds']}s, {meta['parameters']} parameters per model")


# ---------------------------------------------------------------- the GNN alone

def evaluate(out, first="2026-09-20", last="2026-11-08"):
    """Score the GNN's own probabilities with the same rank rule as the trees."""
    from sklearn.metrics import roc_auc_score
    from src.model import active_count, best_count
    from src.validate import course_scores

    class D:  # what active_count needs
        pass
    d = D()
    d.db = load_db()
    d.events = activity_events(d.db)
    d.cov = daily_coverage(d.events, d.db)
    U = d.db["Users"]
    d.cohort = U.loc[U["is_cohort"].astype(bool), "user_id"].to_numpy()
    to_row, _ = user_lookup(d.db)
    users = load_users()
    rows = np.array([to_row.get(g, -1) for g in users])
    prob = {w: pd.read_parquet(out / "emb" / f"{w}.parquet") for w in
            [p.stem for p in (out / "emb").glob("*.parquet")]}
    scores, records = course_scores(), []
    V = parse_week(first)
    while V <= parse_week(last):
        truth, skip = make_labels.build(d.db, V, users, d.events, d.cov)
        scored = [a for a in ACTIVITIES if a not in skip]
        table, aucs = {}, {}
        for a in ACTIVITIES:
            # ratio r: best count / active users on the last 4 covered weeks that end before V
            past = [V - k * WEEK for k in range(1, 9) if week_coverage(d.cov, V - k * WEEK)[a]
                    and week_name(V - k * WEEK) in prob][:4]
            ratios = []
            for w in past:
                e = d.events[a]
                e = e[(e["t"] >= w) & (e["t"] < w + WEEK) & (e["row_time"] < V)]
                y = np.isin(d.cohort, e["user_id"].unique()).astype(int)
                p = prob[week_name(w)][f"gnnp_{a}"].reindex(d.cohort).to_numpy()
                act = active_count(d, a, w, d.cohort)
                if act:
                    ratios.append(best_count(y, p) / act)
            p = prob[week_name(V)][f"gnnp_{a}"].reindex(rows).fillna(0).to_numpy()
            k = int(round(np.median(ratios) * active_count(d, a, V, rows))) if ratios else 0
            pred = np.zeros(len(rows), dtype=int)
            pred[np.argsort(-p)[:k]] = 1
            table[a] = pd.Series(pred)
            yt = truth[a].to_numpy()
            aucs[a] = roc_auc_score(yt, p) if a in scored and 0 < yt.sum() < len(yt) else np.nan
        from src.common import to_output
        s = scores(to_output(users, table), truth, scored)
        records.append({"week": week_name(V), "method": "gnn_alone", "score": s["score"],
                        "macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"], "skipped": " ".join(skip),
                        **{a: s["per_event"].get(a) for a in ACTIVITIES},
                        **{f"auc_{a}": aucs[a] for a in ACTIVITIES}})
        print(f"{week_name(V)}: GNN alone {100 * s['score']:.1f}", flush=True)
        V += WEEK
    df = pd.DataFrame(records)
    df.to_csv(out / "gnn_scores.csv", index=False)
    print(f"mean score {100 * df['score'].mean():.2f}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--train", action="store_true")
    g.add_argument("--evaluate", action="store_true")
    ap.add_argument("--out", default="outputs/gnn")
    ap.add_argument("--threads", type=int, default=1,
                    help="CPU threads for PyTorch (more threads: faster, not bit-reproducible)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.train:
        train(out, args.threads)
    else:
        evaluate(out)


if __name__ == "__main__":
    main()
