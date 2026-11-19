"""Figures for the slides, saved as PNG files in docs/figures/.

Usage:
    python -m src.figures [--out docs/figures] [--week 2026-10-04] [--no-models]

Data figures come straight from the 8 tables. Result figures read the validation scores
written by `src.model --validate` and the group importance written by `src.analysis`;
a figure whose input file is missing is skipped with a message. Model figures (ROC, loss
per boosting round, decision-rule stability, training-weeks curve) train extra models and
take a few minutes; --no-models skips them.
"""
import argparse
import subprocess
from pathlib import Path

try:  # PyTorch (GNN figures only) must load before scikit-learn: their OpenMP runtimes crash otherwise on macOS
    import torch  # noqa: F401
except ImportError:
    torch = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

from src.common import ACTIVITIES, ROOT, TAIWAN_OFFSET, TEST_WEEK_START, WEEK, parse_week, week_coverage, week_name
from src.model import (Data, active_count, activity_feature_set, best_count, best_threshold,
                       make_model, select_columns, training_weeks)

# Colors (validated categorical order, light surface)
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
GRAY_FILL = "#d6d5d0"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
LABEL = {"open_pr": "Open PR", "open_issue": "Open issue", "issue_comment": "Issue comment",
         "pr_review": "PR review", "pr_review_comment": "PR review comment", "push": "Push"}
MODEL, BASE = "model_full_rank", "copy_last_week"
FINAL = "model_full_gnn_except_push"   # the submitted model: trees + GNN columns except for push
FAR = pd.Timestamp("2100-01-01")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png")


def weeks_in_data(data):
    """Complete weeks (UTC starts) inside the downloaded period."""
    first = parse_week("2026-08-02")
    last_day = data.cov.index.max()  # Taiwan day of the last data hour
    weeks, w = [], first
    while w + WEEK <= last_day - TAIWAN_OFFSET:
        weeks.append(w)
        w += WEEK
    return weeks


def active_sets(data, weeks):
    """{activity: {week: set of cohort users active}}, using every row of the tables."""
    out = {a: {} for a in ACTIVITIES}
    for w in weeks:
        lab = data.labels(w, FAR)
        for a in ACTIVITIES:
            out[a][w] = set(lab.index[lab[a].to_numpy() == 1])
    return out


# ---------------------------------------------------------------- data figures

def fig_coverage(data, out):
    """Daily event count relative to the median day, per activity (GH Archive gaps)."""
    cov = data.cov.iloc[1:-1]   # first and last Taiwan days are partial
    ratio = pd.DataFrame({a: cov[a + "_n"] / cov[a + "_n"].median() for a in ACTIVITIES}).T
    fig, ax = plt.subplots(figsize=(14, 3.6))
    im = ax.imshow(np.clip(ratio.to_numpy(), 0, 3), aspect="auto", cmap=SEQ, vmin=0, vmax=3,
                   interpolation="nearest")
    missing = ~cov[ACTIVITIES].T.to_numpy()
    ys, xs = np.nonzero(missing)
    ax.scatter(xs, ys, marker="x", s=14, color=ORANGE, linewidths=1.2, label="counted as missing")
    ax.set_yticks(range(len(ACTIVITIES)), [LABEL[a] for a in ACTIVITIES])
    days = ratio.columns
    ticks = [i for i, d in enumerate(days) if d.weekday() == 6]
    ax.set_xticks(ticks, [days[i].strftime("%b %d") for i in ticks], rotation=60, ha="right", fontsize=9)
    ax.grid(False)
    ax.set_title("GH Archive coverage: events per day relative to the median day (Taiwan days)")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("× median day (capped at 3)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=10, handletextpad=0.2)
    save(fig, out, "coverage_heatmap")


def fig_weekly_volume(data, weeks, out):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
    for ax, a in zip(axes.flat, ACTIVITIES):
        e = data.events[a]
        n = [((e["t"] >= w) & (e["t"] < w + WEEK)).sum() for w in weeks]
        ok = [week_coverage(data.cov, w)[a] for w in weeks]
        x = np.arange(len(weeks))
        ax.bar(x, n, width=0.8, color=[BLUE if c else GRAY_FILL for c in ok], edgecolor=SURFACE, linewidth=1)
        ax.set_title(LABEL[a])
        ax.grid(axis="x", visible=False)
        ax.set_xticks(x[::2], [week_name(w)[5:] for w in weeks[::2]], rotation=60, ha="right", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("events per week")
    fig.legend(handles=[Patch(color=BLUE, label="week with data"),
                        Patch(color=GRAY_FILL, label="week missing data (not used for training or scoring)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Weekly event counts per activity: GH Archive volume swings by up to 10×",
                 x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, out, "weekly_volume")


def fig_timeline(data, out):
    """Expanding-window split: train on weeks before V, tune the ratio on 4 held-out weeks."""
    first = parse_week("2026-08-09")
    rows = [("Validate Sep 20", parse_week("2026-09-20")), ("Validate Oct 18", parse_week("2026-10-18")),
            ("Validate Nov 08", parse_week("2026-11-08")), ("Test Nov 22", TEST_WEEK_START)]
    all_weeks = []
    w = first
    while w <= TEST_WEEK_START:
        all_weeks.append(w)
        w += WEEK
    fig, ax = plt.subplots(figsize=(14, 3.4))
    for i, (name, v) in enumerate(rows):
        train = [w for w in training_weeks(v) if week_coverage(data.cov, w)["open_pr"]]
        held = set(train[-4:])
        for j, w in enumerate(all_weeks):
            if w == v:
                c = ORANGE
            elif w in held:
                c = AQUA
            elif w in train:
                c = BLUE
            else:
                continue
            ax.add_patch(plt.Rectangle((j + 0.06, i - 0.36), 0.88, 0.72, color=c, linewidth=0))
    end = (data.cov.index.max() - TAIWAN_OFFSET)
    end_x = (end - first) / WEEK
    ax.axvline(end_x, color=INK2, linestyle="--", linewidth=1.2)
    ax.text(end_x + 0.1, -0.45, "data so far", color=INK2, fontsize=10, va="top")
    ax.set_xlim(0, len(all_weeks))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xticks(np.arange(len(all_weeks)) + 0.5, [week_name(w)[5:] for w in all_weeks],
                  rotation=60, ha="right", fontsize=9)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title("Time-based split (weeks start Sunday 00:00 Taiwan time; open PR shown, "
                 "weeks without data differ per activity)", fontsize=12)
    ax.legend(handles=[Patch(color=BLUE, label="training weeks"),
                       Patch(color=AQUA, label="also held out once to tune the decision ratio"),
                       Patch(color=ORANGE, label="week predicted")],
              loc="upper left", bbox_to_anchor=(0, -0.42), ncol=3, fontsize=10)
    save(fig, out, "time_split")


def fig_persistence(data, act_sets, n_users, out, max_lag=8):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
    for ax, a in zip(axes.flat, ACTIVITIES):
        weeks = [w for w in act_sets[a] if week_coverage(data.cov, w)[a]]
        base = np.mean([len(act_sets[a][w]) / n_users for w in weeks])
        lags, probs = [], []
        for k in range(1, max_lag + 1):
            num = den = 0
            for w in weeks:
                v = w + k * WEEK
                if v in act_sets[a] and week_coverage(data.cov, v)[a]:
                    num += len(act_sets[a][w] & act_sets[a][v])
                    den += len(act_sets[a][w])
            if den:
                lags.append(k); probs.append(num / den)
        ax.plot(lags, probs, color=BLUE, marker="o", markersize=7)
        ax.axhline(base, color=ORANGE, linestyle="--", linewidth=1.5)
        ax.set_ylim(0, max(probs + [base]) * 1.15)
        ax.set_title(LABEL[a])
        ax.annotate(f"{probs[0]:.0%}", (lags[0], probs[0]), textcoords="offset points", xytext=(8, 4), fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("weeks later")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(active again)")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", label="active in week w and again k weeks later"),
                        plt.Line2D([], [], color=ORANGE, linestyle="--", label="any user in a given week")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Activity persists but fades: recent weeks carry most of the signal",
                 x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, out, "persistence")


def fig_cooccurrence(data, act_sets, out):
    """P(column activity | row activity) in the same user-week, over weeks covering both."""
    m = np.full((6, 6), np.nan)
    for i, a in enumerate(ACTIVITIES):
        for j, b in enumerate(ACTIVITIES):
            if i == j:
                continue
            num = den = 0
            for w in act_sets[a]:
                if week_coverage(data.cov, w)[a] and week_coverage(data.cov, w)[b]:
                    num += len(act_sets[a][w] & act_sets[b][w])
                    den += len(act_sets[a][w])
            m[i, j] = num / den if den else np.nan
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=11,
                        color="white" if m[i, j] > 0.55 else INK)
    names = [LABEL[a] for a in ACTIVITIES]
    ax.set_xticks(range(6), names, rotation=35, ha="right")
    ax.set_yticks(range(6), names)
    ax.set_xlabel("…also did this activity the same week")
    ax.set_ylabel("Users who did this activity…")
    ax.grid(False)
    ax.set_title("Activities across tables happen together")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, format=lambda v, _: f"{v:.0%}")
    save(fig, out, "cooccurrence")


def fig_relational(data, out):
    """User–repository graph built from all 6 activity tables (cohort users only)."""
    pairs = pd.concat([e[["user_id", "repo_id"]] for e in data.events.values()]).dropna()
    pairs = pairs[pairs["user_id"].isin(data.cohort)].drop_duplicates()
    repos_per_user = pairs.groupby("user_id").size()
    users_per_repo = pairs.groupby("repo_id").size()
    shared = pairs[pairs["repo_id"].isin(users_per_repo[users_per_repo > 1].index)]
    co = shared.merge(shared, on="repo_id")
    co = co[co["user_id_x"] != co["user_id_y"]].groupby("user_id_x")["user_id_y"].nunique()
    co = co.reindex(repos_per_user.index, fill_value=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    specs = [(repos_per_user, "repositories per cohort user", BLUE),
             (users_per_repo, "cohort users per repository", AQUA),
             (co, "co-workers per cohort user\n(other cohort users in a shared repo)", ORANGE)]
    edges = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3–5"), (6, 10, "6–10"),
             (11, 50, "11–50"), (51, 10**9, "51+")]
    for ax, (s, name, c) in zip(axes, specs):
        bins = [(lo, hi, lab) for lo, hi, lab in edges if not (lo == 0 and s.min() > 0) and lo <= s.max()]
        n = [int(((s >= lo) & (s <= hi)).sum()) for lo, hi, _ in bins]
        x = np.arange(len(bins))
        bars = ax.bar(x, n, width=0.8, color=c, edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, n):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}", ha="center", fontsize=9, color=INK2)
        ax.set_xticks(x, [lab for *_, lab in bins])
        ax.set_yscale("log")
        ax.set_ylim(0.8, max(n) * 4)
        ax.set_xlabel(name)
        ax.grid(axis="x", visible=False)
        ax.text(0.97, 0.95, f"median {s.median():.0f}\nmax {s.max():.0f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=10, color=INK2)
    axes[0].set_ylabel("count (log scale)")
    fig.suptitle(f"User–repository graph from the 6 activity tables: {len(repos_per_user):,} users, "
                 f"{len(users_per_repo):,} repositories, {(co > 0).mean():.0%} of users share a repository",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, out, "relational_graph")


# ---------------------------------------------------------------- result figures

def read_scores(path):
    if not path.exists():
        print(f"  skipped: {path} not found (run src.model --validate first)")
        return None
    return pd.read_csv(path)


def fig_validation(out, path):
    df = read_scores(path)
    if df is None:
        return
    pv = df.pivot(index="week", columns="method", values="score") * 100
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(pv))
    for col, c, name in [(BASE, ORANGE, "copy last week (baseline)"), (MODEL, BLUE, "our model")]:
        ax.plot(x, pv[col], color=c, marker="o", markersize=8, label=f"{name}: mean {pv[col].mean():.1f}")
    ax.set_xticks(x, [w[5:] for w in pv.index])
    ax.set_xlabel("validation week (Taiwan date of its Sunday)")
    ax.set_ylabel("score = (macro-F1 + micro-F1) / 2, %")
    wins = int((pv[MODEL] > pv[BASE]).sum())
    ax.set_title(f"Model vs baseline on 8 held-out weeks: model wins {wins} of {len(pv)}")
    ax.legend(loc="upper right")
    save(fig, out, "validation_weekly")


def fig_per_activity(out, path):
    df = read_scores(path)
    if df is None:
        return
    mean = df.groupby("method")[ACTIVITIES].mean() * 100
    n = df[df["method"] == MODEL][ACTIVITIES].notna().sum()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(ACTIVITIES))
    for k, (col, c, name) in enumerate([(BASE, ORANGE, "copy last week (baseline)"), (MODEL, BLUE, "our model")]):
        bars = ax.bar(x + (k - 0.5) * 0.38, mean.loc[col], width=0.36, color=c, label=name,
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, mean.loc[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(x, [f"{LABEL[a]}\n({n[a]} weeks)" for a in ACTIVITIES])
    ax.set_ylabel("mean F1 over scored weeks, %")
    ax.grid(axis="x", visible=False)
    ax.set_title("F1 per activity (push is scored only on weeks with push data)")
    ax.legend(loc="upper left")
    save(fig, out, "per_activity")


def dot_plot(out, name, title, items, baseline=None):
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(items) + 1.6))
    y = np.arange(len(items))[::-1]
    for yi, (label, v, c) in zip(y, items):
        ax.plot([v], [yi], "o", color=c, markersize=11)
        ax.text(v + 0.12, yi, f"{v:.1f}", va="center", fontsize=11)
    ax.set_yticks(y, [i[0] for i in items])
    lo, hi = min(i[1] for i in items), max(i[1] for i in items)
    ax.set_xlim(lo - 1, hi + 1)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlabel("mean score over 8 validation weeks, % (axis does not start at 0)")
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    save(fig, out, name)


def fig_decision_rules(out, path):
    df = read_scores(path)
    if df is None:
        return
    m = df.groupby("method")["score"].mean() * 100
    dot_plot(out, "decision_rules", "Choosing who to predict as active: rank rule wins", [
        ("Copy last week (baseline)", m[BASE], ORANGE),
        ("Probability cutoff tuned on 1 week", m["model_full_week"], MUTED),
        ("Probability cutoff pooled over 4 weeks", m["model_full_lowo"], MUTED),
        ("Top r × users active last covered week", m["model_full_rank"], BLUE)])


def fig_ablation(out, path):
    df = read_scores(path)
    if df is None:
        return
    m = df.groupby("method")["score"].mean() * 100
    dot_plot(out, "ablation", "Ablation: removing feature groups", [
        ("All features", m["model_full"], BLUE),
        ("Without relational features", m["model_no_relational"], AQUA),
        ("Without temporal features", m["model_no_temporal"], MAGENTA),
        ("Copy last week (baseline)", m[BASE], ORANGE)])


def fig_group_importance(out, analysis_dir):
    files = sorted(analysis_dir.glob("group_importance_*.csv"))
    if not files:
        print(f"  skipped: no group importance in {analysis_dir} (run src.analysis first)")
        return
    t = pd.read_csv(files[-1], index_col=0)
    auc = t.loc["(AUC with all features)"]
    t = t.drop(index=["(AUC with all features)"])
    t = t.loc[t.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    v = t.to_numpy()
    im = ax.imshow(np.clip(v, 0, None), cmap=SEQ, aspect="auto", vmin=0, vmax=max(v.max(), 0.01))
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{0 if abs(v[i, j]) < 5e-4 else v[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if v[i, j] > 0.55 * v.max() else INK)
    ax.set_xticks(range(len(t.columns)), [f"{LABEL[a]}\nAUC {auc[a]:.2f}" for a in t.columns], fontsize=10)
    ax.set_yticks(range(len(t)), t.index)
    ax.grid(False)
    week = files[-1].stem.split("_")[-1]
    ax.set_title(f"Feature-group importance: ROC AUC drop when a group is shuffled (week {week})")
    fig.text(0.01, -0.02, "GH Archive coverage features are equal for every user within a week, so shuffling "
             "them inside one week cannot change the ranking; their role is to align weeks during training.",
             fontsize=10, color=INK2)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    save(fig, out, "group_importance")


# ---------------------------------------------------------------- model figures

def stack(data, weeks, act, cutoff, cols):
    X = pd.concat([data.features(w)[cols] for w in weeks])
    y = np.concatenate([data.labels(w, cutoff)[act].to_numpy() for w in weeks])
    return X, y


def fig_model_curves(data, t, out):
    """ROC curves and log loss per boosting round on week t, model trained on earlier weeks."""
    cols = list(data.features(t).columns)
    X_t = data.features(t)[cols]
    truth = data.labels(t, FAR)
    roc_fig, roc_axes = plt.subplots(2, 3, figsize=(13, 8.4))
    loss_fig, loss_axes = plt.subplots(2, 3, figsize=(14, 7))
    for k, a in enumerate(ACTIVITIES):
        ax_r, ax_l = roc_axes.flat[k], loss_axes.flat[k]
        ax_r.set_title(LABEL[a]); ax_l.set_title(LABEL[a])
        if not week_coverage(data.cov, t)[a]:
            for ax in (ax_r, ax_l):
                ax.text(0.5, 0.5, "no data this week", ha="center", transform=ax.transAxes, color=MUTED)
            continue
        weeks = [w for w in training_weeks(t) if week_coverage(data.cov, w)[a]]
        X, y = stack(data, weeks, a, t, cols)
        model = make_model().fit(X, y)
        y_t = truth[a].to_numpy()
        p = model.predict_proba(X_t)[:, 1]
        fpr, tpr, _ = roc_curve(y_t, p)
        ax_r.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
        ax_r.plot(fpr, tpr, color=BLUE)
        ax_r.text(0.97, 0.05, f"AUC {roc_auc_score(y_t, p):.3f}", ha="right", transform=ax_r.transAxes)
        ax_r.set_aspect("equal")
        tr = [log_loss(y, s[:, 1]) for s in model.staged_predict_proba(X)]
        te = [log_loss(y_t, s[:, 1]) for s in model.staged_predict_proba(X_t)]
        it = np.arange(1, len(tr) + 1)
        ax_l.plot(it, tr, color=BLUE, label="training weeks")
        ax_l.plot(it, te, color=ORANGE, label=f"held-out week {week_name(t)[5:]}")
    for ax in roc_axes[1]:
        ax.set_xlabel("false positive rate")
    for ax in roc_axes[:, 0]:
        ax.set_ylabel("true positive rate")
    roc_fig.suptitle(f"ROC curves on held-out week {week_name(t)} (trained on earlier weeks only)",
                     x=0.01, ha="left", fontweight="bold", fontsize=14)
    roc_fig.tight_layout()
    save(roc_fig, out, "roc_curves")
    for ax in loss_axes[1]:
        ax.set_xlabel("boosting round")
    for ax in loss_axes[:, 0]:
        ax.set_ylabel("log loss")
    loss_axes.flat[0].legend(loc="upper right", fontsize=10)
    loss_fig.suptitle("Training curves: log loss per boosting round",
                      x=0.01, ha="left", fontweight="bold", fontsize=14)
    loss_fig.tight_layout()
    save(loss_fig, out, "training_curves")


def fig_training_weeks(data, t, out):
    """Held-out AUC on week t when training on only the k most recent covered weeks."""
    cols = list(data.features(t).columns)
    X_t = data.features(t)[cols]
    truth = data.labels(t, FAR)
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
    for ax, a in zip(axes.flat, ACTIVITIES):
        ax.set_title(LABEL[a])
        if not week_coverage(data.cov, t)[a]:
            continue
        weeks = [w for w in training_weeks(t) if week_coverage(data.cov, w)[a]]
        ks, aucs = [], []
        for k in range(1, len(weeks) + 1):
            X, y = stack(data, weeks[-k:], a, t, cols)
            if not y.sum():
                continue
            p = make_model().fit(X, y).predict_proba(X_t)[:, 1]
            ks.append(k); aucs.append(roc_auc_score(truth[a], p))
        ax.plot(ks, aucs, color=BLUE, marker="o", markersize=7)
    for ax in axes[1]:
        ax.set_xlabel("number of most recent weeks used for training")
    for ax in axes[:, 0]:
        ax.set_ylabel("ROC AUC")
    fig.suptitle(f"Held-out AUC peaks with the 4 to 5 most recent weeks (week {week_name(t)}, axes zoomed)",
                 x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, out, "training_weeks")


def fig_rule_stability(data, out, first="2026-09-20", last="2026-11-08"):
    """Per validation week: best probability cutoff vs best count / users active last week."""
    rows = []
    v = parse_week(first)
    while v <= parse_week(last):
        cols = list(data.features(v).columns)
        truth = data.labels(v, FAR)
        for a in ACTIVITIES:
            if not week_coverage(data.cov, v)[a]:
                continue
            weeks = [w for w in training_weeks(v) if week_coverage(data.cov, w)[a]]
            X, y = stack(data, weeks, a, v, cols)
            p = make_model().fit(X, y).predict_proba(data.features(v)[cols])[:, 1]
            y_v = truth[a].to_numpy()
            active = active_count(data, a, v, data.cohort)
            rows.append({"week": week_name(v), "activity": a, "threshold": best_threshold(y_v, p),
                         "ratio": best_count(y_v, p) / active if active else np.nan})
        v += WEEK
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = dict(zip(ACTIVITIES, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]))
    for a in ACTIVITIES:
        d = df[df["activity"] == a]
        x = [w[5:] for w in d["week"]]
        axes[0].plot(x, d["threshold"], color=colors[a], marker="o", markersize=7, label=LABEL[a])
        axes[1].plot(x, d["ratio"], color=colors[a], marker="o", markersize=7, label=LABEL[a])
    spread = lambda c: (df.groupby("activity")[c].std() / df.groupby("activity")[c].mean()).mean()
    axes[0].set_title(f"Best probability cutoff (relative spread {spread('threshold'):.0%})")
    axes[1].set_title(f"Best count ÷ users active last week (relative spread {spread('ratio'):.0%})")
    axes[0].set_ylabel("value that maximizes F1 on that week")
    for ax in axes:
        ax.set_xlabel("validation week")
        ax.set_ylim(0, None)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Best decision value per week: both are noisy; the ratio moves somewhat less and scales with data volume",
                 x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, out, "rule_stability")
    df.to_csv(out / "rule_stability.csv", index=False)


# ---------------------------------------------------------------- model-explanation figures

def fig_windows(out):
    """What the model sees at prediction time t: feature windows, decay weight, label week."""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(-60, 12)
    ax.set_ylim(0, 6)
    ax.axvspan(0, 7, color="#fde3d8", zorder=0)
    ax.text(3.5, 1.4, "label\nweek\n[t, t+7d)", ha="center", va="center", fontsize=10, color=INK)
    ax.axvline(0, color=INK, linewidth=2)
    ax.text(-0.6, 5.75, "prediction time t (Sunday 00:00 Taiwan)", ha="right", fontsize=11, color=INK)
    for i, w in enumerate([56, 28, 14, 7]):
        y = 0.3 + i * 0.55
        ax.add_patch(plt.Rectangle((-w, y), w, 0.4, color=BLUE, alpha=0.35 + 0.15 * i, linewidth=0))
        ax.text(-w - 0.6, y + 0.2, f"count in last {w} d", ha="right", va="center", fontsize=10, color=INK)
    d = np.linspace(-60, 0, 300)
    ax.plot(d, 2.8 + 1.2 * np.exp(-np.log(2) * (-d) / 7), color=ORANGE)
    ax.text(-59, 3.2, "decayed count: each event weighted by 0.5^(age / 7 days)", fontsize=10, color=INK2)
    ax.plot([-9], [4.55], "o", color=GREEN, markersize=9)
    ax.text(-10, 4.55, "event before t, its row seen before t: used", ha="right", va="center", fontsize=10)
    ax.plot([-3], [5.1], "X", color=ORANGE, markersize=10)
    ax.text(-4, 5.1, "event before t, but its row appears after t: not used", ha="right", va="center", fontsize=10)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_xticks(range(-56, 8, 7))
    ax.set_xlabel("days relative to the prediction time t")
    ax.set_title("What the model may see at time t: only rows whose row time is before t")
    save(fig, out, "time_windows")


RELATIONAL_JOINS = r"""
digraph joins {
  graph [rankdir=LR, bgcolor="#fcfcfb", fontname="Helvetica", nodesep=0.3, ranksep=0.5, pad=0.2];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#8a8984",
         fillcolor="#ffffff", fontcolor="#0b0b0b", margin="0.14,0.07"];
  edge  [color="#52514e", penwidth=1.3, arrowsize=0.7, fontname="Helvetica", fontsize=10, fontcolor="#52514e"];
  u     [label="Users\n(the user)", fillcolor="#cde2fb"];
  act   [label="the user's events in 6 tables\nPullRequests · Issues · IssueComments\nPRReviews · PRReviewComments · Pushes"];
  repo  [label="Repositories", fillcolor="#cde2fb"];
  oth   [label="other users' events\nin the same repositories"];
  own   [label="Repositories owned\nby the user"];
  mine  [label="the user's PRs and issues"];
  fb    [label="comments and reviews\nby others on them"];
  f1 [shape=note, fillcolor="#fde3d8", label="repos worked in (all, 28 d)"];
  f2 [shape=note, fillcolor="#fde3d8", label="others' activity in the user's repos (7 d)\nper activity, max repo, active co-workers"];
  f3 [shape=note, fillcolor="#fde3d8", label="owned repos, others' activity there (7 d)"];
  f4 [shape=note, fillcolor="#fde3d8", label="open PRs / issues (56 d), merged PRs (28 d)\nassigned open issues"];
  f5 [shape=note, fillcolor="#fde3d8", label="feedback received (7 d, 28 d)"];
  u -> act [label="author_id / reviewer_id / user_id"];
  act -> repo [label="repo_id"];
  repo -> oth [label="repo_id (reverse)"];
  u -> own [label="login = owner_login"];
  u -> mine [label="author_id, assignee_id"];
  mine -> fb [label="issue_id / pr_id (reverse)"];
  repo -> f1 [style=dotted, arrowhead=none];
  oth -> f2 [style=dotted, arrowhead=none];
  own -> f3 [style=dotted, arrowhead=none];
  mine -> f4 [style=dotted, arrowhead=none];
  fb -> f5 [style=dotted, arrowhead=none];
  {rank=same; repo; own; mine}
  {rank=same; oth; fb}
}
"""


def fig_relational_joins(out):
    dot = out / "relational_joins.dot"
    dot.write_text(RELATIONAL_JOINS)
    try:
        subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot), "-o", str(out / "relational_joins.png")], check=True)
        print("  wrote relational_joins.png")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  skipped relational_joins.png: Graphviz `dot` not found")


def fig_tree_and_rank(data, out, week="2026-11-08", act="open_pr", feature_set="full"):
    """A real tree of the trained model, the rank rule on a real week, and example rows."""
    from src.common import load_users
    from src.model import fit_activity
    v = parse_week(week)
    cols = select_columns(data.features(v).columns, activity_feature_set(feature_set, act))
    model, rule, n_weeks = fit_activity(data, act, training_weeks(v), v, cols, "rank")
    rows = np.array([data.to_row.get(g, -1) for g in load_users()])
    X_v = data.features(v).reindex(rows)[cols]
    y_v = data.labels(v, FAR).reindex(rows)[act].fillna(0).to_numpy().astype(int)
    p = model.predict_proba(X_v)[:, 1]
    active = active_count(data, act, v, rows)
    k = int(round(rule[1] * active))
    k_best = best_count(y_v, p)

    # 1. the first tree, top 3 levels
    nodes = model._predictors[0][0].nodes
    lines = ['digraph tree {', 'graph [bgcolor="#fcfcfb", pad=0.2, nodesep=0.2, ranksep=0.35];',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#8a8984", fillcolor="#ffffff"];',
             'edge [color="#52514e", fontname="Helvetica", fontsize=10, fontcolor="#52514e", arrowsize=0.7];']

    def walk(i, depth):
        n = nodes[i]
        if n["is_leaf"]:
            lines.append(f'n{i} [fillcolor="#fde3d8", label="leaf: {n["value"]:+.3f}\\n{n["count"]:,} examples"];')
            return
        if depth == 3:
            lines.append(f'n{i} [style="rounded,dashed", label="… deeper splits\\n{n["count"]:,} examples"];')
            return
        name = cols[n["feature_idx"]]
        miss = " (or never)" if n["missing_go_to_left"] and name.startswith("own_days_since") else ""
        lines.append(f'n{i} [fillcolor="#cde2fb", label="{name}\\n≤ {n["num_threshold"]:.2f}{miss}\\n{n["count"]:,} examples"];')
        for child, lab in ((n["left"], "yes"), (n["right"], "no")):
            walk(child, depth + 1)
            lines.append(f'n{i} -> n{child} [label="{lab}"];')
    walk(0, 0)
    lines.append("}")
    dot = out / "tree_example.dot"
    dot.write_text("\n".join(lines))
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot), "-o", str(out / "tree_example.png")], check=True)
    print("  wrote tree_example.png")

    # 2. the rank rule on this week
    order = np.argsort(-p)
    top = min(len(p), max(3 * k, 1200))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(top)
    pos = y_v[order][:top] == 1
    ax.plot(x, p[order][:top], color=MUTED, linewidth=2, label="predicted probability")
    ax.vlines(x[pos], -0.09, -0.02, color=BLUE, linewidth=0.8, label="user was active that week")
    ax.axvline(k, color=ORANGE, linewidth=2)
    ax.set_ylim(-0.1, 1)
    tp = int(y_v[order][:k].sum())
    f1 = 2 * tp / (k + y_v.sum())
    ax.text(k + 10, 0.95, f"predict the top k = r × A = {rule[1]:.2f} × {active} = {k} users\n"
            f"{tp} of them were active, F1 = {f1:.1%}\n"
            f"(best cut in hindsight that week: k = {k_best})", fontsize=11, va="top")
    ax.set_xlabel(f"test users sorted by predicted probability (first {top} of {len(p):,} shown)")
    ax.set_ylabel(f"P({LABEL[act].lower()} next week)")
    ax.set_title(f"Rank rule on validation week {week} ({LABEL[act]}); A = users active in the last week with data")
    ax.legend(loc="center right")
    save(fig, out, "rank_rule_example")

    # 3. example user-week rows (features the slide shows, the probability and the label)
    show = [f"own_n_{act}_7d", f"own_days_since_{act}", f"own_decay_{act}", f"own_active_weeks_{act}_8w",
            "rel_n_repos_28d", "rel_others_all_in_my_repos_7d"]
    ex = X_v[show].copy()
    ex["p"] = p
    ex["label"] = y_v
    ex["rank"] = np.argsort(np.argsort(-p)) + 1
    pick = []
    for lo, hi, lab in [(1, k, 1), (1, k, 0), (k + 1, 3 * k, 1), (3 * k, len(p), 0)]:
        c = ex[(ex["rank"] >= lo) & (ex["rank"] <= hi) & (ex["label"] == lab)]
        if len(c):
            pick.append(c.sort_values("rank").iloc[len(c) // 4])
    ex = pd.DataFrame(pick)
    ex.round(3).to_csv(out / "example_rows.csv")
    pd.DataFrame([{"week": week, "activity": act, "train_weeks": n_weeks, "ratio": rule[1], "active_last_week": active,
                   "k": k, "true_positives": tp, "f1": f1, "best_k": k_best, "n_users": len(p),
                   "auc": roc_auc_score(y_v, p), "baseline_prediction": float(model._baseline_prediction.ravel()[0]),
                   "n_trees": len(model._predictors), "n_features": len(cols),
                   "feature_set": feature_set}]).to_csv(out / "rank_rule_example.csv", index=False)
    print("  wrote example_rows.csv, rank_rule_example.csv")


# ---------------------------------------------------------------- pipeline diagram

PIPELINE = r"""
digraph pipeline {
  graph [rankdir=TB, bgcolor="#fcfcfb", fontname="Helvetica", nodesep=0.5, ranksep=0.4, pad=0.3, newrank=true];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#8a8984",
         fillcolor="#ffffff", fontcolor="#0b0b0b", margin="0.18,0.10", penwidth=1.2];
  edge  [color="#52514e", penwidth=1.4, arrowsize=0.8];

  raw   [label="GH Archive\nhourly JSON\n2026-08-01 → 11-14 20:59", fillcolor="#cde2fb"];
  pre   [label="preprocess.py\ncohort users\nanonymized"];
  db    [label="8 Parquet tables\nUsers, Repositories, PRs, Issues,\nComments, Reviews, Review comments, Pushes", fillcolor="#cde2fb"];
  ev    [label="activity events\n(user, repo, time, row time)\none stream per activity"];
  cov   [label="coverage check\nday count < 0.2 × median\n→ day missing"];
  graph_ [label="graph at time t\nusers, repos, PRs, issues\nactions of the last 56 days"];
  gnn   [label="GNN, 2 message-passing layers\ntrained on Aug 9 – Sep 13, frozen\n→ 16 numbers per user", fillcolor="#d5f0e3"];
  feat  [label="features at time t\nonly rows seen before t\n119 + 16 per user", fillcolor="#fde3d8"];
  sub   [shape=plaintext, style="", label=<
    <table border="0" cellborder="1" cellspacing="0" cellpadding="5" color="#8a8984" bgcolor="#ffffff">
      <tr><td align="left"><b>own temporal</b>: counts 7–56 d, recency, decay, active days</td></tr>
      <tr><td align="left"><b>coverage-aware</b>: rate per covered week, GH Archive volume</td></tr>
      <tr><td align="left"><b>relational</b>: repos, co-workers, owned repos, open PRs, feedback</td></tr>
      <tr><td align="left"><b>GNN embedding</b>: 16 learned numbers (not used for push)</td></tr>
    </table>>];
  ex    [label="user-week examples\nlabel = active in [w, w+7d)\ncovered weeks only"];
  gbt   [label="6 gradient-boosted\ntree classifiers\n(one per activity)", fillcolor="#fde3d8"];
  rank  [label="rank rule\npredict top r × users\nactive last covered week\nr tuned on 4 held-out weeks"];
  outp  [label="output CSV\n4,465 users × 6 activities", fillcolor="#cde2fb"];
  val   [label="time-based validation\n8 weeks Sep 20 → Nov 8\n(macro-F1 + micro-F1) / 2", style="rounded,dashed", fillcolor="#fcfcfb"];

  raw -> pre -> db;
  db -> ev;
  ev -> cov;
  ev -> feat;
  cov -> feat;
  db -> graph_ -> gnn -> feat;
  feat -> sub [arrowhead=none, style=dotted];
  feat -> ex;
  cov -> ex [style=dashed, constraint=false];
  ex -> gbt -> rank;
  rank -> outp;
  rank -> val [style=dashed];
  {rank=same; raw; pre; db}
  {rank=same; ev; cov; graph_; gnn}
  {rank=same; feat; sub}
  {rank=same; ex; gbt; rank}
  {rank=same; outp; val}
}
"""


def fig_pipeline(out):
    dot = out / "pipeline.dot"
    dot.write_text(PIPELINE)
    try:
        subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot), "-o", str(out / "pipeline.png")], check=True)
        print("  wrote pipeline.png")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  skipped pipeline.png: Graphviz `dot` not found (pipeline.dot was written)")


GNN_ARCH = r"""
digraph gnn {
  graph [rankdir=LR, bgcolor="#fcfcfb", fontname="Helvetica", nodesep=0.35, ranksep=0.9, pad=0.2];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#8a8984",
         fillcolor="#ffffff", margin="0.16,0.08", penwidth=1.2];
  edge  [color="#52514e", fontname="Helvetica", fontsize=11, fontcolor="#52514e", arrowsize=0.7, penwidth=1.3];
  user  [label="User\n{n_user} nodes\n{d_user} input features", fillcolor="#cde2fb"];
  pr    [label="PullRequest\n{n_pr} nodes\n{d_pr} input features"];
  issue [label="Issue\n{n_issue} nodes\n{d_issue} input features"];
  repo  [label="Repository\n{n_repo} nodes\n{d_repo} input features"];
  user -> pr    [label="opens, reviews,\nreview-comments"];
  user -> issue [label="opens, comments"];
  user -> repo  [label="pushes"];
  pr -> repo    [label="in"];
  issue -> repo [label="in"];
}
"""


def fig_gnn_arch(data, gnn_dir, out):
    """The heterogeneous graph the GNN runs on, with node counts and input sizes from meta.json."""
    import json
    meta_path = gnn_dir / "meta.json"
    if not meta_path.exists():
        print("  skipped gnn_architecture.png: run src.gnn --train first")
        return
    d = json.loads(meta_path.read_text())["node_inputs"]
    n = {"user": len(data.db["Users"]), "repo": len(data.db["Repositories"]),
         "pr": len(data.db["PullRequests"]), "issue": len(data.db["Issues"])}
    src = GNN_ARCH
    for k in n:
        src = src.replace("{n_" + k + "}", f"{n[k]:,}").replace("{d_" + k + "}", str(d[k]))
    dot = out / "gnn_architecture.dot"
    dot.write_text(src)
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot), "-o", str(out / "gnn_architecture.png")], check=True)
    print("  wrote gnn_architecture.png")


def fig_relational_compare(out, paths):
    """Hand-written relational features vs learned GNN embeddings, same trees and weeks."""
    if not all(p.exists() for p in paths):
        print("  skipped relational_compare.png: validation scores missing")
        return
    m = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(["week", "method"]) \
        .groupby("method")["score"].mean() * 100
    dot_plot(out, "relational_compare", "Relational information: hand-written joins vs learned GNN", [
        ("Own and coverage features only", m["model_no_relational"], MUTED),
        ("+ 19 hand-written relational features", m["model_full"], BLUE),
        ("+ 16 GNN numbers instead", m["model_no_relational_gnn"], AQUA),
        ("+ both (final model, no GNN for push)", m[FINAL], GREEN),
        ("Copy last week (baseline)", m[BASE], ORANGE)])


def fig_final(out, paths):
    """Final model vs trees without GNN vs baseline: score per week and F1 per activity."""
    if not all(p.exists() for p in paths):
        print("  skipped final_*.png: validation scores missing")
        return
    df = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(["week", "method"])
    series = [(BASE, ORANGE, "copy last week"), ("model_full", MUTED, "trees without GNN"),
              (FINAL, BLUE, "final model (trees + GNN)")]
    pv = df.pivot(index="week", columns="method", values="score") * 100
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(pv))
    for col, c, name in series:
        ax.plot(x, pv[col], color=c, marker="o", markersize=8, label=f"{name}: mean {pv[col].mean():.1f}")
    ax.set_xticks(x, [w[5:] for w in pv.index])
    ax.set_xlabel("validation week (Taiwan date of its Sunday)")
    ax.set_ylabel("score = (macro-F1 + micro-F1) / 2, %")
    wins = int((pv[FINAL] > pv[BASE]).sum())
    ax.set_title(f"Final model vs baseline on 8 held-out weeks: wins {wins} of {len(pv)}")
    ax.legend(loc="upper right")
    save(fig, out, "final_weekly")
    mean = df.groupby("method")[ACTIVITIES].mean() * 100
    n = df[df["method"] == FINAL][ACTIVITIES].notna().sum()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    xa = np.arange(len(ACTIVITIES))
    for k, (col, c, name) in enumerate(series):
        bars = ax.bar(xa + (k - 1) * 0.27, mean.loc[col], width=0.25, color=c, label=name,
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, mean.loc[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(xa, [f"{LABEL[a]}\n({n[a]} weeks)" for a in ACTIVITIES])
    ax.set_ylabel("mean F1 over scored weeks, %")
    ax.grid(axis="x", visible=False)
    ax.set_title("F1 per activity (push is scored only on weeks with push data)")
    ax.legend(loc="upper left")
    save(fig, out, "final_per_activity")


def fig_gnn(out, gnn_dir, ablation, hybrid, mix=None):
    """GNN training loss per fold, the GNN's own AUC, and the score per week of every method.
    Reads what src.gnn --train/--evaluate and src.model --validate --gnn wrote."""
    files = [gnn_dir / "history.csv", gnn_dir / "gnn_scores.csv", ablation, hybrid]
    if not all(f.exists() for f in files):
        print("  skipped: run src.gnn --train, src.gnn --evaluate and src.model --gnn first")
        return
    h, g = pd.read_csv(files[0]), pd.read_csv(files[1])
    p = pd.concat([pd.read_csv(f) for f in (ablation, hybrid, mix) if f is not None and f.exists()]).pivot_table(
        index="week", columns="method", values="score") * 100
    gs = g.set_index("week")["score"] * 100
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, ls in ((0, "-"), (1, "--")):
        d = h[h["fold"] == k]
        ax[0].plot(d["epoch"], d["train_loss"], ls, color=BLUE, lw=2, label=f"fold {k}: users it trains on")
        ax[0].plot(d["epoch"], d["other_fold_loss"], ls, color=ORANGE, lw=2, label=f"fold {k}: held-out users")
    ax[0].set(title="GNN training loss (weeks Aug 9 - Sep 13)", xlabel="epoch", ylabel="binary cross-entropy")
    ax[0].legend(fontsize=8, frameon=False)
    auc = g[[c for c in g.columns if c.startswith("auc_")]].mean()
    ax[1].barh([c[4:] for c in auc.index], auc.values, color=BLUE, height=0.6)
    for i, v in enumerate(auc.values):
        ax[1].text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9)
    ax[1].set(xlim=(0.5, 0.95), title=f"GNN alone: ROC AUC, mean of {len(g)} validation weeks")
    ax[1].invert_yaxis()
    x = range(len(p))
    for col, c, n in (("copy_last_week", MUTED, "copy last week"), ("model_full", BLUE, "trees"),
                      (FINAL if FINAL in p.columns else "model_full_gnn", AQUA, "trees + GNN")):
        ax[2].plot(x, p[col], "-o", color=c, lw=2, ms=5, label=f"{n} ({p[col].mean():.1f})")
    ax[2].plot(x, gs.reindex(p.index), "-o", color=ORANGE, lw=2, ms=5, label=f"GNN alone ({gs.mean():.1f})")
    ax[2].set_xticks(list(x))
    ax[2].set_xticklabels([w[5:] for w in p.index], fontsize=8)
    ax[2].set(title="Course score per validation week", ylabel="score (%)")
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "gnn_results.png", dpi=150)
    plt.close(fig)


def fig_training_table(data, out, users=(467, 7771), weeks=("2026-09-27", "2026-10-25", "2026-11-08")):
    """The training table of the final model (Lecture 5: entity, time, label), as the trees and the GNN build it.

    One row per (cohort user, week w) for every week that ends before the test week; label = did the user do
    the activity in [w, w + 7 days), from rows visible before the test week. A week where GH Archive misses an
    activity is not a training example for that activity (shown as "-")."""
    t = TEST_WEEK_START
    all_weeks = training_weeks(t)
    cov = {w: week_coverage(data.cov, w) for w in all_weeks}
    labels = {w: data.labels(w, t) for w in all_weeks}
    rows = []
    for u in users:
        for name in weeks:
            w = parse_week(name)
            r = {"user_id": u, "week": name}
            for a in ACTIVITIES:
                r[a] = int(labels[w].loc[u, a]) if cov[w][a] else "-"
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "training_table.csv", index=False)
    stats = []
    for a in ACTIVITIES:
        ws = [w for w in all_weeks if cov[w][a]]
        y = np.concatenate([labels[w][a].to_numpy() for w in ws]) if ws else np.array([])
        stats.append({"activity": a, "weeks": len(ws), "rows": len(y), "positives": int(y.sum()),
                      "positive_rate": float(y.mean()) if len(y) else 0.0})
    pd.DataFrame(stats).to_csv(out / "training_table_stats.csv", index=False)
    print(f"  wrote training_table.csv ({len(all_weeks)} weeks {week_name(all_weeks[0])}..{week_name(all_weeks[-1])},"
          f" {len(data.cohort):,} cohort users)")


NODE_STYLE = {"user": ("User", "#cde2fb"), "pr": ("PR", "#fde3d8"), "issue": ("Issue", "#d9f0e4"),
              "repo": ("Repo", "#fbefc9")}
REL_LABEL = {"opens_pr": "opens", "opens_issue": "opens", "comments": "comments", "reviews": "reviews",
             "review_comments": "review-comments", "pushes": "pushes", "pr_in": "in", "issue_in": "in"}


def draw_neighborhood(ax, pos, edges, me, first, fontsize=10.5):
    """Circles (filled by node type; target thick blue, 2-hop dashed) and labeled edges."""
    def label(typ, i):
        return f"{NODE_STYLE[typ][0]}\n#{i}"
    for (a, b), (k, age) in edges.items():
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0, x1], [y0, y1], color=MUTED, linewidth=1.2, zorder=1)
        ra, rb = (0.6 if a == me else 0.5), (0.6 if b == me else 0.5)   # middle of the visible segment
        f = (ra + (np.hypot(x1 - x0, y1 - y0) - ra - rb) / 2) / np.hypot(x1 - x0, y1 - y0)
        ax.text(x0 + f * (x1 - x0), y0 + f * (y1 - y0), f"{REL_LABEL[k]}, {age:.0f} d", fontsize=fontsize - 1,
                color=INK2, ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none"))
    for n, (x, y) in pos.items():
        hop = 0 if n == me else (1 if n in first else 2)
        ax.add_patch(plt.Circle((x, y), 0.6 if hop == 0 else 0.5, facecolor=NODE_STYLE[n[0]][1], zorder=3,
                                edgecolor=BLUE if hop == 0 else INK2, linewidth=2.4 if hop == 0 else 1.1,
                                linestyle="--" if hop == 2 else "-"))
        ax.text(x, y, label(*n), fontsize=fontsize if hop else fontsize + 1.5, ha="center", va="center", zorder=4,
                fontweight="bold" if hop == 0 else "normal")
    xs, ys = [x for x, _ in pos.values()], [y for _, y in pos.values()]
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(min(ys) - 0.75, max(ys) + 0.75)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_gnn_neighborhood(data, out, user=2169, week="2026-11-08"):
    """Node-level view of the GNN for one real test user: the user's 2-hop neighborhood in the graph at
    week t (gnn_neighborhood.png) and the computation tree that 2 message-passing layers build from it
    (gnn_computation.png). The edges are written to gnn_neighborhood.csv."""
    if torch is None:
        print("  skipped gnn_neighborhood.png: needs PyTorch")
        return
    from src.gnn import EDGE_WINDOW, build_graph
    t = parse_week(week)
    g = build_graph(data.db, data.events, data.cov, t)
    rels = {k: (s_, d_, ei[0].numpy(), ei[1].numpy(), ef[:, 0].numpy() * EDGE_WINDOW)
            for k, (s_, d_, ei, ef) in g["rels"].items()}

    def nbrs(typ, i):
        """(relation, neighbor type, neighbor id, age in days) in both edge directions."""
        res = []
        for k, (s_, d_, a, b, age) in rels.items():
            if s_ == typ:
                res += [(k, d_, int(b[j]), float(age[j])) for j in np.where(a == i)[0]]
            if d_ == typ:
                res += [(k, s_, int(a[j]), float(age[j])) for j in np.where(b == i)[0]]
        return res

    def key(typ, i):
        return f"{typ}_{i}"

    def label(typ, i):
        return f"{NODE_STYLE[typ][0]}\n#{i}"

    me = ("user", user)
    hop1 = nbrs(*me)
    edges, hop2 = {}, {}
    for k, typ, i, age in hop1:
        edges[(me, (typ, i))] = (k, age)
    for _, typ, i, _ in hop1:
        hop2[(typ, i)] = nbrs(typ, i)
        for k, t2, j, age in hop2[(typ, i)]:
            pair = ((t2, j), (typ, i)) if rels[k][0] == t2 and rels[k][1] == typ else ((typ, i), (t2, j))
            if (t2, j) != me and pair not in edges:
                edges[pair] = (k, age)
    rows = [{"from": f"{a[0]} #{a[1]}", "to": f"{b[0]} #{b[1]}", "relation": k, "age_days": round(age, 1)}
            for (a, b), (k, age) in edges.items()]
    pd.DataFrame(rows).to_csv(out / "gnn_neighborhood.csv", index=False)

    # 1. the neighborhood, one circle per node: neighbors on an inner ring, their neighbors outside
    first = sorted([(typ, i) for _, typ, i, _ in hop1], key=lambda n: ["repo", "pr", "issue", "user"].index(n[0]))
    pos = {me: (0.0, 0.0)}
    ang = {n: np.pi - 2 * np.pi * a / len(first) for a, n in enumerate(first)}   # clockwise from the left
    for n in first:
        pos[n] = (3.0 * np.cos(ang[n]), 1.5 * np.sin(ang[n]))
    for n in first:
        kids = [(t2, j) for _, t2, j, _ in hop2[n] if (t2, j) not in pos]
        for b, kid in enumerate(kids):
            a = ang[n] + (b - (len(kids) - 1) / 2) * 0.5
            pos[kid] = (5.4 * np.cos(a), 3.0 * np.sin(a))
    xs, ys = [x for x, _ in pos.values()], [y for _, y in pos.values()]
    w, h = max(xs) - min(xs) + 1.6, max(ys) - min(ys) + 1.5
    fig, ax = plt.subplots(figsize=(0.7 * w, 0.7 * h))
    draw_neighborhood(ax, pos, edges, me, first)
    save(fig, out, "gnn_neighborhood")

    # 2. the computation tree: layer-2 state of the user <- layer-1 states of its neighbors <- their neighbors
    lines = ['digraph ct {', 'graph [rankdir=BT, bgcolor="#fcfcfb", nodesep=0.12, ranksep=0.42, pad=0.15];',
             'node [shape=circle, style=filled, fontname="Helvetica", fontsize=10, color="#52514e", '
             'fixedsize=true, width=0.62, penwidth=1.0];',
             'edge [color="#8a8984", arrowsize=0.55];']
    lines.append(f'root [shape=box, style="rounded,filled", fixedsize=false, fillcolor="#cde2fb", color="#2a78d6", '
                 f'penwidth=2, fontsize=11, label="User #{user}: layer 2 state (64 numbers)\\n'
                 f'→ 16-number embedding → 6 probabilities"];')
    for a, (_, typ, i, _) in enumerate(hop1):
        lines.append(f'm{a} [label="{label(typ, i)}", fillcolor="{NODE_STYLE[typ][1]}"];')
        lines.append(f"m{a} -> root;")
        for b, (_, t2, j, _) in enumerate(hop2[(typ, i)]):
            me_style = ', color="#2a78d6", penwidth=2' if (t2, j) == me else ""
            lines.append(f'l{a}_{b} [label="{label(t2, j)}", fillcolor="{NODE_STYLE[t2][1]}", '
                         f'style="filled,dashed"{me_style}];')
            lines.append(f"l{a}_{b} -> m{a};")
    lines.append('{rank=same; ' + " ".join(f"m{a};" for a in range(len(hop1))) + "}")
    lines.append("}")
    dot = out / "gnn_computation.dot"
    dot.write_text("\n".join(lines))
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(dot), "-o", str(out / "gnn_computation.png")], check=True)
    print(f"  wrote gnn_neighborhood.png, gnn_computation.png (user #{user}, week {week}: "
          f"{len(hop1)} neighbors, {sum(len(v) for v in hop2.values())} at hop 2)")
    return {"user": user, "week": week, "t": t, "me": me, "pos": pos, "edges": edges, "first": first}


FK_TYPE = {"user_id": "user", "author_id": "user", "reviewer_id": "user", "repo_id": "repo", "pr_id": "pr",
           "issue_id": "issue"}


def fig_tables_to_graph(data, out, nb):
    """Worked example of the transformation: the real rows of the 8 tables behind one user's 2-hop
    neighborhood (left) and the graph the GNN gets from them (right). Entity rows become nodes, foreign
    keys become edges, and the time column becomes the edge age."""
    from src.gnn import EDGE_WINDOW
    db, t = data.db, nb["t"]
    lo = t - pd.Timedelta(days=EDGE_WINDOW)
    ids = {k: sorted(i for typ, i in nb["pos"] if typ == k) for k in NODE_STYLE}

    def when(x):
        return "-" if pd.isna(x) else (x + TAIWAN_OFFSET).strftime("%m-%d %H:%M")

    def pick(name, cols, mask, tcol):
        d = db[name].loc[mask(db[name]), cols].sort_values(tcol)
        d[tcol] = d[tcol].map(when)
        return d.astype(str).replace({"<NA>": "-", "nan": "-"})

    pairs = {(a, b) for a, b in nb["edges"]}

    def recent(d, tcol):
        return (d[tcol] >= lo) & (d[tcol] < t)

    def drawn(d, ucol, typ, col):
        """Rows whose (user, target) pair is an edge of the drawn neighborhood."""
        return pd.Series([(("user", int(u)), (typ, int(v))) in pairs if pd.notna(u) and pd.notna(v) else False
                          for u, v in zip(d[ucol], d[col])], index=d.index)

    users, repos, prs, issues = ids["user"], ids["repo"], ids["pr"], ids["issue"]
    node_tables = [
        ("Users", "user", pick("Users", ["user_id", "is_cohort", "first_seen_at"],
                               lambda d: d["user_id"].isin(users), "first_seen_at")),
        ("Repositories", "repo", pick("Repositories", ["repo_id", "first_seen_at"],
                                      lambda d: d["repo_id"].isin(repos), "first_seen_at")),
        ("PullRequests", "pr", pick("PullRequests", ["pr_id", "repo_id", "author_id", "created_at"],
                                    lambda d: d["pr_id"].isin(prs), "created_at")),
        ("Issues", "issue", pick("Issues", ["issue_id", "repo_id", "is_pull_request", "created_at"],
                                 lambda d: d["issue_id"].isin(issues), "created_at")),
    ]
    edge_tables = [
        ("IssueComments", pick("IssueComments", ["comment_id", "issue_id", "author_id", "created_at"],
                               lambda d: drawn(d, "author_id", "issue", "issue_id") & recent(d, "created_at"),
                               "created_at")),
        ("PRReviews", pick("PRReviews", ["review_id", "pr_id", "reviewer_id", "submitted_at"],
                           lambda d: drawn(d, "reviewer_id", "pr", "pr_id") & recent(d, "submitted_at"),
                           "submitted_at")),
        ("PRReviewComments", pick("PRReviewComments", ["comment_id", "pr_id", "author_id", "created_at"],
                                  lambda d: drawn(d, "author_id", "pr", "pr_id") & recent(d, "created_at"),
                                  "created_at")),
        ("Pushes", pick("Pushes", ["push_id", "user_id", "repo_id", "created_at"],
                        lambda d: drawn(d, "user_id", "repo", "repo_id") & recent(d, "created_at"),
                        "created_at")),
    ]
    edge_tables = [e for e in edge_tables if len(e[1])]

    fig = plt.figure(figsize=(17, 8.6))
    H, row_h, gap = 8.6, 0.27, 0.42          # inches

    def draw_table(x, w, y, title, sub, d, own):
        """Table with its top at y (inches from the top); returns the y below it."""
        fig.text(x / 17, 1 - y / H, title, fontsize=12, fontweight="bold", color=INK, va="top")
        fig.text((x + w) / 17, 1 - y / H, sub, fontsize=9.5, color=INK2, va="top", ha="right")
        y += 0.28
        ax = fig.add_axes([x / 17, 1 - (y + row_h * (len(d) + 1)) / H, w / 17, row_h * (len(d) + 1) / H])
        ax.axis("off")
        colors = []
        for _ in range(len(d)):
            colors.append([NODE_STYLE[own][1] if (own and j == 0) else
                           (NODE_STYLE[FK_TYPE[c]][1] if (c in FK_TYPE and j > 0) or (not own and c in FK_TYPE)
                            else "#ffffff") for j, c in enumerate(d.columns)])
        tb = ax.table(cellText=d.values, colLabels=list(d.columns), cellColours=colors, loc="upper left",
                      cellLoc="center", bbox=[0, 0, 1, 1])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9.5)
        for (r, _), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_facecolor("#efeeea")
                cell.set_text_props(fontweight="bold", color=INK2)
        return y + row_h * (len(d) + 1) + gap

    fig.text(0.006, 0.985, f"From tables to graph: user #{nb['user']} at t = {nb['week']} (Taiwan time), rows seen "
             f"before t, actions of the last {EDGE_WINDOW} days", fontsize=14, color=INK, va="top")
    y = 0.6
    fig.text(0.1 / 17, 1 - y / H, "Entity tables: each row → one node", fontsize=11.5, color=BLUE, va="top")
    y += 0.35
    for title, own, d in node_tables:
        y = draw_table(0.1, 4.6, y, title, "PK → node, FK → edge" if own in ("pr", "issue") else "PK → node", d, own)
    y = 0.6
    fig.text(5.0 / 17, 1 - y / H, "Event tables: each row → an edge between its two FKs", fontsize=11.5,
             color=ORANGE, va="top")
    y += 0.35
    for title, d in edge_tables:
        y = draw_table(5.0, 4.4, y, title, "1 row = 1 action", d, None)
    fig.text(5.0 / 17, 1 - (y - 0.1) / H,
             "Several actions on the same pair → one edge,\nwith [age / 56, exp(-age / 7), log(1 + count)];\n"
             "age = days from the last action to t.\nCell colors: the node type each key points to.\n"
             + "".join(f"PR #{r.pr_id} has no created_at, so no 'in' edge.\n" for r in node_tables[2][2].itertuples()
                       if r.created_at == "-"),
             fontsize=10, color=INK2, va="top")
    fig.text(9.65 / 17, 0.52, "→", fontsize=46, color=MUTED, ha="center", va="center")
    ax = fig.add_axes([10.0 / 17, 0.04, 6.9 / 17, 0.86])
    draw_neighborhood(ax, nb["pos"], nb["edges"], nb["me"], nb["first"], fontsize=11)
    ax.set_title("the graph the GNN sees (solid = 1 hop, dashed = 2 hops)", fontsize=11.5, color=INK2)
    handles = [Patch(facecolor=col, edgecolor=INK2, label=name) for name, col in NODE_STYLE.values()]
    ax.legend(handles=handles, loc="upper right", fontsize=10, frameon=False, ncol=4, bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "tables_to_graph")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--week", default="2026-10-04", help="held-out week for ROC and training curves")
    ap.add_argument("--rules", default=str(ROOT / "outputs" / "exp_threshold" / "model_scores.csv"))
    ap.add_argument("--ablation", default=str(ROOT / "outputs" / "exp_ablation" / "model_scores.csv"))
    ap.add_argument("--analysis", default=str(ROOT / "outputs" / "analysis"))
    ap.add_argument("--gnn", default=str(ROOT / "outputs" / "gnn"))
    ap.add_argument("--hybrid", default=str(ROOT / "outputs" / "exp_gnn" / "model_scores.csv"))
    ap.add_argument("--mix", default=str(ROOT / "outputs" / "exp_gnn_mix" / "model_scores.csv"))
    ap.add_argument("--no-models", action="store_true", help="skip figures that train models")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("pipeline")
    fig_pipeline(out)
    fig_relational_joins(out)
    fig_windows(out)
    print("data figures")
    data = Data()
    weeks = weeks_in_data(data)
    sets = active_sets(data, weeks)
    fig_coverage(data, out)
    fig_weekly_volume(data, weeks, out)
    fig_timeline(data, out)
    fig_persistence(data, sets, len(data.cohort), out)
    fig_cooccurrence(data, sets, out)
    fig_relational(data, out)
    fig_training_table(data, out)
    print("result figures")
    fig_validation(out, Path(args.rules))
    fig_per_activity(out, Path(args.rules))
    fig_decision_rules(out, Path(args.rules))
    fig_ablation(out, Path(args.ablation))
    fig_group_importance(out, Path(args.analysis))
    print("gnn")
    gnn_dir = Path(args.gnn)
    scores = [Path(args.ablation), Path(args.hybrid), Path(args.mix)]
    fig_gnn(out, gnn_dir, *scores)
    fig_gnn_arch(data, gnn_dir, out)
    nb = fig_gnn_neighborhood(data, out)
    if nb:
        fig_tables_to_graph(data, out, nb)
    fig_relational_compare(out, scores)
    fig_final(out, scores)
    if not args.no_models:
        print("model figures (trains extra models, a few minutes)")
        t = parse_week(args.week)
        fig_model_curves(data, t, out)
        fig_training_weeks(data, t, out)
        fig_rule_stability(data, out)
        if (gnn_dir / "emb").exists():   # example of the final model (with GNN columns)
            fig_tree_and_rank(Data(gnn_dir=gnn_dir), out, feature_set=FINAL[len("model_"):])
        else:
            fig_tree_and_rank(data, out)


if __name__ == "__main__":
    main()
