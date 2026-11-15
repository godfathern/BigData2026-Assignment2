"""Features of each user at a prediction time t, built from the 8 tables.

Only rows whose row time is before t are used, and "known only later" columns
(PullRequests.merged_at / closed_at, Issues.closed_at) are used only when they are before t.

Feature groups (the prefix of each column name):
  own_   the user's own activity, per activity, over several time windows (temporal)
  tot_   the user's activity over all 6 activities together
  rel_   relational: the repositories the user works in, the other users active there,
         the user's open PRs and issues, and the feedback the user receives from others
  cov_   how complete GH Archive is for each activity in recent windows (same for all users)
  acct_  how long the user has been in the data
STATIC_FEATURES lists the features that ignore time (lifetime counts only), used as the
"no temporal information" ablation.
"""
import numpy as np
import pandas as pd

from src.common import ACTIVITIES, TAIWAN_OFFSET, WEEK, week_coverage

DAY = pd.Timedelta(days=1)
WINDOWS = [7, 14, 28, 56]          # days
REPO_WINDOW = 56                   # days: repositories the user worked in recently
HALF_LIFE = 7.0                    # days, for the decayed activity count
LOOKBACK_WEEKS = 8


def _count(df, users, col=None):
    """Rows per user (or distinct `col` values per user), aligned to `users`."""
    if col is None:
        s = df.groupby("user_id").size()
    else:
        s = df.groupby("user_id")[col].nunique()
    return s.reindex(users, fill_value=0).to_numpy(dtype=float)


def _window(df, t, days):
    return df[df["t"] >= t - days * DAY]


def own_features(events, cov, users, t):
    f = {}
    for a in ACTIVITIES:
        e = events[a]
        e = e[(e["row_time"] < t) & (e["t"] < t)]
        for w in WINDOWS:
            f[f"own_n_{a}_{w}d"] = _count(_window(e, t, w), users)
        f[f"own_n_{a}_all"] = _count(e, users)
        last = e.groupby("user_id")["t"].max().reindex(users)
        f[f"own_days_since_{a}"] = ((t - last) / DAY).to_numpy(dtype=float)  # NaN: never
        e28 = _window(e, t, 28)
        f[f"own_active_days_{a}_28d"] = _count(
            e28.assign(day=(e28["t"] + TAIWAN_OFFSET).dt.normalize()), users, "day")
        e8w = _window(e, t, 7 * LOOKBACK_WEEKS)
        f[f"own_active_weeks_{a}_8w"] = _count(
            e8w.assign(wk=((t - e8w["t"]) // WEEK)), users, "wk")
        age = (t - e["t"]) / DAY
        decay = np.exp(-np.log(2) * age / HALF_LIFE)
        f[f"own_decay_{a}"] = decay.groupby(e["user_id"]).sum().reindex(users, fill_value=0).to_numpy()
        # coverage-aware: activity per covered week over 8 weeks, and the most recent
        # week in which GH Archive has this activity's data
        covered = [k for k in range(1, LOOKBACK_WEEKS + 1) if week_coverage(cov, t - k * WEEK)[a]]
        n_cov = sum(1 for k in covered)
        in_cov = np.zeros(len(users))
        for k in covered:
            lo, hi = t - k * WEEK, t - (k - 1) * WEEK
            in_cov += _count(e[(e["t"] >= lo) & (e["t"] < hi)], users)
        f[f"own_rate_{a}_per_covered_week"] = in_cov / max(n_cov, 1)
        if covered:
            k = covered[0]
            lo, hi = t - k * WEEK, t - (k - 1) * WEEK
            f[f"own_n_{a}_last_covered_week"] = _count(e[(e["t"] >= lo) & (e["t"] < hi)], users)
            f[f"cov_weeks_since_covered_{a}"] = np.full(len(users), float(k))
        else:
            f[f"own_n_{a}_last_covered_week"] = np.zeros(len(users))
            f[f"cov_weeks_since_covered_{a}"] = np.full(len(users), np.nan)
        f[f"cov_covered_weeks_{a}_8w"] = np.full(len(users), float(n_cov))
        days7 = pd.date_range((t - WEEK + TAIWAN_OFFSET).normalize(), periods=7, freq="D")
        f[f"cov_days_{a}_7d"] = np.full(len(users), float(cov.reindex(days7)[a].fillna(False).sum()))

    # how much data GH Archive captured recently for each activity, relative to a typical
    # week before t (all users in the tables); the label rate of the next week follows it
    for a in ACTIVITIES:
        e = events[a]
        e = e[(e["row_time"] < t) & (e["t"] < t)]
        weekly = e.groupby((t - e["t"]) // WEEK).size().reindex(range(LOOKBACK_WEEKS), fill_value=0)
        typical = max(float(weekly.median()), 1.0)
        f[f"cov_volume_{a}_last_week"] = np.full(len(users), weekly.iloc[0] / typical)
        f[f"cov_volume_{a}_last_4_weeks"] = np.full(len(users), weekly.iloc[:4].mean() / typical)

    allv = pd.concat([events[a][["user_id", "t", "row_time"]].assign(act=a) for a in ACTIVITIES])
    allv = allv[(allv["row_time"] < t) & (allv["t"] < t)]
    f["tot_n_7d"] = _count(_window(allv, t, 7), users)
    f["tot_n_28d"] = _count(_window(allv, t, 28), users)
    f["tot_types_28d"] = _count(_window(allv, t, 28), users, "act")
    return f


def relational_features(db, events, users, t):
    f = {}
    # user-repository interactions, from every activity table
    inter = pd.concat([events[a][["user_id", "repo_id", "t", "row_time"]].assign(act=a)
                       for a in ACTIVITIES])
    inter = inter[(inter["row_time"] < t) & (inter["t"] < t)].dropna(subset=["repo_id"])
    inter["repo_id"] = inter["repo_id"].astype("int64")
    f["rel_n_repos_all"] = _count(inter, users, "repo_id")
    f["rel_n_repos_28d"] = _count(_window(inter, t, 28), users, "repo_id")

    # activity of other users, in the repositories the user worked in during the last 56 days
    pairs = _window(inter, t, REPO_WINDOW)[["user_id", "repo_id"]].drop_duplicates()
    last7 = _window(inter, t, 7)
    repo_all = last7.groupby(["repo_id", "act"]).size().unstack(fill_value=0).reindex(columns=ACTIVITIES, fill_value=0)
    own = last7.groupby(["user_id", "repo_id", "act"]).size().unstack(fill_value=0).reindex(columns=ACTIVITIES, fill_value=0)
    m = pairs.merge(repo_all, left_on="repo_id", right_index=True, how="left").fillna(0)
    m = m.set_index(["user_id", "repo_id"])
    own = own.reindex(m.index, fill_value=0)
    others = (m[ACTIVITIES] - own[ACTIVITIES]).clip(lower=0)
    per_user = others.groupby(level="user_id").sum().reindex(users, fill_value=0)
    for a in ACTIVITIES:
        f[f"rel_others_{a}_in_my_repos_7d"] = per_user[a].to_numpy(dtype=float)
    f["rel_others_all_in_my_repos_7d"] = per_user[ACTIVITIES].sum(axis=1).to_numpy(dtype=float)
    f["rel_others_max_repo_7d"] = (others.sum(axis=1).groupby(level="user_id").max()
                                   .reindex(users, fill_value=0).to_numpy(dtype=float))
    active_users = last7.groupby("repo_id")["user_id"].nunique()
    co = pairs.assign(n=pairs["repo_id"].map(active_users).fillna(0))
    co["n"] -= co.set_index(["user_id", "repo_id"]).index.isin(
        last7[["user_id", "repo_id"]].drop_duplicates().set_index(["user_id", "repo_id"]).index)
    f["rel_active_coworkers_7d"] = co.groupby("user_id")["n"].sum().reindex(users, fill_value=0).to_numpy(dtype=float)

    # repositories the user owns
    U, R = db["Users"], db["Repositories"]
    repos = R[R["first_seen_at"] < t]
    login_of = U.set_index("user_id")["login"]
    owned = repos.merge(U[["user_id", "login"]], left_on="owner_login", right_on="login")
    f["rel_n_owned_repos"] = _count(owned, users)
    owned_act = last7.merge(owned[["repo_id", "user_id"]].rename(columns={"user_id": "owner"}), on="repo_id")
    owned_act = owned_act[owned_act["user_id"] != owned_act["owner"]]
    f["rel_others_in_owned_repos_7d"] = (owned_act.groupby("owner").size()
                                         .reindex(users, fill_value=0).to_numpy(dtype=float))

    # the user's open PRs and issues (closed_at is used only when it is before t)
    pr = db["PullRequests"]
    pr = pr[(pr["first_seen_at"] < t) & pr["author_id"].notna()].copy()
    pr["user_id"] = pr["author_id"].astype("int64")
    recent = pr["created_at"].notna() & (pr["created_at"] >= t - 56 * DAY) & (pr["created_at"] < t)
    open_ = ~(pr["closed_at"] < t) & ~(pr["merged_at"] < t)
    f["rel_open_prs_56d"] = _count(pr[recent & open_], users)
    f["rel_merged_prs_28d"] = _count(pr[(pr["merged_at"] >= t - 28 * DAY) & (pr["merged_at"] < t)], users)
    iss = db["Issues"]
    iss = iss[(iss["first_seen_at"] < t) & ~iss["is_pull_request"].astype(bool)]
    iss_recent = iss["created_at"].notna() & (iss["created_at"] >= t - 56 * DAY) & (iss["created_at"] < t)
    f["rel_open_issues_56d"] = _count(
        iss[iss_recent & ~(iss["closed_at"] < t)].dropna(subset=["author_id"])
        .assign(user_id=lambda d: d["author_id"].astype("int64")), users)
    asg = iss[iss["assignee_id"].notna() & iss_recent & ~(iss["closed_at"] < t)]
    f["rel_assigned_open_issues_56d"] = _count(asg.assign(user_id=asg["assignee_id"].astype("int64")), users)

    # feedback received: others commenting on / reviewing the user's issues and PRs
    issues_all = db["Issues"]
    issues_all = issues_all[issues_all["first_seen_at"] < t]
    ic = db["IssueComments"]
    ic = ic[ic["created_at"] < t].merge(issues_all[["issue_id", "author_id"]].rename(columns={"author_id": "owner"}), on="issue_id")
    rv = db["PRReviews"]
    rv = rv[(rv["first_seen_at"] < t) & (rv["submitted_at"] < t)].rename(columns={"submitted_at": "created_at"})
    rv = rv.merge(pr[["pr_id", "user_id"]].rename(columns={"user_id": "owner"}), on="pr_id")
    rc = db["PRReviewComments"]
    rc = rc[rc["created_at"] < t].merge(pr[["pr_id", "user_id"]].rename(columns={"user_id": "owner"}), on="pr_id")
    fb = pd.concat([ic[["owner", "author_id", "created_at"]].rename(columns={"author_id": "by"}),
                    rv[["owner", "reviewer_id", "created_at"]].rename(columns={"reviewer_id": "by"}),
                    rc[["owner", "author_id", "created_at"]].rename(columns={"author_id": "by"})])
    fb = fb.dropna(subset=["owner"])
    fb = fb[fb["owner"] != fb["by"]].rename(columns={"owner": "user_id", "created_at": "t"})
    f["rel_feedback_received_7d"] = _count(_window(fb, t, 7), users)
    f["rel_feedback_received_28d"] = _count(_window(fb, t, 28), users)
    return f


STATIC_FEATURES = [f"own_n_{a}_all" for a in ACTIVITIES] + ["rel_n_repos_all", "rel_n_owned_repos"]


def build_features(db, events, cov, users, t):
    """DataFrame of features, one row per user row id in `users`, at prediction time t (UTC)."""
    users = pd.Index(users, name="user_id")
    f = own_features(events, cov, users, t)
    f.update(relational_features(db, events, users, t))
    first = db["Users"].set_index("user_id")["first_seen_at"].reindex(users)
    first = first.where(first < t)
    f["acct_days_in_data"] = ((t - first) / DAY).to_numpy(dtype=float)
    return pd.DataFrame(f, index=users)
