"""Shared definitions: loading the tables, test weeks, the 6 activities and data coverage.

Times in the tables are UTC. Weeks follow the test week (2026-11-22 to 11-29, Taiwan time):
they start on Sunday 00:00 Taiwan time (UTC+8), which is Saturday 16:00 UTC, and last 7 days.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "processed" / "db"
TEST_INPUT = ROOT / "submission" / "test_input.csv"

ACTIVITIES = ["open_pr", "open_issue", "issue_comment", "pr_review", "pr_review_comment", "push"]
TABLES = ["Users", "Repositories", "PullRequests", "Issues", "IssueComments",
          "PRReviews", "PRReviewComments", "Pushes"]

# Time when a row appears in the data (SCHEMA.md). Inputs at prediction time t may only use
# rows whose row time is before t.
ROW_TIME = {"Users": "first_seen_at", "Repositories": "first_seen_at",
            "PullRequests": "first_seen_at", "Issues": "first_seen_at",
            "IssueComments": "created_at", "PRReviews": "first_seen_at",
            "PRReviewComments": "created_at", "Pushes": "created_at"}

TAIWAN_OFFSET = pd.Timedelta(hours=8)
WEEK = pd.Timedelta(days=7)
TEST_WEEK_START = pd.Timestamp("2026-11-22 00:00") - TAIWAN_OFFSET  # 2026-11-21 16:00 UTC


def load_db(db_dir=DEFAULT_DB):
    db_dir = Path(db_dir)
    return {t: pd.read_parquet(db_dir / f"{t}.parquet") for t in TABLES}


def taiwan_week_start(ts):
    """Start (in UTC) of the Sunday-00:00-Taiwan week that contains each UTC timestamp."""
    local = pd.to_datetime(ts) + TAIWAN_OFFSET
    days_since_sunday = (local.dt.weekday + 1) % 7
    sunday = local.dt.normalize() - pd.to_timedelta(days_since_sunday, unit="D")
    return sunday - TAIWAN_OFFSET


def parse_week(text):
    """'2026-10-04' (a Sunday, Taiwan date) -> UTC start of that week."""
    day = pd.Timestamp(text)
    if day.weekday() != 6:
        raise ValueError(f"{text} is not a Sunday; weeks start on Sunday 00:00 Taiwan time")
    return day - TAIWAN_OFFSET


def week_name(start_utc):
    """UTC week start -> Taiwan date of its Sunday, e.g. '2026-10-04'."""
    return (start_utc + TAIWAN_OFFSET).strftime("%Y-%m-%d")


def activity_events(db):
    """One frame per activity with columns user_id, repo_id, t (when it happened) and
    row_time (when the row became visible in the data). Covers every user in the tables."""
    pr, iss = db["PullRequests"], db["Issues"]
    issues = iss[~iss["is_pull_request"].astype(bool)]
    spec = {
        "open_pr": (pr, "author_id", "created_at", "first_seen_at"),
        "open_issue": (issues, "author_id", "created_at", "first_seen_at"),
        "issue_comment": (db["IssueComments"], "author_id", "created_at", "created_at"),
        "pr_review": (db["PRReviews"], "reviewer_id", "submitted_at", "first_seen_at"),
        "pr_review_comment": (db["PRReviewComments"], "author_id", "created_at", "created_at"),
        "push": (db["Pushes"], "user_id", "created_at", "created_at"),
    }
    out = {}
    for act, (df, ucol, tcol, rcol) in spec.items():
        e = pd.DataFrame({"user_id": df[ucol], "repo_id": df["repo_id"], "t": df[tcol],
                          "row_time": df[rcol]})
        e = e.dropna(subset=["user_id", "t"])
        e["user_id"] = e["user_id"].astype("int64")
        out[act] = e.reset_index(drop=True)
    return out


def data_hours(db):
    """First and last hour covered by the tables (from the latest row times)."""
    times = pd.concat([db[t][c].dropna() for t, c in ROW_TIME.items()])
    return times.min().floor("h"), times.max().ceil("h")


def daily_coverage(events, db, min_ratio=0.2):
    """Per Taiwan day and activity: True if GH Archive seems to have that activity's data.

    A day counts as missing when its number of events is below `min_ratio` times the median
    daily count of that activity, or when it lies outside the downloaded period. Only the
    8 tables are used for this check.
    """
    start, end = data_hours(db)
    days = pd.date_range((start + TAIWAN_OFFSET).normalize(), (end + TAIWAN_OFFSET).normalize(), freq="D")
    cov = pd.DataFrame(index=days)
    first_full = (start + TAIWAN_OFFSET).ceil("D")   # days before this are incomplete
    last_full = (end + TAIWAN_OFFSET).normalize()  # days from here on are incomplete
    for act, e in events.items():
        local_day = (e["t"] + TAIWAN_OFFSET).dt.normalize()
        counts = local_day.value_counts().reindex(days, fill_value=0)
        inside = (days >= first_full) & (days < last_full)
        median = counts[inside].median()
        cov[act] = inside & (counts >= min_ratio * median)
        cov[act + "_n"] = counts.values
    return cov


def week_coverage(cov, week_start, max_missing_days=1):
    """Activities whose data is (mostly) present in the week starting at week_start (UTC)."""
    first_day = (week_start + TAIWAN_OFFSET).normalize()
    days = pd.date_range(first_day, periods=7, freq="D")
    present = cov.reindex(days)[ACTIVITIES].fillna(False).astype(bool)
    return {a: int((~present[a]).sum()) <= max_missing_days for a in ACTIVITIES}


def user_lookup(db):
    """Map between Users.user_id (row number) and github_user_id (the UserID of the output)."""
    u = db["Users"]
    return dict(zip(u["github_user_id"], u["user_id"])), dict(zip(u["user_id"], u["github_user_id"]))


def load_users(path=TEST_INPUT):
    return pd.read_csv(path)["UserID"].astype("int64").tolist()


def to_output(user_ids, table):
    """Users (github ids) x activities 0/1 frame in the exact output format."""
    out = pd.DataFrame({"UserID": user_ids})
    for a in ACTIVITIES:
        out[a] = table.get(a, pd.Series(0, index=out.index)).astype(int).values
    return out
