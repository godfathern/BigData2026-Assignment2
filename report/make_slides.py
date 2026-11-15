"""Fill the 16-page slide deck from the figures in docs/figures and the saved results.

Usage (needs python-pptx, which the prediction pipeline itself does not use):
    python report/make_slides.py SKELETON.pptx OUT.pptx

SKELETON.pptx is the course template with its question slides duplicated to 16 pages
(1 title, 2 for Q1, 3 for Q2, 4 for Q3, 6 for Q4 and the summary). Speaker notes come from
report/video_script.md, one section per page ("## Page N").
"""
import re
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figures"
NAVY = RGBColor(0x34, 0x43, 0x94)
INK = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x52, 0x51, 0x4E)
ORANGE = RGBColor(0xC8, 0x4B, 0x1A)
TINT = RGBColor(0xEE, 0xF2, 0xFB)
WARM = RGBColor(0xFD, 0xEC, 0xE4)
FONT = "Helvetica Neue"
REPO = "https://github.com/godfathern/BigData2026-Assignment2"
TOP = 1.12          # content top under a one-line prompt or headline (inches)
TOP2 = 1.38         # content top under a two-line prompt
BOTTOM = 5.25       # content must end above the footer bar


def header(slide, headline=None, tag=None):
    """Keep the template's question tag; replace the prompt line with a headline if given."""
    box = next(sh for sh in slide.shapes if sh.has_text_frame and "Question" in sh.text_frame.text
               or sh.has_text_frame and "Assignment 2:" in sh.text_frame.text)
    box.width = Inches(9.2)
    paras = box.text_frame.paragraphs
    if tag:
        runs = paras[0].runs
        runs[0].text = tag
        for r in runs[1:]:
            r.text = ""
    if headline:
        runs = paras[1].runs
        runs[0].text = headline
        runs[0].font.size = Pt(18)
        for r in runs[1:]:
            r.text = ""
        for p in paras[2:]:
            for r in p.runs:
                r.text = ""
    return box


def text(slide, x, y, w, h, items, size=12, color=INK, bold_first=False, bullets=False, align=None,
         anchor=MSO_ANCHOR.TOP, fill=None, name=None):
    """items: list of strings or (text, dict) with keys bold, color, size."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)) \
        if fill else slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        shape.line.fill.background()
        shape.adjustments[0] = 0.08
        shape.shadow.inherit = False
    if name:
        shape.name = name
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    m = Inches(0.1) if fill else Inches(0.02)
    tf.margin_left = tf.margin_right = m
    tf.margin_top = tf.margin_bottom = Inches(0.06) if fill else 0
    for i, it in enumerate(items):
        t, o = (it, {}) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        p.space_after = Pt(o.get("after", 4))
        segs = o.get("segs") or [(("• " if bullets and not o.get("nobullet") else "") + t,
                                  o.get("bold", bold_first and i == 0))]
        for seg, b in segs:
            r = p.add_run()
            r.text = seg
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = b
            r.font.color.rgb = o.get("color", color)
    return shape


def image(slide, path, x, y, w=None, h=None, name=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    pic.name = name or Path(path).stem
    return pic


def stat(slide, x, y, w, big, small, color=NAVY, fill=TINT):
    text(slide, x, y, w, 0.95, [(big, {"bold": True, "size": 22, "color": color, "after": 0}),
                                (small, {"size": 10, "color": MUTED, "after": 0})],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, fill=fill)


def notes(path):
    """{page: notes text} from the '## Page N' sections of the video script."""
    out, cur = {}, None
    for line in Path(path).read_text().splitlines():
        m = re.match(r"## Page (\d+)", line)
        if m:
            cur = int(m.group(1)); out[cur] = []
        elif cur and not line.startswith("#"):
            out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def main(skeleton, out_path):
    prs = Presentation(skeleton)
    s = list(prs.slides)
    val = pd.read_csv(ROOT / "outputs" / "exp_threshold" / "model_scores.csv")
    abl = pd.read_csv(ROOT / "outputs" / "exp_ablation" / "model_scores.csv")
    mean = val.groupby("method")["score"].mean() * 100
    amean = abl.groupby("method")["score"].mean() * 100
    pv = val.pivot(index="week", columns="method", values="score")
    wins = int((pv["model_full_rank"] > pv["copy_last_week"]).sum())
    ex = pd.read_csv(FIG / "example_rows.csv", index_col=0)
    rr = pd.read_csv(FIG / "rank_rule_example.csv").iloc[0]

    # 1. title
    sl = s[0]
    for sh in sl.shapes:
        if sh.has_text_frame and "Assignment 2:" in sh.text_frame.text:
            sh.left, sh.width = Inches(0.5), Inches(9.0)
    text(sl, 1.0, 3.05, 8.0, 0.3, [("Phan Tung Bui  ·  Student ID: 115550809", {"size": 14, "color": NAVY})],
         align=PP_ALIGN.CENTER)
    text(sl, 1.0, 3.4, 8.0, 0.3, [(REPO, {"size": 11, "color": MUTED})], align=PP_ALIGN.CENTER)

    # 2. Q1 schema graph + time period
    sl = s[1]
    image(sl, ROOT / "docs" / "schema_graph.png", 0.45, 1.15, h=4.08)
    text(sl, 5.45, 1.15, 4.1, 1.45, [
        ("Dataset time period (UTC)", {"bold": True, "size": 13, "color": NAVY}),
        ("Start: 2026-08-01 00:00", {"size": 12}),
        ("End: 2026-11-14 20:59 (2,541 hourly files)", {"size": 12}),
        ("Validation and the final test prediction use this same period.", {"size": 11, "color": MUTED}),
    ], fill=TINT)
    rows = [("Users", "11,304"), ("Repositories", "25,599"), ("PullRequests", "46,214"), ("Issues", "29,919"),
            ("IssueComments", "16,572"), ("PRReviews", "13,682"), ("PRReviewComments", "10,630"),
            ("Pushes", "130,485")]
    tbl = sl.shapes.add_table(len(rows) + 1, 2, Inches(5.45), Inches(2.75), Inches(4.1), Inches(2.0)).table
    tbl.columns[0].width = Inches(2.5); tbl.columns[1].width = Inches(1.6)
    for i, (a, b) in enumerate([("Table (8 nodes, 20 FK edges)", "Rows")] + rows):
        for j, v in enumerate((a, b)):
            c = tbl.cell(i, j)
            c.text = v
            c.margin_top = c.margin_bottom = Inches(0.02)
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(10); r.font.name = FONT; r.font.bold = i == 0
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
    text(sl, 5.45, 4.85, 4.1, 0.35, [("Underlined = primary key, FK = foreign key, FK* = known only later. "
                                      "Drawn with Graphviz from SCHEMA.md.", {"size": 9, "color": MUTED})])

    # 3. Q1 coverage
    sl = s[2]
    header(sl, "The period in practice: GH Archive coverage is very uneven")
    image(sl, FIG / "coverage_heatmap.png", 0.45, TOP, w=9.1)
    text(sl, 0.45, 3.85, 9.1, 1.3, [
        "Daily events per activity relative to the median day; a day under 0.2× the median counts as missing (×).",
        "August: PR-related tables hold about a quarter of a typical week. Aug 30 – Sep 13: 5 to 11× a typical week.",
        "Push is missing on most days from Oct 26 to Nov 13, so push can only be validated until Oct 4.",
        ("Consequence: the same user looks more or less active depending on the week, so the model must "
         "know which weeks are reliable (Question 3).", {"bold": True, "color": NAVY}),
    ], size=12, bullets=True)

    # 4. Q2 relational joins
    sl = s[3]
    image(sl, FIG / "relational_joins.png", 0.45, TOP2 + 0.05, w=9.1)
    text(sl, 0.45, 3.45, 4.4, 1.75, [
        ("Idea: describe a user by the graph around them", {"bold": True, "color": NAVY, "size": 13}),
        "User → 6 activity tables → Repositories → other users: who else works where I work.",
        "Users.login = Repositories.owner_login: repositories I own.",
        "My PRs and issues ← comments and reviews by others: feedback I receive.",
    ], size=11, bullets=False)
    text(sl, 5.15, 3.45, 4.4, 1.75, [
        ("19 relational features per user and week", {"bold": True, "color": NAVY, "size": 13}),
        "Computed only from rows whose row time is before the prediction time t.",
        "Known-only-later columns (closed_at, merged_at) are used only if they are before t, e.g. to decide "
        "whether a PR is still open at t.",
    ], size=11, fill=TINT)

    # 5. Q2 evidence
    sl = s[4]
    header(sl, "Observation: activities are linked, repositories are rarely shared")
    image(sl, FIG / "cooccurrence.png", 0.45, TOP, h=4.05)
    image(sl, FIG / "relational_graph.png", 5.35, TOP, w=4.2)
    text(sl, 5.35, 2.5, 4.2, 2.7, [
        "Same-week links: 64% of users who write a PR review comment also submit a PR review; "
        "over 70% of users of any activity also push.",
        "So one model per activity still uses all 6 tables: the features of every activity feed every model.",
        "Only 11% of cohort users share a repository with another cohort user: the tables keep only the cohort's own "
        "actions, so the user–repository graph is sparse.",
    ], size=11, bullets=True)

    # 6. Q2 result
    sl = s[5]
    header(sl, "Result: relational features help a little, mostly through owned repositories")
    image(sl, FIG / "group_importance.png", 0.45, TOP, w=6.1)
    text(sl, 0.45, 3.78, 6.1, 0.25, [("AUC drop on held-out week Oct 4 when a feature group is shuffled "
                                     "(3 repeats).", {"size": 9, "color": MUTED})])
    stat(sl, 0.45, 4.15, 1.9, f"{amean['model_full']:.1f}", "mean score, all features")
    stat(sl, 2.55, 4.15, 1.9, f"{amean['model_no_relational']:.1f}", "without relational", color=MUTED)
    stat(sl, 4.65, 4.15, 1.9, "0.012", "AUC drop for PR review (owned repos)", color=ORANGE, fill=WARM)
    text(sl, 6.8, TOP, 2.75, 4.0, [
        "Scores are means over 8 held-out weeks of (macro-F1 + micro-F1) / 2, in %.",
        "Owners review the PRs sent to their repositories, so owned repositories help PR-review prediction.",
        "Repositories and co-workers lower comment and push AUC by 0.004–0.007.",
        "Own activity (recency, decay) dominates; the relational signal is limited by the sparse graph.",
    ], size=11, bullets=True)

    # 7. Q3 windows
    sl = s[6]
    image(sl, FIG / "time_windows.png", 0.45, TOP2 + 0.02, h=3.25)
    text(sl, 8.05, TOP2 + 0.1, 1.5, 3.1, [
        ("One example", {"bold": True, "color": NAVY}),
        "= (user, week).",
        "Features at t = the week's start.",
        "Label = did the user do the activity in [t, t+7d)?",
        "Weeks start Sunday 00:00 Taiwan, like the test week.",
    ], size=10, fill=TINT)

    # 8. Q3 temporal features
    sl = s[7]
    header(sl, "Temporal features: recent activity predicts next week, then fades")
    image(sl, FIG / "persistence.png", 0.45, TOP, w=5.7)
    text(sl, 6.35, TOP, 3.2, 3.0, [
        ("For each of the 6 activities", {"bold": True, "color": NAVY, "size": 12, "nobullet": True}),
        "counts in the last 7, 14, 28, 56 days and lifetime",
        "days since the last event",
        "active days (28 d) and active weeks (8 w)",
        "decayed count, half-life 7 days",
        "events per week that has data, last week with data",
        "all activities together: 7 d, 28 d, number of types",
    ], size=11, bullets=True)
    stat(sl, 6.35, 4.2, 3.2, "0.05 – 0.23", "AUC drop when recency and decay features are shuffled")
    text(sl, 0.45, 4.0, 5.7, 1.2, [
        "Users active in a week are 34–67% likely to do it again the next week: 4 to 10× the average user "
        "(push: 1.7×, since many users push every week). The chance falls over 8 weeks.",
    ], size=11)

    # 9. Q3 missing data
    sl = s[8]
    header(sl, "Temporal data quality: learn only from weeks that have data")
    image(sl, FIG / "weekly_volume.png", 0.45, TOP, w=5.6)
    text(sl, 6.25, TOP, 3.3, 4.1, [
        ("1. Detect", {"bold": True, "color": NAVY, "nobullet": True}),
        ("A day is missing if its count is under 0.2× the median day; a week is missing if more than 1 day is.",
         {"nobullet": True}),
        ("2. Skip", {"bold": True, "color": NAVY, "nobullet": True}),
        ("Missing weeks are left out of training and scoring for that activity, so missing data is never "
         "learned as inactivity.", {"nobullet": True}),
        ("3. Adapt", {"bold": True, "color": NAVY, "nobullet": True}),
        ("Features say how complete recent weeks were (rate per week with data, volume vs the median), and "
         "the decision rule scales with last week's volume (Question 4).", {"nobullet": True}),
    ], size=11)
    text(sl, 0.45, 4.05, 5.6, 1.1, [
        ("Even in weeks with data, volume changes by up to 10×, so a raw count from one week is not comparable "
         "with another week. Grey weeks are skipped for that activity only.", {"size": 11, "color": MUTED}),
    ])

    # 10. Q3 validation over time
    sl = s[9]
    header(sl, "Time-based validation: train only on the past, predict the next week")
    image(sl, FIG / "time_split.png", 0.45, TOP, w=5.9)
    image(sl, FIG / "training_weeks.png", 0.45, 3.28, h=1.95)
    text(sl, 6.6, TOP, 2.95, 4.1, [
        "8 validation weeks, Sep 20 → Nov 8, each with an expanding training window.",
        "Training labels use only rows visible before the predicted week.",
        "The decision ratio is tuned on the last 4 weeks with data, each held out once.",
        "Held-out AUC peaks with the 4 to 5 most recent weeks; older weeks add little (one week tested).",
    ], size=11, bullets=True)
    text(sl, 4.75, 3.35, 1.8, 1.8, [("AUC vs number of recent training weeks, held-out week Oct 4.",
                                     {"size": 9, "color": MUTED})])

    # 11. Q4 framework
    sl = s[10]
    image(sl, FIG / "pipeline.png", 0.45, TOP2, w=9.1)

    # 12. Q4 one prediction
    sl = s[11]
    header(sl, "How one prediction is made, with real users")
    hdr = ["User", "Open PRs\nlast 7 d", "Days since\nlast PR", "Decayed\nPR count", "Active weeks\n(of 8)",
           "Repos\n(28 d)", "Others' events\nin my repos (7 d)", "P(open PR)", "Rank", "Opened\na PR?"]
    tbl = sl.shapes.add_table(len(ex) + 1, len(hdr), Inches(0.45), Inches(TOP), Inches(9.1), Inches(1.9)).table
    widths = [0.6, 0.8, 0.9, 0.85, 0.95, 0.7, 1.25, 0.85, 0.6, 0.6]
    for j, wd in enumerate(widths):
        tbl.columns[j].width = Inches(wd * 9.1 / sum(widths))
    for i in range(len(ex) + 1):
        if i == 0:
            vals = hdr
        else:
            r = ex.iloc[i - 1]
            ds = "never" if pd.isna(r.iloc[1]) else f"{r.iloc[1]:.1f}"
            vals = [f"#{ex.index[i - 1]}", f"{r.iloc[0]:.0f}", ds, f"{r.iloc[2]:.2f}", f"{r.iloc[3]:.0f}",
                    f"{r.iloc[4]:.0f}", f"{r.iloc[5]:.0f}", f"{r['p']:.3f}", f"{r['rank']:.0f}",
                    "yes" if r["label"] else "no"]
        for j, v in enumerate(vals):
            c = tbl.cell(i, j)
            c.text = v
            c.margin_left = c.margin_right = Inches(0.03)
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.size = Pt(9 if i == 0 else 11); run.font.name = FONT; run.font.bold = i == 0
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
    text(sl, 0.45, 3.2, 9.1, 0.3, [(f"Real test users on validation week {rr['week']} (6 of 119 features shown, "
                                    "user ids are anonymized row numbers).", {"size": 9, "color": MUTED})])
    steps = [("1  Features", "119 numbers per user at time t, from rows seen before t"),
             ("2  Classifier", "one model per activity gives P(active next week)"),
             ("3  Rank", f"sort all {int(rr['n_users']):,} test users by P"),
             ("4  Decide", "predict 1 for the top k users (rank rule, page 14)")]
    for i, (a, b) in enumerate(steps):
        text(sl, 0.45 + i * 2.32, 3.65, 2.15, 1.25, [(a, {"bold": True, "color": NAVY, "size": 13}),
                                                   (b, {"size": 11})], fill=TINT if i % 2 == 0 else WARM)

    # 13. Q4 inside the model
    sl = s[12]
    header(sl, "Inside the classifier: 200 small trees added together")
    image(sl, FIG / "tree_example.png", 0.7, TOP, w=8.6)
    text(sl, 0.45, 3.97, 9.1, 0.25, [(f"First of 200 trees, open-PR model for week {rr['week']}: top 3 levels of up to "
                                      f"31 leaves; {int(rr['train_weeks'])} weeks × 5,881 cohort users = 70,572 examples.",
                                      {"size": 9, "color": MUTED})])
    text(sl, 0.45, 4.3, 4.45, 0.88, [
        ("score(x) = b + Σ tree_m(x),  m = 1 … 200", {"bold": True, "color": NAVY, "size": 12}),
        (f"P = 1 / (1 + e^-score);  b = {rr['baseline_prediction']:.2f} = log-odds of the base rate", {"size": 11}),
    ], fill=TINT)
    text(sl, 5.1, 4.3, 4.45, 0.88, [
        ("Gradient-boosted trees (scikit-learn)", {"bold": True, "color": NAVY, "size": 12}),
        ("Each tree corrects the trees before it; leaf values × learning rate 0.05; leaves ≥ 40 examples; L2 = 1.0", {"size": 11}),
    ], fill=TINT)

    # 14. Q4 decision rule
    sl = s[13]
    header(sl, "Decision rule: how many users to predict as active")
    image(sl, FIG / "rank_rule_example.png", 0.45, TOP, w=5.5)
    image(sl, FIG / "decision_rules.png", 0.45, 3.5, h=1.72)
    text(sl, 6.15, TOP, 3.4, 4.1, [
        ("Problem", {"bold": True, "color": NAVY, "nobullet": True}),
        ("A fixed probability cutoff does not transfer: GH Archive captures a different share of GitHub "
         "every week.", {"nobullet": True}),
        ("Rank rule", {"bold": True, "color": NAVY, "nobullet": True}),
        ("k = r × A, where A = users active in the last week with data. r = median of the best k / A over the last "
         "4 weeks with data, each predicted by a model trained without it.", {"nobullet": True}),
        ("Effect", {"bold": True, "color": NAVY, "nobullet": True}),
        (f"Mean score {mean['model_full_rank']:.1f} vs {mean['model_full_lowo']:.1f} for the best probability "
         f"cutoff and {mean['copy_last_week']:.1f} for the baseline.", {"nobullet": True}),
    ], size=11)

    # 15. Q4 results
    sl = s[14]
    header(sl, "Results on 8 held-out weeks: the model beats copy-last-week")
    image(sl, FIG / "validation_weekly.png", 0.45, TOP, w=4.45)
    image(sl, FIG / "per_activity.png", 5.1, TOP, w=4.45)
    stats = [(f"{mean['model_full_rank']:.1f} vs {mean['copy_last_week']:.1f}", "mean score, model vs baseline"),
             (f"{wins} of {len(pv)}", "weeks won by the model"),
             ("0.82 – 0.89", "ROC AUC per activity (week Oct 4)"),
             (f"−{amean['model_full'] - amean['model_no_temporal']:.1f} / −{amean['model_full'] - amean['model_no_relational']:.1f}",
              "without temporal / relational features")]
    for i, (a, b) in enumerate(stats):
        stat(sl, 0.45 + i * 2.32, 4.25, 2.15, a, b)
    text(sl, 0.45, 3.4, 9.1, 0.7, [
        "Score = (macro-F1 + micro-F1) / 2 from the course's evaluate.py; activities without data in a week are skipped. "
        "The model is worse than the baseline only on PR review comments (30.0 vs 31.5).",
    ], size=10, color=MUTED)

    # 16. summary
    sl = s[15]
    header(sl, "What worked, what limits the model, and how to reproduce it", tag="Summary")
    cards = [("What worked", ["Recency and decayed counts", "Learning only from weeks with data",
                              "Rank rule that scales with data volume", "Strict time cut: rows seen before t"]),
             ("Limits", ["Sparse relational graph: tables hold only the cohort's own actions",
                         "Push can only be validated up to the week of Oct 4", "Week-to-week noise from GH Archive volume"]),
             ("Next steps", ["Fewer boosting rounds: held-out loss is lowest after 15–45 rounds for open PR, open issue and push",
                             "Graph model on the user–repository graph", "Retrain with the days up to the test week"])]
    for i, (h, its) in enumerate(cards):
        text(sl, 0.45 + i * 3.08, TOP + 0.05, 2.92, 2.2, [(h, {"bold": True, "color": NAVY, "size": 14, "nobullet": True})]
             + [(t, {}) for t in its], size=11, bullets=True, fill=TINT if i != 1 else WARM)
    text(sl, 0.45, 3.6, 9.1, 1.05, [
        ("Code: " + REPO, {"bold": True, "color": NAVY, "size": 12}),
        ("python -m src.model --test --out output_115550809.csv   (about 3 minutes; README lists every step)",
         {"size": 11, "color": MUTED}),
    ])

    n = notes(ROOT / "report" / "video_script.md")
    for i, sl in enumerate(s, 1):
        if i in n:
            sl.notes_slide.notes_text_frame.text = n[i]
    prs.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
