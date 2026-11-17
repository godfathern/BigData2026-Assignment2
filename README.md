# BigData2026-Assignment2

**Updates are marked with ⭐.**

In this assignment you predict what GitHub users will do in the coming week. For each test
user, you predict which of 6 activities (opening a pull request, pushing code, and so on) the
user will perform during the test week.

## Data Source

All data used in this project comes from [GH Archive](https://www.gharchive.org/), a public
archive of GitHub events, available at https://www.gharchive.org/. The raw hourly files are
downloaded from GH Archive with `scripts/download_gharchive.sh` and turned into the 8 tables
with the provided `scripts/preprocess.py`. No other data source is used: no GitHub API, no
other GH Archive event types and no other websites.

- **Period used:** GH Archive hours from 2026-08-01 00:00 UTC to 2026-11-14 20:00 UTC
  (2,541 hourly files; the last hour file covers 20:00 to 20:59).
- **Download:** `scripts/download_gharchive.sh 2026-08-01 2026-11-14 data/gharchive 16 20`
- **Build the tables:** `python scripts/preprocess.py --raw data/gharchive --out data/processed`

This data is used for educational purposes within this course only.

## How to run our pipeline

Run every command from the repository root. Times in the tables are UTC; a week starts on
Sunday 00:00 Taiwan time, like the test week (2026-11-22 to 11-29).

```bash
# 1. Download the GH Archive hour files and build the 8 tables (see Data Source)
scripts/download_gharchive.sh 2026-08-01 2026-11-14 data/gharchive 16 20
python scripts/preprocess.py --raw data/gharchive --out data/processed

# 2. Answers of a past week (output format), plus the activities with missing data
python -m src.make_labels --week 2026-09-27

# 3. Copy-last-week baseline for a past week, or for the test week
python -m src.baseline --week 2026-09-27
python -m src.baseline --test --fallback --out outputs/test_baseline_fallback.csv

# 4. Score the baselines on past weeks with the course's scoring
python -m src.validate --first 2026-09-06 --last 2026-11-08

# 5. Validate the model against the baseline on past weeks (each week: train only on
#    weeks that end before it): the three decision rules, then the ablations (~30 min)
python -m src.model --validate --first 2026-09-20 --last 2026-11-08 \
    --threshold week lowo rank --out outputs/exp_threshold
python -m src.model --validate --first 2026-09-20 --last 2026-11-08 \
    --features full no_relational no_temporal --out outputs/exp_ablation

# 6. Feature-group importance on a held-out week
python -m src.analysis --week 2026-10-04

# 6a. GNN on the relational entity graph (needs PyTorch, see below; ~5 min on 1 CPU thread):
#     trains on weeks Aug 9 - Sep 13, writes the 16 embedding numbers of every week to outputs/gnn/emb/
python -m src.gnn --train --out outputs/gnn
python -m src.gnn --evaluate --out outputs/gnn            # the GNN alone on the validation weeks
#     trees + GNN embeddings on the same 8 weeks (~20 min, then ~10 min)
python -m src.model --validate --first 2026-09-20 --last 2026-11-08 \
    --features full_gnn no_relational_gnn --gnn outputs/gnn --out outputs/exp_gnn
python -m src.model --validate --first 2026-09-20 --last 2026-11-08 \
    --features full_gnn_except_push --gnn outputs/gnn --out outputs/exp_gnn_mix

# 6b. Figures for the slides, saved in docs/figures/ (~5 min; --no-models: ~10 s)
python -m src.figures

# 7. Final output (submitted model): trees with the GNN columns for every activity but push,
#    trained on every complete week, predicting the test week (~2 min)
python -m src.model --test --features full_gnn_except_push --gnn outputs/gnn --out output_115550809.csv
python scripts/evaluate.py --pred output_115550809.csv --input submission/test_input.csv
```

Install the requirements first: `pip install -r requirements.txt` (Python 3.9+; Graphviz
is only needed to draw the schema graph and the diagrams). The GNN also needs PyTorch:
`pip install -r requirements-gnn.txt` (CPU only; we used a separate virtual environment).
Training is deterministic: the trees use a fixed seed, and the GNN uses a fixed seed and
1 CPU thread, because multi-threaded sums in PyTorch change the last digits from run to run.

**Validation results** (mean score over the 8 weeks Sep 20 – Nov 8, course scoring):

| Method | Score |
|---|---|
| Copy last week (baseline) | 40.3 |
| GNN alone (frozen at Sep 13) | 39.5 |
| Trees, own and coverage features only | 42.8 |
| Trees, all 119 features | 43.0 |
| Trees, own features + 16 GNN numbers | 43.3 |
| **Trees, 119 features + 16 GNN numbers except for push (submitted)** | **43.7** |

- `src/common.py`: loads the tables; defines the weeks, the 6 activities and when each
  row becomes visible; detects days where GH Archive is missing an activity.
- `src/make_labels.py`: which users did each activity during a week. Activities whose
  data is missing that week are written to a `.skip.txt` file and not scored.
- `src/baseline.py`: predicts 1 if the user did the activity in the 7 days before the
  week, using only rows visible before the week starts. `--fallback` copies the most
  recent week that has the activity's data when the last week is missing it.
- `src/validate.py`: runs both baselines on each past week and writes
  `outputs/validation/scores.csv`, using `scores()` from `scripts/evaluate.py`.
- `src/features.py`: about 120 features per user at a prediction time t, from rows visible
  before t only: the user's own activity over 1 to 8 weeks, recency and decayed counts,
  activity per week in which GH Archive has data, the activity of other users in the
  user's repositories, owned repositories, open PRs and issues, feedback received, and how
  much data GH Archive captured recently.
- `src/gnn.py`: a graph neural network on the 8 tables. At each week t, users, repositories,
  pull requests and issues are nodes, and the actions of the last 56 days (rows seen before
  t) are edges with their age as edge features. Two message-passing layers give each user
  16 numbers. It is trained once on the weeks up to Sep 13 (labels visible before the first
  validation week) on 2 folds of users, so a user's numbers come from the model that did not
  see that user's labels; then it is frozen and embeds every week up to the test week.
- `src/model.py`: one gradient-boosted tree classifier (scikit-learn) per activity, trained
  on (user, week) examples from the weeks in which GH Archive has that activity's data.
  With `--gnn`, the GNN numbers are extra features (`full_gnn_except_push`: all activities
  but push, where they did not help in validation).
  The number of users predicted 1 is a ratio, tuned on held-out weeks, of the users active
  in the last week with data, so it adapts to how much GH Archive captured.
- `src/analysis.py`: drop in ROC AUC when each feature group is shuffled.
- `src/figures.py`: every chart of the slides as PNG files in `docs/figures/`: GH Archive
  coverage, weekly volume, the time-based split, how long activity persists, which
  activities happen together, the user-repository graph, model vs baseline per week and
  per activity, decision rules, ablations, feature-group importance, ROC curves, log loss
  per boosting round, AUC vs number of training weeks, the pipeline diagram, the GNN graph,
  its training loss and results, and the final model vs the baseline. It also writes
  `training_table.csv`: example rows of the final model's training table (one row per user and
  week, label = did the activity that week, "-" = week missing in GH Archive), and its size per activity.
  `gnn_neighborhood.png` and `gnn_computation.png` show the GNN at node level for one real test user:
  its 2-hop neighborhood in the graph at Nov 8 (edges in `gnn_neighborhood.csv`) and the computation
  tree of the 2 message-passing layers (needs PyTorch).
  `tables_to_graph.png` is a worked example of the transformation for that user: the real rows of the
  tables (entity rows → nodes, event rows → edges between their foreign keys) next to the resulting graph.

This repository contains:

```
assignment2/
+-- README.md                  # download, build the tables, submit
+-- requirements.txt           # Python packages
+-- requirements-gnn.txt       # PyTorch, for the GNN
+-- SCHEMA.md                  # every column, explained
+-- scripts/
|   +-- preprocess.py          # builds the 8 tables from GH Archive
|   +-- download_gharchive.sh  # downloads the GH Archive hour files for a date range
|   +-- schema_graph.py        # draws the schema graph (docs/schema_graph.*) from SCHEMA.md
|   +-- evaluate.py            # checks the format, computes the score
|   +-- cohort.txt             # contains 9,000 anonymized user IDs (read by preprocess.py)
+-- src/
|   +-- common.py              # tables, weeks, activities, missing-data check
|   +-- make_labels.py         # answers of a week
|   +-- baseline.py            # copy-last-week baseline
|   +-- validate.py            # scores of the baselines on past weeks
|   +-- features.py            # temporal and relational features of each user
|   +-- gnn.py                 # graph neural network, embeddings used by the trees
|   +-- model.py               # per-activity gradient-boosted trees, validation, test output
|   +-- analysis.py            # feature-group importance
|   +-- figures.py             # charts for the slides
+-- docs/
|   +-- schema_graph.png/.pdf/.svg/.dot  # schema graph: 8 tables, PKs, FKs (Question 1)
|   +-- figures/               # charts written by src/figures.py
+-- submission/
    +-- test_input.csv         # official test users
    +-- sample_submission.csv  # example output in the correct format
```

## ⭐ 1. Download the GH Archive files

Download the hourly files of the time period you want from [GH Archive](https://www.gharchive.org)
into your own folder `RAW_DATA_FOLDER`. GH Archive provides one file per hour, named by UTC date
and hour.

For example, based on the command instructions from GH Archive, you can download all the data in
Oct. 2026 using the **GH Archive API**:

```bash
wget -P RAW_DATA_FOLDER https://data.gharchive.org/2026-10-{01..31}-{0..23}.json.gz
```

For more download options, see the GH Archive website.

## ⭐ 2. Build the tables

```bash
python scripts/preprocess.py --raw RAW_DATA_FOLDER --out YOUR_OUTPUT_FOLDER
```

- `RAW_DATA_FOLDER`: your own folder used in Section 1.
- `YOUR_OUTPUT_FOLDER`: your own folder for the tables.

You are required to run our provided preprocessing script before using the data for your model.
The preprocessing script generates the 8 required tables and includes anonymization.

## 3. The tables

| Table | Each row is | Row time |
|---|---|---|
| `Users` | a GitHub user | `first_seen_at` |
| `Repositories` | a repository | `first_seen_at` |
| `PullRequests` | a pull request | `first_seen_at` |
| `Issues` | an issue (the conversation of a pull request is also stored here, with `is_pull_request = true`) | `first_seen_at` |
| `IssueComments` | a comment in an issue or pull request conversation | `created_at` |
| `PRReviews` | a review of a pull request | `first_seen_at` |
| `PRReviewComments` | a comment on specific lines of a pull request's code | `created_at` |
| `Pushes` | a push of commits to a branch or tag | `created_at` |

The **row time** is the time at which a row appears in the data. For a prediction at time t, use
only rows whose row time is before t. Do not filter pull requests, issues or reviews by
`created_at` or `submitted_at`: they can enter the data long after they were created.

**Which users are included.** The tables contain all the activity of 9,000 fixed users (the
*cohort*, marked with `Users.is_cohort = true`), plus the users related to their activity.

**Times** are in UTC (no time zone is stored). Taiwan time is UTC+8.

## 4. Test users and output

⭐ **Test week:** 2026/11/22 00:00 – 11/29 00:00 (Taiwan time)

⭐ **Missing data:** Some hours are missing or incomplete in GH Archive itself. If GH Archive is
missing the data of an activity during the test week, that activity is not scored.

`submission/test_input.csv` lists the test users. Its `UserID` column is `Users.github_user_id`.

Your output is a CSV file with one row per test user, exactly this header, and 1 (the user will
do it) or 0 (the user will not) in each activity column, with no empty cells:

```
UserID,open_pr,open_issue,issue_comment,pr_review,pr_review_comment,push
```

**Example output file:** `submission/sample_submission.csv` (random predictions in the correct
format).

| Column | 1 means that during the test week the user ... |
|---|---|
| `open_pr` | opens a pull request |
| `open_issue` | opens an issue (not a pull request) |
| `issue_comment` | comments in an issue or pull request conversation |
| `pr_review` | submits a review of a pull request |
| `pr_review_comment` | comments on specific lines of a pull request's code |
| `push` | pushes commits to a branch or tag |

**Checking and scoring.** A file with a format error is not scored.

```bash
# Check the format of your output file
python scripts/evaluate.py --pred output_{studentID}.csv --input submission/test_input.csv

# Score your predictions for a validation week against your own answer file (same format)
python scripts/evaluate.py --pred YOUR_PREDICTION_FILE --truth YOUR_ANSWER_FILE
```

**Scoring.** F1 for each activity; `Score = (macro-F1 + micro-F1) / 2`.

**Reference scores.** These are the scores of five baseline methods that we tested on the
week of 2026/09/27 – 10/04.

| Method | macro-F1 | micro-F1 | Score |
|---|---|---|---|
| Random | 19.77% | 22.74% | 21.26% |
| Predict all 0 | 0.00% | 0.00% | 0.00% |
| Copy last week | 43.01% | 56.20% | 49.61% |
| GNN without time encoding | 22.80% | 48.61% | 35.70% |
| GNN with time encoding | 50.90% | 58.74% | 54.82% |

- **Copy last week**: for each activity, 1 if the user did it in the 7 days before the
  prediction time, otherwise 0.
- **GNN**: a graph neural network on the 8 tables, as in the
  [RelBench](https://relbench.stanford.edu) examples. The version with time encoding also
  tells the model how long before the prediction time each row happened.

## Data Claim

The data used in this assignment is sourced from [GH Archive](https://www.gharchive.org), a
publicly available archive of GitHub events. This assignment is intended for educational
purposes within this course.
