# Decoding Developer Personas via GitHub Behavioral Telemetry

**UGDSAI 29 — Unsupervised Machine Learning | Group 10**
Faculty: Mr. Anant Mittal · Category: Option 1 (Personal Behavior Data)

> **Research question:** *Can unsupervised ML discover developer working styles purely from behavioral data — without any prior labels?*

---

## Team

| Name | GitHub Handle (in dataset) |
|---|---|
| Tanmay Agarwal | `agarwal-tanmay-work` |
| Jeet Jain | `jeetjain1204` |
| Lakshya Goel | `goellakshya21-crypto` |
| Ansh Chadha | *(data not captured in extraction window)* |

---

## Project Overview

We collected our own GitHub activity via the GitHub REST API and applied unsupervised ML to discover the behavioral archetypes hidden inside raw commit metadata. The pipeline goes from 6,350 messy file-level records to 4 named developer personas, grounded entirely in observed behavior.

This work directly addresses the faculty feedback on the proposal:
> *"Clearly define what one datapoint represents… clusters should connect to real behavioural working styles rather than just API activity types."*

Our answer: each datapoint in the clustering step is **one unique commit** (recovered from file-level rows), each commit is assigned a behavioral cluster, and each developer's **distribution across clusters** is what produces their persona.

---

## Repository Structure

```
.
├── README.md                  ← you are here
├── requirements.txt           ← Python dependencies
├── run_pipeline.py            ← one-command full pipeline runner
│
├── data/
│   ├── github_data_cleaned.csv         (raw, 6,350 file-level rows)
│   ├── commits_unique.csv              (after Phase 1: 373 commits)
│   ├── commits_clustered.csv           (after Phase 4: + cluster labels)
│   ├── cluster_profile.csv             (centroid stats per cluster)
│   └── dev_cluster_distribution.csv    (dev × cluster crosstab)
│
├── plots/
│   ├── 01_activity_overview.png        (volume per developer)
│   ├── 02_time_heatmap.png             (when each dev codes)
│   ├── 03_language_dist.png            (language focus per dev)
│   ├── 04_elbow_silhouette.png         (optimal k selection)
│   ├── 05_pca_commits.png              (PCA 2D scatter: devs + clusters)
│   ├── 06_dev_cluster_heatmap.png      (dev × cluster percentages)
│   ├── 07_cluster_radars.png           (archetype radar profiles)
│   └── 08_with_without_pca.png         (clustering with/without PCA)
│
└── src/
    ├── 1_preprocess.py                 (Phase 1+2: file-rows → unique commits)
    ├── 2_exploratory_analysis.py       (Phase 3: EDA plots)
    ├── 3_clustering.py                 (Phase 4: K-Means + PCA)
    └── 4_persona_profiling.py          (Phase 5: cluster → persona)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline end-to-end
python run_pipeline.py
```

That single command runs all four phases sequentially. Outputs land in `data/` and `plots/`.

You can also run individual phases:

```bash
python src/1_preprocess.py             # rebuild commits_unique.csv
python src/2_exploratory_analysis.py   # generate EDA plots
python src/3_clustering.py             # run clustering + generate plots
python src/4_persona_profiling.py      # print persona summary
```

---

## Methodology

### Phase 1 — Data Collection *(separate upstream pipeline, see proposal PDF)*

GitHub REST API via Personal Access Tokens (PATs), Python `requests` + `pandas`. PATs scoped narrowly and revoked after extraction. No source code stored — metadata only. Custom Alias Matcher reconciles local git configs with GitHub profiles.

### Phase 2 — Unit-of-Analysis Recovery *(`1_preprocess.py`)*

The raw CSV uses **file-level extraction**: one row per file changed in a commit. A single commit touching 30 files = 30 rows. Clustering directly on file-rows would cluster file-level effects rather than developer behavior.

We collapse rows back into unique commits using the natural composite key `(author, commit_message, date)`. Inflation factor across our dataset: ~17× (6,350 rows → 373 commits).

### Phase 3 — Exploratory Analysis *(`2_exploratory_analysis.py`)*

Three orientation plots:
- **Activity overview**: per-developer commit volume, files/commit, churn/commit, repo breadth
- **Time-of-day heatmap**: when each developer typically codes
- **Language distribution**: normalized within each developer

These don't drive clustering — they let the reader see why structure might exist before any algorithm is run.

### Phase 4 — Clustering *(`3_clustering.py`)*

**Feature engineering (5 features per commit):**
- `log_files` = `log(1 + files_changed)` — tames extreme outliers
- `log_churn` = `log(1 + additions + deletions)` — same reason
- `hour_sin`, `hour_cos` — cyclic encoding of hour-of-day (so 23:00 and 01:00 are close, not 22 hours apart)
- `is_weekend` — Saturday/Sunday flag

Features standardized via `StandardScaler` because K-Means uses Euclidean distance.

**Choosing k:** Ran K-Means for k = 2..8.
- Elbow method shows clear inflection at k=4 (WCSS drop slows sharply beyond)
- Silhouette rises gradually with no sharp peak — clusters are continua rather than crisply separated groups
- We chose **k=4** on the elbow inflection plus interpretability (4 distinct, namable archetypes)

**Clustering with and without PCA *(rubric requirement)*:**

| Approach | Silhouette | Notes |
|---|---|---|
| K-Means on raw 5-feature space | 0.305 | Direct on standardized features |
| K-Means on PCA-reduced 2D | 0.392 | PCA strips noise dimensions |

Adjusted Rand Index between the two label sets = **0.324** — they find similar structure. See `plots/08_with_without_pca.png`.

**Validation visualization:** PCA 2D projection (PC1 = 39.3% var, PC2 = 23.0% var, combined 62.3%) — same data colored by developer (centroids overlap because devs share archetypes) and by cluster (clear separation).

### Phase 5 — Persona Profiling *(`4_persona_profiling.py`)*

Two intermediate outputs:
1. **Cluster profile** — for each of the 4 clusters, the centroid characteristics in original feature units
2. **Dev × cluster crosstab** — for each developer, the % of their commits in each archetype

The personas are interpretations of these distributions, not pre-assigned labels.

---

## Findings

### Four Commit Archetypes Discovered

| # | Archetype | Defining Traits | Size |
|---|---|---|---|
| 0 | **Weekend Warriors** | Sat/Sun commits, moderate scope | n=73 |
| 1 | **Evening Coders** | Weekday evening commits, medium-small scope | n=59 |
| 2 | **Mega Merges** | Huge multi-file commits (50+ files, thousands of lines) | n=98 |
| 3 | **Quick Fixes** | Small focused weekday commits | n=143 |

### Three Developer Personas Emerged

**🐍 Tanmay → The Python Specialist**
62% Python; over-indexes on Evening Coders (34%) vs other devs; most balanced time-of-day spread; medium-scope commits (~7 files / 600 lines); 148 unique commits across 6 repos.

**🌙 Lakshya → The Night Frontend Builder**
50% React + 26% JavaScript; 47% of commits after midnight; 63% in Quick Fixes archetype; small focused commits (~6 files / 515 lines); 32 unique commits across 3 repos. *(Small-sample caveat: n=32)*

**🔨 Jeet → The Mega-Merger**
42% in Mega Merges archetype; ~26 files & ~3,600 lines per commit on average; morning-dominant (44%) with zero evening commits; polyglot (TS/JS/Config/React balanced); 193 commits across 18 repos.

---

## Honest Limitations

- **Sample size**: 32 commits for Lakshya is fragile; 3 of 4 team members included (Ansh's GitHub data was not captured in this extraction window).
- **Cluster quality**: silhouette plateaus around 0.27-0.32 — clusters are interpretable but not crisply separated. We acknowledge that k was chosen via elbow + interpretability, not a silhouette peak.
- **Single-snapshot analysis**: data spans 2.3 years; behaviors may have evolved over that period.
- **Feature scope**: we deliberately kept features simple. More features (commit-message NLP, language ratios per commit) would likely yield richer clusters.

---

## Future Work

- Re-extract Ansh's data and rerun the pipeline
- Sliding time-window aggregation (turns 3 devs into ~120 dev-weeks for richer statistics)
- Commit-message NLP (encode commit intent — feat / fix / chore / refactor)
- DBSCAN to identify behavioral outlier commits (e.g. auto-generated commits)
- Association analysis on commit-type sequences within developers

---

## Ethical & Privacy Notes

- All Personal Access Tokens used during extraction were narrowly scoped and **immediately revoked** post-extraction
- **No proprietary source code** was parsed or stored — only high-level metadata (timestamps, file paths, file extensions, commit messages)
- All analyzed team members provided **explicit informed consent** for their activity data to be clustered and visualized in this academic project
- The raw CSV is committed to the repo because it contains only the team's own already-public-or-consented activity; if you fork this repo for your own team, replace `data/github_data_cleaned.csv` with your own extraction

---

## Reproducibility

Random seed is fixed (`RANDOM_STATE = 42` in `src/3_clustering.py`) so K-Means initialization is deterministic. Running `python run_pipeline.py` on the same input CSV will produce identical outputs every time.

---

## License

This is an academic project. Not for redistribution.
