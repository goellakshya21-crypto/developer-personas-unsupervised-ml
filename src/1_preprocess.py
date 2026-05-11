"""
═══════════════════════════════════════════════════════════════════════
 1_preprocess.py  —  Phase 1 & 2 of the pipeline
═══════════════════════════════════════════════════════════════════════
 Purpose:
   Loads the raw file-level GitHub activity CSV and recovers
   *unique commits* by grouping rows that belong to the same commit.

 Background / why this step exists:
   The data extraction pipeline produces ONE ROW PER FILE CHANGED.
   So a single commit that touches 30 files creates 30 rows in the CSV.
   If we cluster directly on file-rows, we cluster file-level effects,
   not developer behavior. We must first collapse rows back into the
   unique commits they originated from. This directly addresses the
   faculty feedback on "defining the unit of analysis."

 Inputs:
   data/github_data_cleaned.csv  (6,350 file-level rows)

 Outputs:
   data/commits_unique.csv       (373 unique commits, one per row)
═══════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Project paths — keeps the script working regardless of where it's run from
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_raw_data() -> pd.DataFrame:
    """
    Load the raw, file-level GitHub activity CSV produced by the
    upstream extraction pipeline (separate repo).

    Returns
    -------
    pd.DataFrame
        Raw activity records. Each row = one file changed in one commit
        (or one PR/issue/event).
    """
    csv_path = DATA / "github_data_cleaned.csv"
    df = pd.read_csv(csv_path)
    print(f"[load] Loaded {len(df):,} raw activity rows from {csv_path.name}")
    return df


def filter_commits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows that represent file-level commit data.

    The CSV contains 6 activity types (commits, PRs, issues, events,
    repos, file changes). For this analysis we focus on
    'commit_file_change' rows because they carry the richest
    behavioral signal (timestamps, churn, file types).
    """
    commits = df[df["activity_type"] == "commit_file_change"].copy()
    print(f"[filter] Kept {len(commits):,} commit_file_change rows")
    return commits


def recover_unique_commits(file_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse file-level rows back into UNIQUE COMMITS.

    Two file-rows belong to the same commit iff they share:
      - author          (who wrote the commit)
      - commit_message  (the commit message text)
      - date            (the exact timestamp)

    This triple acts as a natural composite key for a unique commit.

    Aggregation rules
    -----------------
    - files_changed     = count of distinct file names in this commit
    - total_additions   = sum of additions across all files
    - total_deletions   = sum of deletions across all files
    - hour, day_of_week = first value (same for every row in a commit)
    - primary_lang      = mode of lang_category across the commit's files
                          (i.e. the most common language the commit touched)

    Parameters
    ----------
    file_rows : pd.DataFrame
        File-level commit rows from filter_commits().

    Returns
    -------
    pd.DataFrame
        One row per unique commit. Columns include behavioral
        features we'll later cluster on.
    """
    # Convert date to datetime so it groups cleanly
    file_rows["date"] = pd.to_datetime(file_rows["date"], errors="coerce")

    # The actual aggregation. .agg() lets us define a different
    # reduction per column.
    grouped = file_rows.groupby(
        ["author", "commit_message", "date"], as_index=False
    ).agg(
        files_changed=("file_changed_name", "nunique"),
        total_additions=("total_additions", "sum"),
        total_deletions=("total_deletions", "sum"),
        hour=("hour", "first"),
        day_of_week=("day_of_week", "first"),
        time_bucket=("time_bucket", "first"),
        commit_type=("commit_type", "first"),
        is_lazy_commit=("is_lazy_commit", "first"),
        # Mode of language across the commit's files — falls back to
        # 'Unknown' if every file's language was NaN.
        primary_lang=(
            "lang_category",
            lambda x: x.mode()[0] if len(x.mode()) > 0 else "Unknown",
        ),
        repo_name=("repo_name", "first"),
    )

    # Derived feature: total churn = additions + deletions
    grouped["total_churn"] = (
        grouped["total_additions"] + grouped["total_deletions"]
    )

    print(
        f"[aggregate] Recovered {len(grouped):,} unique commits "
        f"(inflation factor ≈ {len(file_rows) / len(grouped):.1f}× file-rows/commit)"
    )
    return grouped


def main() -> None:
    """Orchestrate the preprocess pipeline."""
    raw = load_raw_data()
    file_rows = filter_commits(raw)
    commits = recover_unique_commits(file_rows)

    output = DATA / "commits_unique.csv"
    commits.to_csv(output, index=False)
    print(f"[save] Wrote {output}")

    # Quick sanity print so the operator can verify per-developer counts
    name_map = {
        "agarwal-tanmay-work": "Tanmay",
        "goellakshya21-crypto": "Lakshya",
        "jeetjain1204": "Jeet",
    }
    counts = commits["author"].map(name_map).value_counts()
    print("\n[summary] Unique commits per developer:")
    print(counts.to_string())


if __name__ == "__main__":
    main()
