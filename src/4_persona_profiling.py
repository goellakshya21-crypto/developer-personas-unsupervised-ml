"""
═══════════════════════════════════════════════════════════════════════
 4_persona_profiling.py  -  Phase 5: Translate clusters to personas
═══════════════════════════════════════════════════════════════════════
 Purpose:
   The clustering step produced 4 commit archetypes and assigned
   each commit a cluster label. This module turns those numerical
   results into the human-readable personas we present.

 Inputs:
   data/commits_clustered.csv     (from 3_clustering.py)

 Outputs:
   Printed report to stdout. Also writes:
     data/cluster_profile.csv          - per-cluster summary stats
     data/dev_cluster_distribution.csv - dev x cluster percentages
═══════════════════════════════════════════════════════════════════════
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

NAME_MAP = {
    "agarwal-tanmay-work":  "Tanmay",
    "goellakshya21-crypto": "Lakshya",
    "jeetjain1204":         "Jeet",
}

# Human-readable names we assigned to clusters after inspection
CLUSTER_LABELS = {
    0: "Weekend Warriors",
    1: "Evening Coders",
    2: "Mega Merges",
    3: "Quick Fixes",
}


def cluster_profile(commits):
    """
    Summarize each cluster's centroid in interpretable terms.
    Reports n, avg_files, avg_churn, top_time, pct_weekend.
    """
    profile = commits.groupby("cluster").agg(
        n=("cluster", "size"),
        avg_files=("files_changed", "mean"),
        avg_churn=("total_churn", "mean"),
        top_time=("time_bucket", lambda x: x.mode()[0]),
        pct_weekend=("day_of_week", lambda x: round((x >= 5).mean() * 100, 1)),
    ).round(1)
    profile["label"] = profile.index.map(CLUSTER_LABELS)
    return profile


def dev_cluster_distribution(commits):
    """
    For each developer, what fraction of their commits fall into
    each cluster? Foundation of persona descriptions.
    """
    ct = pd.crosstab(commits["dev"], commits["cluster"])
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    pct.columns = [CLUSTER_LABELS[c] for c in pct.columns]
    return pct.round(1)


def print_personas(profile, dist):
    """Pretty-print a per-developer summary."""
    print("\n" + "=" * 70)
    print(" CLUSTER PROFILE - centroid characteristics of each archetype")
    print("=" * 70)
    print(profile.to_string())

    print("\n" + "=" * 70)
    print(" DEVELOPER x CLUSTER DISTRIBUTION (% within developer)")
    print("=" * 70)
    print(dist.to_string())

    print("\n" + "=" * 70)
    print(" DEVELOPER PERSONAS")
    print("=" * 70)

    personas = {
        "Tanmay":  ("The Python Specialist",
                    "62% Python, over-indexes on Evening Coders archetype, "
                    "balanced time-of-day spread, medium-scope commits."),
        "Lakshya": ("The Night Frontend Builder",
                    "47% late-night commits, 50% React + 26% JS, "
                    "dominant in Quick Fixes archetype (63%). n=32 caveat."),
        "Jeet":    ("The Mega-Merger",
                    "42% in Mega Merges archetype, ~26 files/commit, "
                    "morning-dominant with ZERO evening commits, polyglot."),
    }
    for dev, (name, desc) in personas.items():
        print(f"\n {dev:<10} -> {name}")
        print(f"            {desc}")


def main():
    commits = pd.read_csv(DATA / "commits_clustered.csv")
    commits["dev"] = commits["author"].map(NAME_MAP)

    profile = cluster_profile(commits)
    dist    = dev_cluster_distribution(commits)

    profile.to_csv(DATA / "cluster_profile.csv")
    dist.to_csv(DATA / "dev_cluster_distribution.csv")

    print_personas(profile, dist)
    print("\n[save] data/cluster_profile.csv")
    print("[save] data/dev_cluster_distribution.csv")


if __name__ == "__main__":
    main()
