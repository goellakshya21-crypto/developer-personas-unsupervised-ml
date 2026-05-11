"""
═══════════════════════════════════════════════════════════════════════
 2_exploratory_analysis.py  —  Phase 3 of the pipeline
═══════════════════════════════════════════════════════════════════════
 Purpose:
   Builds three exploratory visualisations that ground the later
   clustering work in human-readable observations:

     1. Activity overview  — commits, files-per-commit, churn, repos
     2. Time-of-day heatmap — when each developer codes
     3. Language distribution — which languages each developer uses

   These are NOT the clustering plots. They exist so the reader can
   see WHY clustering might find structure before we run any
   unsupervised algorithm.

 Inputs:
   data/commits_unique.csv         (from 1_preprocess.py)
   data/github_data_cleaned.csv    (for language data - only file-level
                                    rows carry the lang_category column)

 Outputs:
   plots/01_activity_overview.png
   plots/02_time_heatmap.png
   plots/03_language_dist.png
═══════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT  = Path(__file__).resolve().parent.parent
DATA  = ROOT / "data"
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

# Theme constants matching the presentation styling
DARK    = "#1C1C2E"
CARD    = "#252538"
TEXT    = "#E8E8F0"
SUBTEXT = "#9B9BB5"

# Per-developer brand colors used everywhere downstream
PALETTE = {
    "Tanmay":  "#6C63FF",   # purple
    "Lakshya": "#FF6584",   # pink
    "Jeet":    "#43D9B4",   # teal
}

# Maps raw GitHub usernames in the CSV to display names
NAME_MAP = {
    "agarwal-tanmay-work":  "Tanmay",
    "goellakshya21-crypto": "Lakshya",
    "jeetjain1204":         "Jeet",
}
DEV_ORDER = ["Tanmay", "Lakshya", "Jeet"]


def plot_activity_overview(commits):
    """
    Bar chart with 4 panels: unique commits, avg files/commit,
    avg churn/commit, unique repos - one bar per developer.

    These 4 metrics together reveal whether high commit counts come
    from many tiny commits or fewer huge ones.
    """
    stats = (
        commits.groupby("dev")
        .agg(
            unique_commits=("commit_message", "count"),
            avg_files_per_commit=("files_changed", "mean"),
            avg_churn_per_commit=("total_churn", "mean"),
            unique_repos=("repo_name", "nunique"),
        )
        .round(1)
    )

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    fig.patch.set_facecolor(DARK)

    metrics = [
        ("Unique Commits",              "unique_commits"),
        ("Avg Files / Commit",          "avg_files_per_commit"),
        ("Avg Churn / Commit\n(lines)", "avg_churn_per_commit"),
        ("Unique Repos",                "unique_repos"),
    ]

    for ax, (title, col) in zip(axes, metrics):
        ax.set_facecolor(CARD)
        vals = stats.loc[DEV_ORDER, col].values
        bars = ax.bar(
            DEV_ORDER, vals,
            color=[PALETTE[d] for d in DEV_ORDER],
            width=0.55, zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.025,
                f"{val:.0f}" if val >= 10 else f"{val:.1f}",
                ha="center", va="bottom",
                color=TEXT, fontsize=11, fontweight="bold",
            )
        ax.set_title(title, color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
        ax.tick_params(colors=TEXT, labelsize=10.5)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.set_yticks([])
        ax.grid(axis="y", color="#3A3A55", zorder=0, alpha=0.4)
        ax.set_ylim(0, max(vals) * 1.22)

    fig.suptitle(
        "Developer Activity Overview - Per Unique Commit",
        color=TEXT, fontsize=15, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "01_activity_overview.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("[plot] 01_activity_overview.png")


def plot_time_heatmap(commits):
    """
    Heatmap of (developer x time-of-day bucket). Each cell = %
    of that developer's commits in that time bucket.
    """
    buckets = ["Morning", "Afternoon", "Evening", "Late Night"]

    counts = (
        commits.groupby(["dev", "time_bucket"])
        .size()
        .unstack(fill_value=0)
    )
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    pct = pct.reindex(DEV_ORDER)[buckets]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)

    im = ax.imshow(pct.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=60)

    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels(buckets, color=TEXT, fontsize=12)
    ax.set_yticks(range(len(DEV_ORDER)))
    ax.set_yticklabels(DEV_ORDER, color=TEXT, fontsize=13, fontweight="bold")

    for i in range(len(DEV_ORDER)):
        for j in range(len(buckets)):
            ax.text(
                j, i, f"{pct.values[i, j]:.1f}%",
                ha="center", va="center",
                color="black", fontsize=13, fontweight="bold",
            )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.yaxis.set_tick_params(color=TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)
    cbar.set_label("% of Commits", color=TEXT, fontsize=10)

    ax.set_title(
        "Time-of-Day Distribution (per unique commit)",
        color=TEXT, fontsize=14, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "02_time_heatmap.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("[plot] 02_time_heatmap.png")


def plot_language_distribution():
    """
    Stacked-bar showing what % of each developer's files belong to
    each language category.

    Language info lives on file-level rows (each file has a language),
    NOT on the aggregated commit rows. So we re-load the raw CSV here.
    """
    raw = pd.read_csv(DATA / "github_data_cleaned.csv")
    raw = raw[raw["activity_type"] == "commit_file_change"]
    raw["dev"] = raw["author"].map(NAME_MAP)
    raw = raw[raw["lang_category"].notna()]

    counts = raw.groupby(["dev", "lang_category"]).size().unstack(fill_value=0)
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    pct = pct.reindex(DEV_ORDER)

    # Show top 7 languages only - keeps the chart readable
    top_langs = pct.sum(axis=0).sort_values(ascending=False).head(7).index.tolist()
    pct = pct[top_langs]

    lang_colors = {
        "Python":     "#FFD43B",
        "React":      "#61DAFB",
        "TypeScript": "#3178C6",
        "JavaScript": "#F09030",
        "Config":     "#A0A0A0",
        "Docs":       "#E879F9",
        "HTML/CSS":   "#FF8A8A",
        "No_Ext":     "#888888",
    }

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(CARD)

    bottoms = np.zeros(len(DEV_ORDER))
    for lang in top_langs:
        vals = pct[lang].values
        color = lang_colors.get(lang, "#888888")
        ax.bar(DEV_ORDER, vals, bottom=bottoms, label=lang, color=color, width=0.45)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 5:
                ax.text(
                    i, b + v / 2,
                    f"{v:.0f}%",
                    ha="center", va="center",
                    fontsize=11, fontweight="bold", color="black",
                )
        bottoms += vals

    ax.set_title(
        "Language Distribution (normalized - % of typed file changes)",
        color=TEXT, fontsize=14, fontweight="bold", pad=12,
    )
    ax.tick_params(colors=TEXT, labelsize=12)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], color=TEXT)
    ax.set_ylim(0, 105)
    # Legend OUTSIDE the plot - avoids overlapping bars
    ax.legend(
        loc="center left", bbox_to_anchor=(1.02, 0.5),
        labelcolor=TEXT, facecolor=CARD, framealpha=0.3, fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "03_language_dist.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("[plot] 03_language_dist.png")


def main():
    commits = pd.read_csv(DATA / "commits_unique.csv")
    commits["dev"] = commits["author"].map(NAME_MAP)

    plot_activity_overview(commits)
    plot_time_heatmap(commits)
    plot_language_distribution()
    print("\n[done] All exploratory plots saved to plots/")


if __name__ == "__main__":
    main()
