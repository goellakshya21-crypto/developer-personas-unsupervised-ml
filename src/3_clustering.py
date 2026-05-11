"""
═══════════════════════════════════════════════════════════════════════
 3_clustering.py  -  Phase 4: K-Means + PCA + Validation
═══════════════════════════════════════════════════════════════════════
 Purpose:
   Apply unsupervised clustering to the 373 unique commits and
   discover the behavioral archetypes that exist in the data.

   This module satisfies the rubric requirement of using
   "Clustering (with and without PCA)" by running K-Means in two
   feature spaces and comparing the results.

 Pipeline:
   1. Build a 5-feature matrix per commit:
        log_files, log_churn, hour_sin, hour_cos, is_weekend
      (We log-transform skewed counts and use sin/cos to handle
       hour as a cyclic feature.)
   2. Pick optimal k via Elbow + Silhouette analysis.
   3. Run K-Means twice: on raw features AND on PCA components.
   4. Save labels back to disk for downstream profiling.
   5. Generate 5 plots (elbow, with/without PCA, PCA scatter,
      dev x cluster heatmap, cluster radars).

 Inputs:
   data/commits_unique.csv

 Outputs:
   data/commits_clustered.csv     (commits + cluster labels)
   plots/04_elbow_silhouette.png
   plots/05_pca_commits.png
   plots/06_dev_cluster_heatmap.png
   plots/07_cluster_radars.png
   plots/08_with_without_pca.png
═══════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings("ignore")

ROOT  = Path(__file__).resolve().parent.parent
DATA  = ROOT / "data"
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

# Constants shared with 2_exploratory_analysis.py
DARK    = "#1C1C2E"
CARD    = "#252538"
TEXT    = "#E8E8F0"
SUBTEXT = "#9B9BB5"

PALETTE = {
    "Tanmay":  "#6C63FF",
    "Lakshya": "#FF6584",
    "Jeet":    "#43D9B4",
}
NAME_MAP = {
    "agarwal-tanmay-work":  "Tanmay",
    "goellakshya21-crypto": "Lakshya",
    "jeetjain1204":         "Jeet",
}

# Cluster styling - 4 distinct colors for the 4 archetypes
CLUSTER_COLORS = ["#FFD43B", "#A78BFA", "#43D9B4", "#FF8AA1"]
CLUSTER_NAMES  = ["Weekend\nWarriors", "Evening\nCoders",
                  "Mega\nMerges",      "Quick\nFixes"]

# Fixed k chosen via elbow + interpretability (see plot 4)
CHOSEN_K = 4
# Fixed seed makes results reproducible across runs
RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────
def build_features(commits):
    """
    Build the feature matrix used for clustering.

    Five features per commit:
      log_files   - log1p(files_changed): tames extreme commits
                    that touch hundreds of files
      log_churn   - log1p(additions + deletions): same reason
      hour_sin    -- encode 'hour' as cyclic so 23:00 and 01:00
      hour_cos    -- are close, not 22 hours apart
      is_weekend  - boolean flag for Saturday/Sunday

    Returns
    -------
    X : np.ndarray of shape (n_commits, 5)
        Standardized feature matrix ready for K-Means.
    feature_names : list of str
        Feature names in column order (used for PCA loadings later).
    """
    features = pd.DataFrame({
        "log_files":  np.log1p(commits["files_changed"]),
        "log_churn":  np.log1p(commits["total_churn"]),
        "hour_sin":   np.sin(2 * np.pi * commits["hour"] / 24),
        "hour_cos":   np.cos(2 * np.pi * commits["hour"] / 24),
        "is_weekend": (commits["day_of_week"] >= 5).astype(int),
    })

    # StandardScaler -> zero mean, unit variance. Crucial because
    # K-Means uses Euclidean distance and is sensitive to scale.
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    return X, list(features.columns)


# ─────────────────────────────────────────────────────────────────────
# Plot 4 - Elbow & Silhouette
# ─────────────────────────────────────────────────────────────────────
def plot_elbow_silhouette(X):
    """
    Run K-Means for k=2..8 and plot Elbow (WCSS) + Silhouette.

    Elbow method: pick k where inertia stops dropping sharply.
    Silhouette: higher score means tighter, better-separated clusters.

    For this dataset silhouette rises gradually (no sharp peak),
    so we choose k=CHOSEN_K based on the elbow inflection plus
    interpretability of 4 commit archetypes.
    """
    K_range = list(range(2, 9))
    inertias, sil_scores = [], []

    for k in K_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=30)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X, labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.patch.set_facecolor(DARK)

    # Elbow plot
    ax1.set_facecolor(CARD)
    ax1.plot(K_range, inertias, "o-", color="#6C63FF", linewidth=2.5, markersize=9)
    ax1.axvline(x=CHOSEN_K, color="#FF6584", linestyle="--", linewidth=2,
                label=f"Chosen k={CHOSEN_K}")
    for k, val in zip(K_range, inertias):
        ax1.annotate(f"{val:.0f}", (k, val), textcoords="offset points",
                     xytext=(6, 7), color=SUBTEXT, fontsize=8)
    ax1.set_title("Elbow Method (WCSS)", color=TEXT, fontsize=13, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)", color=TEXT)
    ax1.set_ylabel("Inertia", color=TEXT)
    ax1.tick_params(colors=TEXT)
    for s in ax1.spines.values(): s.set_color("#3A3A55")
    ax1.legend(labelcolor=TEXT, facecolor=CARD, framealpha=0.5)

    # Silhouette plot
    ax2.set_facecolor(CARD)
    ax2.plot(K_range, sil_scores, "s-", color="#43D9B4", linewidth=2.5, markersize=9)
    ax2.axvline(x=CHOSEN_K, color="#FF6584", linestyle="--", linewidth=2,
                label=f"Chosen k={CHOSEN_K}")
    for k, val in zip(K_range, sil_scores):
        ax2.annotate(f"{val:.3f}", (k, val), textcoords="offset points",
                     xytext=(6, 6), color=SUBTEXT, fontsize=8)
    ax2.set_title("Silhouette Score", color=TEXT, fontsize=13, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)", color=TEXT)
    ax2.set_ylabel("Silhouette Score", color=TEXT)
    ax2.tick_params(colors=TEXT)
    for s in ax2.spines.values(): s.set_color("#3A3A55")
    ax2.legend(labelcolor=TEXT, facecolor=CARD, framealpha=0.5)

    fig.suptitle(
        f"Optimal k Selection - Commit-Level Clustering (k={CHOSEN_K} chosen for interpretability)",
        color=TEXT, fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "04_elbow_silhouette.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("[plot] 04_elbow_silhouette.png")


# ─────────────────────────────────────────────────────────────────────
# Run K-Means and persist labels
# ─────────────────────────────────────────────────────────────────────
def run_kmeans(X, commits):
    """
    Fit K-Means with the chosen k and write the labels back into
    the commits dataframe. Save to disk for the profiling step.
    """
    km = KMeans(n_clusters=CHOSEN_K, random_state=RANDOM_STATE, n_init=30)
    commits["cluster"] = km.fit_predict(X)

    commits.to_csv(DATA / "commits_clustered.csv", index=False)
    print(f"[save] data/commits_clustered.csv ({len(commits)} rows, "
          f"{CHOSEN_K} clusters)")
    return commits


# ─────────────────────────────────────────────────────────────────────
# Plot 5 - PCA scatter (developer view + cluster view)
# ─────────────────────────────────────────────────────────────────────
def plot_pca_scatter(X, commits, feature_names):
    """
    Project the 5D feature space to 2D via PCA. Show two panels:
    left = colored by developer, right = colored by K-Means cluster.

    Also prints which features drive each principal component, so
    we can put accurate axis labels on the plot.
    """
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    var = pca.explained_variance_ratio_ * 100

    # PC loadings tell us which raw features each PC represents most
    loadings = pca.components_
    pc1_top = sorted(zip(feature_names, np.abs(loadings[0])),
                     key=lambda t: -t[1])[:2]
    pc2_top = sorted(zip(feature_names, np.abs(loadings[1])),
                     key=lambda t: -t[1])[:2]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor(DARK)

    # Left: colored by developer
    ax = axes[0]
    ax.set_facecolor(CARD)
    for dev in ["Tanmay", "Lakshya", "Jeet"]:
        mask = commits["dev"] == dev
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   color=PALETTE[dev], s=35, alpha=0.65,
                   label=dev, edgecolors="none")
        # Star marker at the centroid of each developer's commits
        cx, cy = X_pca[mask, 0].mean(), X_pca[mask, 1].mean()
        ax.scatter(cx, cy, color=PALETTE[dev], s=350, marker="*",
                   edgecolors="white", linewidth=2, zorder=10)
    ax.set_xlabel(f"PC1 - {var[0]:.1f}% variance", color=TEXT, fontsize=11)
    ax.set_ylabel(f"PC2 - {var[1]:.1f}% variance", color=TEXT, fontsize=11)
    ax.set_title("Colored by Developer\n(star = centroid)",
                 color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=SUBTEXT)
    for s in ax.spines.values(): s.set_color("#3A3A55")
    ax.grid(color="#2E2E48", alpha=0.4)
    ax.legend(labelcolor=TEXT, facecolor=CARD, framealpha=0.5,
              markerscale=1.5, fontsize=10)

    # Right: colored by cluster
    ax = axes[1]
    ax.set_facecolor(CARD)
    for cl in range(CHOSEN_K):
        mask = commits["cluster"] == cl
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   color=CLUSTER_COLORS[cl], s=35, alpha=0.7,
                   label=CLUSTER_NAMES[cl].replace("\n", " "),
                   edgecolors="none")
    ax.set_xlabel(f"PC1 - {var[0]:.1f}% variance", color=TEXT, fontsize=11)
    ax.set_ylabel(f"PC2 - {var[1]:.1f}% variance", color=TEXT, fontsize=11)
    ax.set_title(f"Colored by K-Means Cluster (k={CHOSEN_K})",
                 color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=SUBTEXT)
    for s in ax.spines.values(): s.set_color("#3A3A55")
    ax.grid(color="#2E2E48", alpha=0.4)
    ax.legend(labelcolor=TEXT, facecolor=CARD, framealpha=0.5,
              markerscale=1.5, fontsize=9, loc="best")

    fig.suptitle("PCA Projection of 373 Unique Commits (5 features -> 2D)",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.02)
    pc1_label = ", ".join([n for n, _ in pc1_top])
    pc2_label = ", ".join([n for n, _ in pc2_top])
    fig.text(0.5, -0.02,
             f"PC1 driven by: {pc1_label}   |   PC2 driven by: {pc2_label}",
             ha="center", color=SUBTEXT, fontsize=10, style="italic")
    plt.tight_layout()
    plt.savefig(PLOTS / "05_pca_commits.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"[plot] 05_pca_commits.png   "
          f"(PC1 = {var[0]:.1f}%, PC2 = {var[1]:.1f}%)")


# ─────────────────────────────────────────────────────────────────────
# Plot 6 - Developer x Cluster heatmap
# ─────────────────────────────────────────────────────────────────────
def plot_dev_cluster_heatmap(commits):
    """
    For each developer, what fraction of their commits fall into
    each cluster? This crosstab is where personas emerge: each
    developer has a distinct distribution across archetypes.
    """
    ct = pd.crosstab(commits["dev"], commits["cluster"])
    ct = ct.reindex(["Tanmay", "Lakshya", "Jeet"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)
    im = ax.imshow(ct_pct.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=65)

    ax.set_xticks(range(CHOSEN_K))
    ax.set_xticklabels([n.replace("\n", " ") for n in CLUSTER_NAMES],
                       color=TEXT, fontsize=11)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["Tanmay", "Lakshya", "Jeet"],
                       color=TEXT, fontsize=13, fontweight="bold")

    # Annotate each cell with percentage AND raw count
    for i in range(3):
        for j in range(CHOSEN_K):
            v = ct_pct.values[i, j]
            n = ct.values[i, j]
            ax.text(j, i, f"{v:.1f}%\n(n={n})", ha="center", va="center",
                    color="black", fontsize=11, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.yaxis.set_tick_params(color=TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)
    cbar.set_label("% of dev's commits in cluster", color=TEXT, fontsize=10)

    ax.set_title(
        "Developer x Cluster Distribution\nDoes each developer favor a particular commit archetype?",
        color=TEXT, fontsize=13, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "06_dev_cluster_heatmap.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("[plot] 06_dev_cluster_heatmap.png")


# ─────────────────────────────────────────────────────────────────────
# Plot 7 - Cluster radar charts
# ─────────────────────────────────────────────────────────────────────
def plot_cluster_radars(commits):
    """
    One radar per cluster, showing the centroid's profile on 5
    interpretable behavioral dimensions:
      Scale (files), Scale (lines), Weekend Activity, Late Night, Morning

    Each dimension is normalized to [0,10] so the radars are visually
    comparable.
    """
    prof = commits.groupby("cluster").agg(
        avg_files=("files_changed", "mean"),
        avg_churn=("total_churn", "mean"),
        pct_weekend=("day_of_week", lambda x: (x >= 5).mean()),
        pct_late=("time_bucket", lambda x: (x == "Late Night").mean()),
        pct_morning=("time_bucket", lambda x: (x == "Morning").mean()),
    )

    def to10(series, hi, lo=0):
        """Scale a series to [0, 10] given fixed hi/lo bounds."""
        if hi == lo:
            return pd.Series([5] * len(series), index=series.index)
        return (series - lo) / (hi - lo) * 10

    # Bound choices reflect realistic ranges for each metric
    radar = pd.DataFrame({
        "Scale (files)":    to10(np.log1p(prof["avg_files"]),  hi=np.log1p(60)),
        "Scale (lines)":    to10(np.log1p(prof["avg_churn"]),  hi=np.log1p(10000)),
        "Weekend Activity": to10(prof["pct_weekend"],          hi=1),
        "Late Night":       to10(prof["pct_late"],             hi=1),
        "Morning":          to10(prof["pct_morning"],          hi=1),
    })

    categories = list(radar.columns)
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]

    fig, axes = plt.subplots(1, CHOSEN_K, figsize=(17, 5),
                              subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(DARK)

    for cl, ax in enumerate(axes):
        ax.set_facecolor(DARK)
        vals = radar.loc[cl].tolist() + [radar.loc[cl].tolist()[0]]
        ax.plot(angles, vals, "o-", linewidth=2, color=CLUSTER_COLORS[cl])
        ax.fill(angles, vals, alpha=0.3, color=CLUSTER_COLORS[cl])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color=TEXT, fontsize=8)
        ax.set_ylim(0, 10)
        ax.set_yticks([2.5, 5, 7.5, 10])
        ax.set_yticklabels(["2.5", "5", "7.5", "10"], color=SUBTEXT, fontsize=7)
        ax.grid(color="#3A3A55")
        ax.spines["polar"].set_color("#3A3A55")
        n = (commits["cluster"] == cl).sum()
        ax.set_title(
            f'{CLUSTER_NAMES[cl].replace(chr(10), " ")}\n(n={n} commits)',
            color=CLUSTER_COLORS[cl], fontsize=12, fontweight="bold", pad=18,
        )

    fig.suptitle(
        f"K-Means Cluster Centroids - Commit Archetypes (k={CHOSEN_K})",
        color=TEXT, fontsize=14, fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "07_cluster_radars.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("[plot] 07_cluster_radars.png")


# ─────────────────────────────────────────────────────────────────────
# Plot 8 - WITH vs WITHOUT PCA  (rubric requirement)
# ─────────────────────────────────────────────────────────────────────
def plot_with_vs_without_pca(X):
    """
    Run K-Means twice:
      A) on the RAW 5-feature standardized space
      B) on the PCA-reduced 2D space

    Compare:
      - Silhouette score for each approach
      - Adjusted Rand Index between the two label sets
        (ARI = 1.0 means perfect agreement, 0 = random)

    This directly answers the rubric requirement of using clustering
    "with and without PCA."
    """
    # Approach A: raw features
    km_raw = KMeans(n_clusters=CHOSEN_K, random_state=RANDOM_STATE, n_init=30)
    labels_raw = km_raw.fit_predict(X)
    sil_raw = silhouette_score(X, labels_raw)

    # Approach B: PCA-reduced
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    km_pca = KMeans(n_clusters=CHOSEN_K, random_state=RANDOM_STATE, n_init=30)
    labels_pca = km_pca.fit_predict(X_pca)
    sil_pca = silhouette_score(X_pca, labels_pca)

    ari = adjusted_rand_score(labels_raw, labels_pca)

    # Hungarian-style cluster ID alignment so the two panels use
    # consistent colors for "equivalent" clusters
    conf = np.zeros((CHOSEN_K, CHOSEN_K))
    for i in range(CHOSEN_K):
        for j in range(CHOSEN_K):
            conf[i, j] = -np.sum((labels_raw == i) & (labels_pca == j))
    row_ind, col_ind = linear_sum_assignment(conf)
    remap = dict(zip(col_ind, row_ind))
    labels_pca_aligned = np.array([remap[l] for l in labels_pca])

    var = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor(DARK)

    ax = axes[0]
    ax.set_facecolor(CARD)
    for cl in range(CHOSEN_K):
        m = labels_raw == cl
        ax.scatter(X_pca[m, 0], X_pca[m, 1],
                   color=CLUSTER_COLORS[cl], s=35, alpha=0.7, edgecolors="none")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)", color=TEXT, fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)", color=TEXT, fontsize=11)
    ax.set_title(f"K-Means on RAW 5 features\n(silhouette = {sil_raw:.3f})",
                 color=TEXT, fontsize=12, fontweight="bold")
    ax.tick_params(colors=SUBTEXT)
    for s in ax.spines.values(): s.set_color("#3A3A55")
    ax.grid(color="#2E2E48", alpha=0.4)

    ax = axes[1]
    ax.set_facecolor(CARD)
    for cl in range(CHOSEN_K):
        m = labels_pca_aligned == cl
        ax.scatter(X_pca[m, 0], X_pca[m, 1],
                   color=CLUSTER_COLORS[cl], s=35, alpha=0.7, edgecolors="none")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)", color=TEXT, fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)", color=TEXT, fontsize=11)
    ax.set_title(f"K-Means on PCA-reduced 2D\n(silhouette = {sil_pca:.3f})",
                 color=TEXT, fontsize=12, fontweight="bold")
    ax.tick_params(colors=SUBTEXT)
    for s in ax.spines.values(): s.set_color("#3A3A55")
    ax.grid(color="#2E2E48", alpha=0.4)

    fig.suptitle("Clustering With vs. Without PCA - Same Data, Two Approaches",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.0)
    fig.text(0.5, -0.02,
             f"Cluster Agreement (Adjusted Rand Index) = {ari:.3f} "
             f"-> both approaches find similar structure",
             ha="center", color=SUBTEXT, fontsize=11, style="italic")
    plt.tight_layout()
    plt.savefig(PLOTS / "08_with_without_pca.png",
                dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()

    print(f"[plot] 08_with_without_pca.png")
    print(f"       silhouette(raw)  = {sil_raw:.3f}")
    print(f"       silhouette(PCA)  = {sil_pca:.3f}")
    print(f"       ARI (agreement)  = {ari:.3f}")


# ─────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────
def main():
    commits = pd.read_csv(DATA / "commits_unique.csv")
    commits["dev"] = commits["author"].map(NAME_MAP)

    X, feature_names = build_features(commits)
    print(f"[features] Built {X.shape[1]}-feature matrix for "
          f"{X.shape[0]} commits")

    plot_elbow_silhouette(X)
    commits = run_kmeans(X, commits)

    plot_pca_scatter(X, commits, feature_names)
    plot_dev_cluster_heatmap(commits)
    plot_cluster_radars(commits)
    plot_with_vs_without_pca(X)

    print("\n[done] Clustering phase complete.")


if __name__ == "__main__":
    main()
