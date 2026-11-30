"""Performance clustering: standardize six features -> PCA -> K-means, per video format.

This PCA is part of the model (clusters are fit in PCA space). It is unrelated to the
2D semantic PCA in topics.py, which exists only for visualization.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_LABELS, PERFORMANCE_FEATURES


def project(df, n_components, random_state):
    """Standardize the six features and project onto principal components."""
    scaled = StandardScaler().fit_transform(df[PERFORMANCE_FEATURES])
    n_components = min(n_components, scaled.shape[1], len(df))
    pca = PCA(n_components=n_components, random_state=random_state)
    return pca.fit_transform(scaled), pca


def evaluate_k(X, k_candidates, random_state):
    """Silhouette, Davies-Bouldin, inertia, and cluster sizes for each feasible k."""
    rows = []
    for k in k_candidates:
        if k < 2 or k >= len(X):
            continue
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        labels = model.labels_
        sizes = np.bincount(labels, minlength=k)
        rows.append({
            "k": k,
            "silhouette": silhouette_score(X, labels),
            "davies_bouldin": davies_bouldin_score(X, labels),
            "inertia": model.inertia_,
            "min_cluster_size": int(sizes.min()),
            "max_cluster_size": int(sizes.max()),
            "cluster_sizes": " ".join(map(str, sorted(sizes, reverse=True))),
        })
    return pd.DataFrame(rows)


def fit(df, k, n_components, random_state):
    """Fit the performance model on one format subset.

    Returns (assignments, pca, X) where assignments has video_id, performance_cluster,
    performance_rank (1 = highest median views per day) and perf_pc1..n.
    """
    X, pca = project(df, n_components, random_state)
    k = min(k, len(df) - 1)
    labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
    out = pd.DataFrame({"video_id": df["video_id"].values, "performance_cluster": labels})
    for i in range(X.shape[1]):
        out[f"perf_pc{i + 1}"] = X[:, i]
    medians = df.assign(_c=labels).groupby("_c")["views_per_day"].median()
    rank = {c: r for r, c in enumerate(medians.sort_values(ascending=False).index, start=1)}
    out["performance_rank"] = out["performance_cluster"].map(rank)
    return out, pca, X


def loadings(pca) -> pd.DataFrame:
    """How strongly each original feature contributes to each performance PC."""
    table = pd.DataFrame(pca.components_.T, index=PERFORMANCE_FEATURES,
                         columns=[f"perf_pc{i + 1}" for i in range(pca.n_components_)])
    table.index.name = "feature"
    return table.reset_index()


def _level(z):
    if z >= 0.5:
        return "high"
    if z <= -0.5:
        return "low"
    return "average"


def profiles(df, assignments) -> pd.DataFrame:
    """Per-cluster medians of all six features, as z-scores against the whole format subset.

    A z-score of +1 means the cluster's median is one standard deviation above the
    subset mean for that feature. Descriptions come from these measured profiles.
    """
    data = df.merge(assignments[["video_id", "performance_cluster", "performance_rank"]], on="video_id")
    mean, std = data[PERFORMANCE_FEATURES].mean(), data[PERFORMANCE_FEATURES].std(ddof=0).replace(0, 1)
    rows = []
    for (cluster, rank), group in data.groupby(["performance_cluster", "performance_rank"]):
        med = group[PERFORMANCE_FEATURES].median()
        z = (med - mean) / std
        reach = z[["log_views", "log_views_per_day"]].mean()
        engagement = z[["like_rate", "comment_rate"]].mean()
        top = z.abs().sort_values(ascending=False).index[:2]
        distinct = ", ".join(f"{'higher' if z[f] > 0 else 'lower'} {FEATURE_LABELS[f]}" for f in top)
        row = {
            "performance_cluster": int(cluster), "performance_rank": int(rank),
            "video_count": int(len(group)),
            "share_of_videos": len(group) / len(data),
            "median_views": group["view_count"].median(),
            "median_views_per_day": group["views_per_day"].median(),
            "median_like_rate_pct": group["like_rate"].median() * 100,
            "median_comment_rate_pct": group["comment_rate"].median() * 100,
            "reach_level": _level(reach), "engagement_level": _level(engagement),
            "description": (f"{_level(reach).capitalize()} reach, {_level(engagement)} engagement "
                            f"(most distinctive: {distinct})"),
        }
        row.update({f"z_{f}": z[f] for f in PERFORMANCE_FEATURES})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("performance_rank").reset_index(drop=True)
