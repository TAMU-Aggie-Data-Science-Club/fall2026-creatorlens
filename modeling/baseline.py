"""Reproduce the original experimental model so refactored results can be compared with it.

Original procedure (experimental repository):
- Topics: all-MiniLM-L6-v2 title embeddings, K-means k=8, random_state=42, on every video
  with views > 0 (no date filter).
- Performance: same six features, StandardScaler -> PCA(3, random_state=0) -> K-means k=4
  (random_state=0), Shorts (< 180 s) and long-form separately, on a publication-date window.
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from . import performance, topics
from .dataset import clean
from .features import add_features

ORIGINAL_TOPIC_SEED = 42
ORIGINAL_PERFORMANCE_SEED = 0


def run(raw, config, embed_fn):
    """Return video-level baseline assignments: video_id, baseline_topic_cluster,
    baseline_performance_cluster, baseline_performance_rank (NaN outside the window)."""
    base = config.baseline
    shorts_max = config.filters.shorts_max_seconds
    # The original topic model used every row with a non-empty title, in file order.
    all_videos = raw.dropna(subset=["title"])
    all_videos = all_videos[all_videos["title"].astype(str).str.strip() != ""]
    all_videos = all_videos.drop_duplicates("video_id")
    X = embed_fn(all_videos["title"].astype(str).tolist())
    labels = KMeans(n_clusters=base.topic_k, n_init=10,
                    random_state=ORIGINAL_TOPIC_SEED).fit_predict(X)
    out = pd.DataFrame({"video_id": all_videos["video_id"].values, "baseline_topic_cluster": labels})

    window, _ = clean(raw, base.performance_published_start, base.performance_published_end)
    window = add_features(window, shorts_max)
    parts = []
    for _, subset in window.groupby("video_format"):
        if len(subset) < config.performance.min_videos:
            continue
        assigned, _, _ = performance.fit(subset, base.performance_k, 3, ORIGINAL_PERFORMANCE_SEED)
        parts.append(assigned[["video_id", "performance_cluster", "performance_rank"]])
    if parts:
        perf = pd.concat(parts).rename(columns={
            "performance_cluster": "baseline_performance_cluster",
            "performance_rank": "baseline_performance_rank"})
        out = out.merge(perf, on="video_id", how="left")
    return out


def compare(current: pd.DataFrame, baseline: pd.DataFrame, reference_path=None) -> pd.DataFrame:
    """Agreement between refactored, reproduced-baseline, and (optionally) original exports,
    matched on video_id. ARI = 1 means identical partitions up to relabeling."""
    rows = []

    def add(name, left, right, lcol, rcol):
        merged = left[["video_id", lcol]].merge(right[["video_id", rcol]], on="video_id").dropna()
        if len(merged):
            rows.append({"comparison": name, "matched_videos": len(merged),
                         "adjusted_rand_index": adjusted_rand_score(merged[lcol], merged[rcol])})

    add("topics: refactored vs reproduced baseline", current, baseline,
        "topic_cluster", "baseline_topic_cluster")
    if "baseline_performance_rank" in baseline:
        add("performance rank: refactored vs reproduced baseline", current, baseline,
            "performance_rank", "baseline_performance_rank")
    if reference_path is not None and reference_path.exists():
        original = pd.read_csv(reference_path, dtype={"video_id": str})
        if {"video_id", "topic_cluster"} <= set(original.columns):
            add("topics: reproduced baseline vs original experimental export", baseline,
                original.rename(columns={"topic_cluster": "original_topic"}),
                "baseline_topic_cluster", "original_topic")
        if {"video_id", "performance_rank"} <= set(original.columns):
            add("performance rank: reproduced baseline vs original experimental export", baseline,
                original.rename(columns={"performance_rank": "original_rank"}),
                "baseline_performance_rank", "original_rank")
    return pd.DataFrame(rows)
