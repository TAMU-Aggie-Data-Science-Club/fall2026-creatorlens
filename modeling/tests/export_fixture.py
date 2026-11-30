"""A small, internally consistent set of dashboard exports built from modeling/schema.py.

Uses pandas only, so visualization-side tests run without the modeling dependencies.
"""

import json
import math
from pathlib import Path

import pandas as pd

from modeling import schema

FILLERS = {"string": "x", "float": 0.5, "integer": 1, "boolean": True, "datetime": "2025-11-20T00:00:00+00:00"}


def _conform(name, df):
    """Add any schema column not set explicitly, with a type-appropriate value; enforce order."""
    for col, dtype, *_ in schema.EXPORTS[name][1]:
        if col not in df:
            df[col] = FILLERS[dtype]
    return df[schema.columns(name)]


def make_videos(formats=("Shorts", "Long-form"), topics=3, ranks=3, per_cell=2):
    rows = []
    for fmt in formats:
        for t in range(topics):
            for r in range(1, ranks + 1):
                for i in range(per_cell):
                    vpd = 1000.0 / r * (1 + 0.01 * i + 0.001 * t)
                    rows.append({
                        "cohort": "test_cohort", "video_id": f"{fmt[0]}{t}{r}{i}", "channel_id": f"UC{t}",
                        "channel_name": f"Channel {t}", "title": f"Topic {t} video {r}-{i}",
                        "video_format": fmt, "duration_sec": 60.0 if fmt == "Shorts" else 600.0,
                        "view_count": int(vpd * 10), "like_count": int(vpd * 0.4), "comment_count": int(vpd * 0.02),
                        "age_days": 10.0, "views_per_day": vpd, "like_rate_pct": 4.0, "comment_rate_pct": 0.2,
                        "log_views_per_day": math.log1p(vpd),
                        "topic_cluster": t, "topic_label": f"topic {t}", "topic_label_source": "automatic",
                        "performance_cluster": r + 10, "performance_rank": r,
                        "performance_description": f"Level {r} reach, average engagement (most distinctive: views)",
                        "perf_pc1": float(-r + 0.1 * i), "perf_pc2": float(t), "perf_pc3": float(i),
                        "semantic_viz_x": float(t + 0.1 * i), "semantic_viz_y": float(r), "outlier_feature_count": 0,
                    })
    return pd.DataFrame(rows)


def make_export(folder, formats=("Shorts", "Long-form"), fingerprint="abc123"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    videos = make_videos(formats)
    t = {"videos.csv": videos.copy()}

    m = videos.groupby(["topic_cluster", "topic_label", "performance_rank", "video_format"]).size()
    m = m.rename("video_count").reset_index()
    m["topic_total_videos"] = m.groupby(["video_format", "topic_cluster"])["video_count"].transform("sum")
    m["pct_within_topic"] = 100 * m["video_count"] / m["topic_total_videos"]
    t["topic_performance_matrix.csv"] = m

    g = videos.groupby(["video_format", "topic_cluster", "topic_label"])
    t["topic_performance_summary.csv"] = g.agg(
        video_count=("video_id", "size"), channel_count=("channel_id", "nunique"),
        median_views=("view_count", "median"), median_views_per_day=("views_per_day", "median"),
        median_like_rate_pct=("like_rate_pct", "median")).reset_index()

    hr = videos.groupby("topic_cluster")["topic_label"].first().reset_index()
    for fmt in ["Shorts", "Long-form"]:
        tag = fmt.lower().replace("-", "_")
        sub = videos[videos["video_format"] == fmt]
        total = sub.groupby("topic_cluster").size()
        rank1 = sub[sub["performance_rank"] == 1].groupby("topic_cluster").size()
        hr[f"{tag}_total"] = hr["topic_cluster"].map(total)
        hr[f"{tag}_rank1_count"] = hr["topic_cluster"].map(rank1)
        hr[f"{tag}_rank1_pct"] = 100 * hr[f"{tag}_rank1_count"] / hr[f"{tag}_total"]
    t["highest_reach_by_topic.csv"] = hr

    prof = videos.groupby(["video_format", "performance_rank", "performance_cluster", "performance_description"])
    prof = prof.agg(video_count=("video_id", "size"), median_views_per_day=("views_per_day", "median")).reset_index()
    prof = prof.rename(columns={"performance_description": "description"})
    for i, col in enumerate(["z_log_views", "z_log_likes", "z_log_comments", "z_like_rate", "z_comment_rate",
                             "z_log_views_per_day"]):
        prof[col] = 1.0 - prof["performance_rank"] * 0.5 + 0.1 * i
    t["performance_profiles.csv"] = prof

    ts = videos.groupby(["topic_cluster", "topic_label"]).size().rename("video_count").reset_index()
    ts["auto_label"] = ts["topic_label"]
    ts["label_source"] = "automatic"
    ts["manual_label"] = pd.NA
    ts["representative_titles"] = "Title A || Title B || Title C || Title D || Title E || Title F"
    ts["top_channel_share"] = 0.2
    t["topic_summary.csv"] = ts

    feats = ["log_views", "log_likes", "log_comments", "like_rate", "comment_rate", "log_views_per_day"]
    t["performance_pca_loadings.csv"] = pd.DataFrame(
        [{"feature": f, "video_format": fmt, "perf_pc1": 0.4, "perf_pc2": 0.1, "perf_pc3": -0.1}
         for fmt in formats for f in feats])
    t["performance_pca_variance.csv"] = pd.DataFrame(
        [{"video_format": fmt, "component": f"perf_pc{i}", "explained_variance_ratio": 0.3, "cumulative": 0.3 * i}
         for fmt in formats for i in (1, 2, 3)])
    t["topic_k_evaluation.csv"] = pd.DataFrame({"k": [2, 3, 4], "cosine_silhouette": [0.1, 0.2, 0.15],
                                                "selected": [False, True, False]})
    t["performance_k_evaluation.csv"] = pd.DataFrame(
        [{"k": k, "silhouette": 0.3, "video_format": fmt, "selected": k == 3} for fmt in formats for k in (2, 3, 4)])
    t["stability.csv"] = pd.DataFrame(
        [{"model": "topics", "video_format": "All", "k": 3, "seed_ari_mean": 0.9, "seed_ari_min": 0.8,
          "subsample_ari_mean": 0.85, "subsample_ari_min": 0.7}]
        + [{"model": "performance", "video_format": fmt, "k": 3, "seed_ari_mean": 1.0, "seed_ari_min": 1.0,
            "subsample_ari_mean": 0.95, "subsample_ari_min": 0.9} for fmt in formats])
    t["feature_correlations.csv"] = pd.DataFrame(
        [{"feature_a": a, "feature_b": b, "spearman": 1.0 if a == b else 0.5, "video_format": "All"}
         for a in feats for b in feats])
    t["baseline_comparison.csv"] = pd.DataFrame({"comparison": ["topics"], "matched_videos": [len(videos)],
                                                 "adjusted_rand_index": [1.0]})
    for name, df in t.items():
        _conform(name, df).to_csv(folder / name, index=False)
    (folder / "figures").mkdir(exist_ok=True)
    (folder / "figures" / "example.png").write_bytes(b"\x89PNG\r\n")
    manifest = {
        "run_name": folder.name, "cohort": "test_cohort",
        "data_quality": {"input_rows": len(videos) + 5, "clean_rows": len(videos)},
        "topics": {"k": 3, "selection": "fixed in config", "fingerprint": fingerprint,
                   "semantic_viz_pca_explained_variance": [0.05, 0.03]},
        "performance": {fmt: {"status": "fit", "videos": int((videos["video_format"] == fmt).sum()), "k": 3,
                              "best_silhouette_k": 3, "pca_total_explained_variance": 0.9} for fmt in formats},
        "config": {"input": {"kind": "video_csv", "path": "data/raw/test.csv"},
                   "filters": {"published_start": None, "published_end": None, "shorts_max_seconds": 180}},
    }
    (folder / "run_manifest.json").write_text(json.dumps(manifest))
    return folder
