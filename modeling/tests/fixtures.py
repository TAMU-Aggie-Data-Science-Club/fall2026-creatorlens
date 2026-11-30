"""Synthetic cohorts and a deterministic fake embedder for the modeling tests."""

import numpy as np
import pandas as pd

TOPIC_WORDS = {
    "gpu": ["gaming pc build rtx", "best gpu benchmark rtx", "budget gaming pc rtx"],
    "python": ["python tutorial beginners", "learn python lists", "python pandas tutorial"],
    "cloud": ["aws cloud certification", "aws lambda cloud guide", "cloud storage aws"],
}


def make_videos(n_per_topic=40, shorts=True, seed=0):
    """One row per video in the schema used by the Kaggle tech CSV (pre column_map)."""
    rng = np.random.default_rng(seed)
    rows = []
    for t, (topic, titles) in enumerate(TOPIC_WORDS.items()):
        for i in range(n_per_topic):
            high = i % 2 == 0
            views = int(rng.integers(50_000, 200_000) if high else rng.integers(100, 2_000))
            seconds = 40 if (shorts and i % 4 == 0) else 600 + i
            rows.append({
                "video_id": f"{topic}{i:03d}",
                "title": f"{titles[i % 3]} part {i}",
                "published_at": (pd.Timestamp("2025-10-01", tz="UTC")
                                 + pd.Timedelta(days=int(rng.integers(0, 40)))).isoformat(),
                "views": views,
                "likes": int(views * rng.uniform(0.01, 0.06)),
                "comments": int(views * rng.uniform(0.0005, 0.004)),
                "duration": f"PT{seconds // 60}M{seconds % 60}S",
                "channel_id": f"UC{t}{i % 5}",
                "channel_name": f"{topic} channel {i % 5}",
                "scraped_at": "2025-11-20T13:37:53",
            })
    return pd.DataFrame(rows)


def fake_embed(titles):
    """Topic one-hot plus small noise, L2-normalized: clusters are recoverable by construction."""
    rng = np.random.default_rng(len(titles))
    keys = list(TOPIC_WORDS)
    X = np.zeros((len(titles), 8))
    for row, title in enumerate(titles):
        for col, key in enumerate(keys):
            if any(word in title for word in {"gpu": ["rtx", "gpu"], "python": ["python"],
                                              "cloud": ["aws", "cloud"]}[key]):
                X[row, col] = 1.0
    X += rng.normal(0, 0.05, X.shape)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


COLUMN_MAP = {"views": "view_count", "likes": "like_count", "comments": "comment_count",
              "scraped_at": "observed_at"}


def config_dict(csv_path, out_dir, **overrides):
    data = {
        "run_name": "synthetic",
        "cohort_label": "synthetic_cohort",
        "input": {"kind": "video_csv", "path": str(csv_path), "column_map": COLUMN_MAP},
        "output_dir": str(out_dir),
        "cache_dir": str(out_dir / "cache"),
        "topics": {"k": "auto", "k_candidates": [2, 3, 4, 5], "reference_k": 3, "min_cluster_size": 5},
        "performance": {"k": 3, "k_candidates": [2, 3, 4], "min_videos": 20},
        "stability": {"seeds": [0, 1], "n_subsamples": 2, "subsample_fraction": 0.8},
    }
    data.update(overrides)
    return data
