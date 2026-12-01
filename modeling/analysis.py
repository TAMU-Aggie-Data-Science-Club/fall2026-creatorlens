"""Lightweight diagnostics: feature correlations, outlier flags, clustering stability."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from .features import PERFORMANCE_FEATURES

ROBUST_Z_LIMIT = 3.5


def correlations(df) -> pd.DataFrame:
    """Spearman rank correlations among the six features (long format, one row per pair)."""
    corr = df[PERFORMANCE_FEATURES].corr(method="spearman")
    corr.index.name = "feature_a"
    return corr.reset_index().melt(id_vars="feature_a", var_name="feature_b", value_name="spearman")


def outlier_flags(df) -> pd.DataFrame:
    """Robust z-scores (median / MAD) per feature; |z| > 3.5 is flagged, never removed."""
    out = pd.DataFrame({"video_id": df["video_id"].values})
    flagged = []
    for f in PERFORMANCE_FEATURES:
        x = df[f].to_numpy(dtype=float)
        mad = np.median(np.abs(x - np.median(x)))
        z = np.zeros_like(x) if mad == 0 else 0.6745 * (x - np.median(x)) / mad
        flag = np.abs(z) > ROBUST_Z_LIMIT
        out[f"outlier_{f}"] = flag
        flagged.append(flag)
    out["outlier_feature_count"] = np.sum(flagged, axis=0)
    return out


def seed_stability(X, k, seeds) -> dict:
    """Agreement (adjusted Rand index) between K-means runs that differ only by seed."""
    runs = [KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X) for s in seeds]
    scores = [adjusted_rand_score(runs[0], r) for r in runs[1:]]
    return {"seed_ari_mean": float(np.mean(scores)) if scores else np.nan,
            "seed_ari_min": float(np.min(scores)) if scores else np.nan}


def subsample_stability(X, k, n_subsamples, fraction, random_state) -> dict:
    """Refit on random subsamples and compare with the full-data labels on the same videos."""
    full = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
    rng = np.random.default_rng(random_state)
    size = int(len(X) * fraction)
    scores = []
    for _ in range(n_subsamples):
        if size <= k:
            break
        idx = rng.choice(len(X), size=size, replace=False)
        sub = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X[idx])
        scores.append(adjusted_rand_score(full[idx], sub))
    return {"subsample_ari_mean": float(np.mean(scores)) if scores else np.nan,
            "subsample_ari_min": float(np.min(scores)) if scores else np.nan}


def stability(X, k, config, random_state) -> dict:
    return {**seed_stability(X, k, config.seeds),
            **subsample_stability(X, k, config.n_subsamples, config.subsample_fraction, random_state)}
