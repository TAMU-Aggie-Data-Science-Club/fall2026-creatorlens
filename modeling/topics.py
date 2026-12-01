"""Topic clustering of video titles: sentence embeddings -> K-means (cosine geometry).

Cluster IDs are arbitrary and change whenever the data, k, or seed change, so labels are
never hardcoded to IDs. Each run gets automatic descriptions; manually reviewed labels are
applied only when they were written for the exact same run fingerprint.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score

MANUAL_LABEL_COLUMNS = ["fingerprint", "topic_cluster", "manual_label", "review_note"]


def _digest(parts) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def embed(titles, model_name, cache_dir=None) -> np.ndarray:
    """L2-normalized sentence embeddings, cached on disk by (model, titles)."""
    titles = [str(t) for t in titles]
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"embeddings_{model_name.replace('/', '_')}_{_digest(titles)[:16]}.npy"
        if cache.exists():
            return np.load(cache)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    X = model.encode(titles, normalize_embeddings=True, show_progress_bar=False)
    X = np.asarray(X, dtype=np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, X)
    return X


def evaluate_k(X, k_candidates, random_state, sample_size=None) -> pd.DataFrame:
    """Score each candidate k. ``sample_size`` computes silhouette on a random sample (quadratic cost)."""
    rows = []
    for k in sorted(set(k_candidates)):
        if k < 2 or k >= len(X):
            continue
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        sizes = np.bincount(model.labels_, minlength=k)
        rows.append({
            "k": k,
            "cosine_silhouette": silhouette_score(
                X, model.labels_, metric="cosine", random_state=random_state,
                sample_size=sample_size if sample_size and sample_size < len(X) else None),
            "davies_bouldin": davies_bouldin_score(X, model.labels_),
            "inertia": model.inertia_,
            "min_cluster_size": int(sizes.min()),
            "max_cluster_size": int(sizes.max()),
            "cluster_sizes": " ".join(map(str, sorted(sizes, reverse=True))),
        })
    return pd.DataFrame(rows)


def choose_k(metrics: pd.DataFrame, setting, min_cluster_size):
    """Return (k, reason). "auto" = best cosine silhouette among k whose smallest
    cluster has at least ``min_cluster_size`` videos."""
    if setting != "auto":
        return int(setting), "fixed in config"
    if metrics.empty:
        raise ValueError("No feasible topic k: too few videos for the candidate range")
    eligible = metrics[metrics["min_cluster_size"] >= min_cluster_size]
    pool, note = (eligible, "") if not eligible.empty else (metrics, "; no k met the size floor")
    best = pool.loc[pool["cosine_silhouette"].idxmax()]
    return int(best["k"]), (f"auto: best cosine silhouette ({best['cosine_silhouette']:.3f}) "
                            f"with min cluster size >= {min_cluster_size}{note}")


def fit(X, k, random_state):
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    return model.labels_, model.cluster_centers_


def fingerprint(video_ids, model_name, k, random_state) -> str:
    """Identifies one exact topic model; manual labels are only valid for a matching run."""
    return _digest([model_name, k, random_state, *sorted(map(str, video_ids))])[:12]


def _distinctive_terms(titles, labels, n_terms):
    """Terms whose mean TF-IDF in a cluster most exceeds their mean across all titles."""
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.5,
                              token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\+#]+\b")
        tfidf = vec.fit_transform(titles)
    except ValueError:  # empty vocabulary (tiny or non-English input)
        return {c: [] for c in np.unique(labels)}
    terms = np.array(vec.get_feature_names_out())
    overall = np.asarray(tfidf.mean(axis=0)).ravel()
    result = {}
    for c in np.unique(labels):
        score = np.asarray(tfidf[labels == c].mean(axis=0)).ravel() - overall
        order = np.argsort(score)[::-1][:n_terms]
        result[c] = [terms[i] for i in order if score[i] > 0]
    return result


def describe(df, X, labels, centers, n_titles, n_terms) -> pd.DataFrame:
    """Representative titles, distinctive terms, channel concentration, and an automatic label."""
    titles = df["title"].astype(str).to_numpy()
    terms = _distinctive_terms(titles, labels, n_terms)
    rows = []
    for c in range(len(centers)):
        idx = np.where(labels == c)[0]
        # Embeddings are unit length, so the dot product with the centroid ranks by cosine similarity.
        order = idx[np.argsort(-(X[idx] @ centers[c]))]
        reps = list(dict.fromkeys(titles[order]))[:n_titles]
        channels = df.iloc[idx]["channel_name"].value_counts()
        top = terms.get(c, [])
        rows.append({
            "topic_cluster": c,
            "video_count": len(idx),
            "auto_label": " / ".join(top[:3]) if top else f"Topic {c} (no distinctive terms)",
            "top_terms": ", ".join(top),
            "representative_titles": " || ".join(reps),
            "channel_count": int(channels.size),
            "top_channel": channels.index[0] if channels.size else "",
            "top_channel_share": channels.iloc[0] / len(idx) if channels.size else np.nan,
        })
    return pd.DataFrame(rows)


def apply_manual_labels(summary: pd.DataFrame, labels_path, run_fingerprint):
    """Add manual_label / topic_label / label_source / topic_quality_flag. Returns (summary, n_applied).

    Only labels; cluster assignments are never changed. The optional ``quality_flag`` column of
    the labels file (e.g. ``mixed``) is carried through so dashboards can mark reviewed caveats.
    """
    summary = summary.copy()
    summary["manual_label"] = pd.NA
    summary["topic_quality_flag"] = pd.NA
    if labels_path is not None and Path(labels_path).exists():
        manual = pd.read_csv(labels_path, dtype={"fingerprint": str})
        manual = manual[manual["fingerprint"] == run_fingerprint]
        ids = manual["topic_cluster"].astype(int)
        summary["manual_label"] = summary["topic_cluster"].map(dict(zip(ids, manual["manual_label"])))
        if "quality_flag" in manual:
            summary["topic_quality_flag"] = summary["topic_cluster"].map(dict(zip(ids, manual["quality_flag"])))
    has_manual = summary["manual_label"].notna()
    summary["topic_label"] = summary["manual_label"].where(has_manual, summary["auto_label"])
    summary["label_source"] = np.where(has_manual, "manual_review", "automatic")
    return summary, int(has_manual.sum())


def semantic_projection(X, random_state):
    """2D PCA of title embeddings, for the semantic scatterplot only (not used for clustering)."""
    pca = PCA(n_components=2, random_state=random_state)
    return pca.fit_transform(X), pca.explained_variance_ratio_


def coherence_by_topic(X, labels, random_state, sample_size=None) -> pd.Series:
    """Mean cosine silhouette per topic. With ``sample_size``, computed on a stratified sample
    (every topic keeps at least 50 videos or all of its videos) so the cost stays bounded."""
    from sklearn.metrics import silhouette_samples

    labels = np.asarray(labels)
    if not sample_size or sample_size >= len(X):
        return pd.Series(silhouette_samples(X, labels, metric="cosine")).groupby(labels).mean()
    rng = np.random.default_rng(random_state)
    idx = []
    for c in np.unique(labels):
        members = np.where(labels == c)[0]
        n = min(len(members), max(50, int(round(sample_size * len(members) / len(labels)))))
        idx.extend(rng.choice(members, size=n, replace=False))
    idx = np.sort(np.array(idx))
    values = silhouette_samples(X[idx], labels[idx], metric="cosine")
    return pd.Series(values).groupby(labels[idx]).mean()
