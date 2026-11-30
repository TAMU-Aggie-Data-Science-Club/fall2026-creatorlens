"""End-to-end run: load -> clean -> features -> topics -> performance -> diagnostics -> exports."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import silhouette_samples

from . import analysis, baseline, interactive, performance, plots, schema, topics, validate
from .dataset import clean, load_input
from .features import add_features

VIDEO_COLUMNS = schema.VIDEO_COLUMNS


def _conform(name, table):
    """Write dashboard exports with exactly the documented columns, in the documented order."""
    if name not in schema.EXPORTS:
        return table
    cols = schema.columns(name)
    extra = set(table.columns) - set(cols)
    if extra:
        raise ValueError(f"{name} has undocumented columns {sorted(extra)}; add them to modeling/schema.py")
    return table.reindex(columns=cols)


def _unique_labels(summary):
    """Display labels must be unique within a run; append the cluster ID on collisions."""
    dup = summary["topic_label"].duplicated(keep=False)
    summary.loc[dup, "topic_label"] = (summary.loc[dup, "topic_label"] + " [" +
                                       summary.loc[dup, "topic_cluster"].astype(str) + "]")
    return summary


def run_topics(df, config, embed_fn, log):
    cfg, rs = config.topics, config.random_state
    X = embed_fn(df["title"].tolist())
    candidates = list(cfg.k_candidates) + ([cfg.reference_k] if cfg.reference_k else [])
    metrics = topics.evaluate_k(X, candidates, rs)
    k, reason = topics.choose_k(metrics, cfg.k, cfg.min_cluster_size)
    labels, centers = topics.fit(X, k, rs)
    fp = topics.fingerprint(df["video_id"], cfg.model_name, k, rs)
    summary = topics.describe(df, X, labels, centers, cfg.n_representative_titles, cfg.n_terms)
    # Per-topic coherence: mean cosine silhouette of the topic's titles (near 0 or below = mixed topic).
    per_video = silhouette_samples(X, labels, metric="cosine")
    summary["mean_silhouette"] = summary["topic_cluster"].map(
        pd.Series(per_video).groupby(labels).mean())
    summary, n_manual = topics.apply_manual_labels(summary, config.resolve(cfg.manual_labels_path), fp)
    summary = _unique_labels(summary)
    coords, variance = topics.semantic_projection(X, rs)
    log(f"topics: k={k} ({reason}); fingerprint {fp}; manual labels applied: {n_manual}/{k}")
    metrics["selected"] = metrics["k"] == k
    assigned = pd.DataFrame({"video_id": df["video_id"].values, "topic_cluster": labels,
                             "semantic_viz_x": coords[:, 0], "semantic_viz_y": coords[:, 1]})
    meta = {"k": k, "selection": reason, "fingerprint": fp, "manual_labels_applied": n_manual,
            "semantic_viz_pca_explained_variance": [float(v) for v in variance],
            "stability": analysis.stability(X, k, config.stability, rs)}
    return assigned, summary, metrics, meta


def run_performance(df, config, log):
    cfg, rs = config.performance, config.random_state
    assigned, metrics, variance, loads, profiles, meta = [], [], [], [], [], {}
    for fmt in ["Shorts", "Long-form"]:
        subset = df[df["video_format"] == fmt]
        if subset.empty:
            meta[fmt] = {"status": "absent", "videos": 0, "reason": "no videos in this format"}
            log(f"performance [{fmt}]: no videos in this cohort")
            continue
        if len(subset) < cfg.min_videos:
            meta[fmt] = {"status": "skipped", "videos": int(len(subset)),
                         "reason": f"fewer than performance.min_videos={cfg.min_videos}"}
            log(f"performance [{fmt}]: skipped ({len(subset)} videos)")
            continue
        X, pca = performance.project(subset, cfg.n_components, rs)
        m = performance.evaluate_k(X, cfg.k_candidates, rs).assign(video_format=fmt)
        a, pca, X = performance.fit(subset, cfg.k, cfg.n_components, rs)
        k_used = a["performance_cluster"].nunique()
        m["selected"] = m["k"] == k_used
        best = int(m.loc[m["silhouette"].idxmax(), "k"]) if not m.empty else None
        prof = performance.profiles(subset, a).assign(video_format=fmt)
        a = a.merge(prof[["performance_cluster", "description"]], on="performance_cluster")
        assigned.append(a.rename(columns={"description": "performance_description"}))
        metrics.append(m)
        profiles.append(prof)
        variance.append(pd.DataFrame({"video_format": fmt,
                                      "component": [f"perf_pc{i + 1}" for i in range(pca.n_components_)],
                                      "explained_variance_ratio": pca.explained_variance_ratio_,
                                      "cumulative": np.cumsum(pca.explained_variance_ratio_)}))
        loads.append(performance.loadings(pca).assign(video_format=fmt))
        meta[fmt] = {"status": "fit", "videos": int(len(subset)), "k": int(k_used),
                     "best_silhouette_k": best,
                     "pca_total_explained_variance": float(pca.explained_variance_ratio_.sum()),
                     "stability": analysis.stability(X, k_used, config.stability, rs)}
        log(f"performance [{fmt}]: {len(subset)} videos, k={k_used} (best silhouette k={best}), "
            f"PCA variance {pca.explained_variance_ratio_.sum():.2f}")
    cat = lambda parts: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return cat(assigned), cat(metrics), cat(variance), cat(loads), cat(profiles), meta


def topic_performance_tables(videos):
    """Topic x performance-rank counts/percentages and continuous summaries, per format."""
    fit = videos.dropna(subset=["performance_rank"])
    counts = (fit.groupby(["video_format", "topic_cluster", "topic_label", "performance_rank"])
              .size().rename("video_count").reset_index())
    # Include zero cells so every topic has every rank.
    full = []
    for fmt, part in counts.groupby("video_format"):
        ranks = sorted(fit.loc[fit["video_format"] == fmt, "performance_rank"].unique())
        topics_ = part[["topic_cluster", "topic_label"]].drop_duplicates()
        grid = topics_.merge(pd.DataFrame({"performance_rank": ranks}), how="cross").assign(video_format=fmt)
        full.append(grid.merge(part, how="left", on=list(grid.columns)).fillna({"video_count": 0}))
    matrix = pd.concat(full, ignore_index=True) if full else counts
    if len(matrix):
        matrix["video_count"] = matrix["video_count"].astype(int)
        totals = matrix.groupby(["video_format", "topic_cluster"])["video_count"].transform("sum")
        matrix["topic_total_videos"] = totals
        matrix["pct_within_topic"] = (100 * matrix["video_count"] / totals).round(2)
        matrix["performance_rank"] = matrix["performance_rank"].astype(int)

    q = lambda p: (lambda s: s.quantile(p))
    summary = (videos.groupby(["video_format", "topic_cluster", "topic_label"])
               .agg(video_count=("video_id", "size"), channel_count=("channel_id", "nunique"),
                    median_views=("view_count", "median"),
                    median_views_per_day=("views_per_day", "median"),
                    q1_views_per_day=("views_per_day", q(0.25)),
                    q3_views_per_day=("views_per_day", q(0.75)),
                    median_like_rate_pct=("like_rate_pct", "median"),
                    q1_like_rate_pct=("like_rate_pct", q(0.25)),
                    q3_like_rate_pct=("like_rate_pct", q(0.75)),
                    median_comment_rate_pct=("comment_rate_pct", "median"))
               .reset_index())
    return matrix, summary


def highest_reach_table(matrix):
    """One row per topic: videos and share in performance rank 1, per format (wide)."""
    if matrix.empty:
        return pd.DataFrame(columns=["topic_cluster", "topic_label"])
    totals = matrix.groupby(["topic_cluster", "topic_label", "video_format"])["video_count"].sum()
    rank1 = matrix[matrix["performance_rank"] == 1].set_index(
        ["topic_cluster", "topic_label", "video_format"])["video_count"]
    long = pd.DataFrame({"total": totals, "rank1_count": rank1}).fillna({"rank1_count": 0})
    long["rank1_pct"] = (100 * long["rank1_count"] / long["total"]).round(2)
    wide = long.unstack("video_format")
    wide.columns = [f"{fmt.lower().replace('-', '_')}_{stat}" for stat, fmt in wide.columns]
    return wide.reset_index()


def run(config, embed_fn=None, log=print):
    out = config.run_dir
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if embed_fn is None:
        cache = config.resolve(config.cache_dir)
        embed_fn = lambda titles: topics.embed(titles, config.topics.model_name, cache)

    raw = load_input(config)
    df, quality = clean(raw, config.filters.published_start, config.filters.published_end)
    if df.empty:
        raise ValueError("No videos left after cleaning; see the data quality counts")
    df = add_features(df, config.filters.shorts_max_seconds)
    df["cohort"] = config.cohort_label
    df["like_rate_pct"] = df["like_rate"] * 100
    df["comment_rate_pct"] = df["comment_rate"] * 100
    quality["videos_by_format"] = df["video_format"].value_counts().to_dict()
    log(f"{config.cohort_label}: {quality['clean_rows']} of {quality['input_rows']} rows usable "
        f"({quality['videos_by_format']})")

    t_assigned, t_summary, t_metrics, t_meta = run_topics(df, config, embed_fn, log)
    p_assigned, p_metrics, p_var, p_load, p_prof, p_meta = run_performance(df, config, log)
    outliers = analysis.outlier_flags(df)

    videos = (df.merge(t_assigned, on="video_id")
              .merge(t_summary[["topic_cluster", "topic_label", "label_source", "topic_quality_flag"]],
                     on="topic_cluster")
              .rename(columns={"label_source": "topic_label_source"})
              .merge(outliers[["video_id", "outlier_feature_count"]], on="video_id"))
    videos = videos.merge(p_assigned, on="video_id", how="left") if len(p_assigned) else videos
    for col in VIDEO_COLUMNS:
        if col not in videos:
            videos[col] = pd.NA
    videos = videos[VIDEO_COLUMNS]
    assert videos["video_id"].is_unique and len(videos) == len(df)

    matrix, topic_perf = topic_performance_tables(videos)
    highest = highest_reach_table(matrix)
    t_summary = t_summary.merge(
        videos.groupby("topic_cluster").agg(median_views_per_day=("views_per_day", "median"),
                                            median_like_rate_pct=("like_rate_pct", "median"),
                                            shorts_share=("video_format", lambda s: (s == "Shorts").mean())),
        on="topic_cluster")
    corr = pd.concat([analysis.correlations(df).assign(video_format="All")] +
                     [analysis.correlations(g).assign(video_format=f) for f, g in df.groupby("video_format")
                      if len(g) > 2], ignore_index=True)
    label_template = t_summary[["topic_cluster", "auto_label", "top_terms", "representative_titles"]].assign(
        fingerprint=t_meta["fingerprint"], manual_label="", review_note="")
    stability = pd.DataFrame([{"model": "topics", "video_format": "All", "k": t_meta["k"], **t_meta["stability"]}] +
                             [{"model": "performance", "video_format": f, "k": m["k"], **m["stability"]}
                              for f, m in p_meta.items() if m["status"] == "fit"])

    files = {
        "videos.csv": videos, "topic_summary.csv": t_summary, "topic_k_evaluation.csv": t_metrics,
        "topic_performance_matrix.csv": matrix, "topic_performance_summary.csv": topic_perf,
        "highest_reach_by_topic.csv": highest,
        "performance_k_evaluation.csv": p_metrics, "performance_profiles.csv": p_prof,
        "performance_pca_variance.csv": p_var, "performance_pca_loadings.csv": p_load,
        "feature_correlations.csv": corr, "outlier_flags.csv": outliers, "stability.csv": stability,
        "topic_labels_template.csv": label_template[["fingerprint", "topic_cluster", "auto_label", "manual_label",
                                                     "review_note", "top_terms", "representative_titles"]],
    }

    comparison = None
    if config.baseline.enabled:
        base = baseline.run(raw, config, embed_fn)
        comparison = baseline.compare(videos, base, config.resolve(config.baseline.reference_assignments_path))
        files["baseline_assignments.csv"] = base
        files["baseline_comparison.csv"] = comparison
        for row in comparison.itertuples():
            log(f"baseline: {row.comparison}: ARI {row.adjusted_rand_index:.3f} (n={row.matched_videos})")

    for name, table in files.items():
        _conform(name, table).to_csv(out / name, index=False)

    plots.k_evaluation(t_metrics, "cosine_silhouette", t_meta["k"], "Topic model: choosing k",
                       figures / "topic_k_evaluation.png")
    for fmt in p_prof["video_format"].unique() if len(p_prof) else []:
        tag = fmt.lower().replace("-", "_")
        plots.k_evaluation(p_metrics[p_metrics["video_format"] == fmt], "silhouette", p_meta[fmt]["k"],
                           f"{fmt} performance model: choosing k", figures / f"performance_k_evaluation_{tag}.png")
        plots.performance_profile(p_prof[p_prof["video_format"] == fmt], fmt,
                                  figures / f"performance_profiles_{tag}.png")
        plots.topic_performance(matrix[matrix["video_format"] == fmt], fmt,
                                figures / f"topic_performance_{tag}.png")
        plots.performance_3d(videos, p_prof, fmt, figures / f"performance_3d_{tag}.png")
    plots.correlations(corr[corr["video_format"] == "All"], figures / "feature_correlations.png")
    plots.semantic_map(videos, t_summary, t_meta["semantic_viz_pca_explained_variance"],
                       figures / "semantic_map.png")
    plots.reach_by_topic(videos, figures / "reach_by_topic.png")
    plots.like_rate_by_topic(videos, figures / "like_rate_by_topic.png")
    if len(highest) and any(c.endswith("_rank1_pct") for c in highest.columns):
        plots.highest_reach_by_topic(highest, figures / "highest_reach_by_topic.png")
    if interactive.available():
        for path in interactive.write_3d(videos, figures):
            log(f"interactive: wrote {path.name}")
    else:
        log("interactive: plotly not installed; run `python -m modeling.interactive <run_dir>` "
            "in an environment that has it")

    manifest = {
        "run_name": config.run_name, "cohort": config.cohort_label,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_quality": quality, "topics": t_meta, "performance": p_meta,
        "outliers_flagged_videos": int((outliers["outlier_feature_count"] > 0).sum()),
        "config": config.to_dict(),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"wrote {len(files)} CSVs, figures, and run_manifest.json to {out}")
    problems = validate.check(out)
    if problems:
        raise ValueError("Dashboard export validation failed: " + "; ".join(problems))
    log("validation: dashboard exports are complete and consistent")
    return manifest
