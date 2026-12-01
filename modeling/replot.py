"""Rebuild every figure of a run from its exported CSVs and manifest. No model is fitted.

    python -m modeling.replot data/processed/modeling/<run_name>

The pipeline uses this too, so figures always match the exported CSVs exactly. Needs pandas and
matplotlib (plotly optional, for the interactive 3D HTML).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import interactive, plots


def _note_for_topic_k(manifest, topic_eval):
    selection = manifest["topics"]["selection"]
    best = topic_eval["cosine_silhouette"].max()
    note = f"Selection: {selection}."
    if best < 0.2:
        note += f" All silhouette values are below 0.2 (best {best:.3f}): topics are weakly separated."
    if selection == "fixed in config":
        note += " k was chosen by stability and interpretability review (see COHORT_SUMMARY.md / README)."
    return note


def render_all(run_dir, log=print):
    run_dir = Path(run_dir)
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    read = lambda name: pd.read_csv(run_dir / name, dtype={"video_id": str})
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    videos, summary = read("videos.csv"), read("topic_summary.csv")
    t_eval, p_eval = read("topic_k_evaluation.csv"), read("performance_k_evaluation.csv")
    profiles, matrix = read("performance_profiles.csv"), read("topic_performance_matrix.csv")
    variance, corr = read("performance_pca_variance.csv"), read("feature_correlations.csv")
    highest = read("highest_reach_by_topic.csv")

    cfg = manifest.get("config", {})
    max_points = cfg.get("max_plot_points")
    model_features = cfg.get("performance", {}).get("features")
    approved = int((summary["label_source"] == "manual_review").sum())
    status = "reviewed" if approved == len(summary) else (
        "AUTOMATIC (not reviewed)" if approved == 0 else f"{approved} of {len(summary)} reviewed")
    plots.set_context(manifest["run_name"], manifest["cohort"], status)

    plots.k_evaluation(t_eval, "cosine_silhouette", manifest["topics"]["k"], "Topic model: choosing k",
                       figures / "topic_k_evaluation.png", note=_note_for_topic_k(manifest, t_eval))
    for fmt in profiles["video_format"].unique():
        tag = plots._tag(fmt)
        k = manifest["performance"][fmt]["k"]
        plots.k_evaluation(p_eval[p_eval["video_format"] == fmt], "silhouette", k,
                           f"{fmt} performance model: choosing k", figures / f"performance_k_evaluation_{tag}.png",
                           note=f"Best-silhouette k = {manifest['performance'][fmt]['best_silhouette_k']}. "
                                "The k used is set in the run configuration; COHORT_SUMMARY.md and the README explain why.")
        plots.performance_profile(profiles[profiles["video_format"] == fmt], fmt,
                                  figures / f"performance_profiles_{tag}.png", model_features=model_features)
        plots.topic_performance(matrix[matrix["video_format"] == fmt], fmt, figures / f"topic_performance_{tag}.png")
        v = variance[variance["video_format"] == fmt].sort_values("component")["explained_variance_ratio"].tolist()
        plots.performance_3d(videos, profiles, fmt, figures / f"performance_3d_{tag}.png", variance=v,
                             max_points=max_points)
    plots.correlations(corr[corr["video_format"] == "All"], figures / "feature_correlations.png")
    plots.semantic_map(videos, summary, manifest["topics"]["semantic_viz_pca_explained_variance"],
                       figures / "semantic_map.png", max_points=max_points)
    plots.reach_by_topic(videos, figures / "reach_by_topic.png")
    plots.like_rate_by_topic(videos, figures / "like_rate_by_topic.png")
    if len(highest) and any(c.endswith("_rank1_pct") for c in highest.columns):
        plots.highest_reach_by_topic(highest, figures / "highest_reach_by_topic.png")
    plots.set_context("", "", "")
    if interactive.available():
        for path in interactive.write_3d(videos, figures, variance=variance, max_points=max_points):
            log(f"interactive: wrote {path.name}")
    else:
        log("interactive: plotly not installed; run `python -m modeling.interactive <run_dir>` "
            "in an environment that has it")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild a run's figures from its exported CSVs")
    parser.add_argument("run_dir")
    args = parser.parse_args(argv)
    render_all(Path(args.run_dir))
    print(f"figures rebuilt in {Path(args.run_dir) / 'figures'}")


if __name__ == "__main__":
    main()
