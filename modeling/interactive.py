"""Interactive Plotly 3D view of the fitted performance clusters, built only from videos.csv.

Needs only pandas and plotly (no modeling dependencies), so it can be run separately:

    python -m modeling.interactive data/processed/modeling/<run_name>

Writes figures/performance_3d_<format>.html. The HTML loads plotly.js from its CDN,
so viewing it needs an internet connection.
"""

import argparse
from pathlib import Path

import pandas as pd

HOVER = ["title", "channel_name", "cohort", "video_format", "topic_label", "topic_quality_flag", "genre_category",
         "performance_cluster",
         "performance_rank", "performance_description", "views_per_day", "like_rate_pct"]
RANK_COLORS = ["#0f4a96", "#2370cd", "#519ced", "#84b9f3", "#b6d5f8", "#cce3fd"]


def available() -> bool:
    try:
        import plotly  # noqa: F401
    except ImportError:
        return False
    return True


FORMATS = ["Shorts", "Long-form", "All videos"]


def _sample(df, max_points, seed=0):
    """Stratified by performance rank, deterministic; drawing only (keeps the HTML small)."""
    if not max_points or len(df) <= max_points:
        return df
    share = max_points / len(df)
    return pd.concat(g.sample(max(1, min(len(g), int(round(len(g) * share)))), random_state=seed)
                     for _, g in df.groupby("performance_rank"))


def write_3d(videos: pd.DataFrame, out_dir: Path, variance: pd.DataFrame = None, max_points=None) -> list:
    """One HTML file per fitted format. Returns the written paths.

    ``variance`` (performance_pca_variance.csv) adds explained variance to the axis titles.
    ``max_points`` draws a stratified sample of at most that many videos per format.
    """
    import plotly.express as px

    written = []
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort = str(videos["cohort"].iloc[0]) if "cohort" in videos and len(videos) else ""
    labels_state = ""
    if "topic_label_source" in videos:
        labels_state = ("reviewed topic labels" if (videos["topic_label_source"] == "manual_review").all()
                        else "AUTOMATIC topic labels (not reviewed)")
    for fmt in FORMATS:
        full = videos[(videos["video_format"] == fmt) & videos["performance_rank"].notna()]
        if full.empty:
            continue
        sub = _sample(full, max_points).copy()
        sub["rank_label"] = ("Rank " + sub["performance_rank"].astype(int).astype(str) + " · "
                             + sub["performance_description"].str.split(" \\(").str[0])
        order = sorted(sub["rank_label"].unique())
        axis = {f"perf_pc{i}": f"perf PC{i}" for i in (1, 2, 3)}
        if variance is not None:
            v = variance[variance["video_format"] == fmt].set_index("component")["explained_variance_ratio"]
            axis = {c: f"{name} ({v[c]:.0%} of variance)" for c, name in axis.items() if c in v}
        fig = px.scatter_3d(
            sub, x="perf_pc1", y="perf_pc2", z="perf_pc3", color="rank_label",
            category_orders={"rank_label": order},
            color_discrete_sequence=RANK_COLORS[: len(order)],
            hover_data={c: True for c in HOVER if c in sub}, opacity=0.75,
            title=(f"{fmt}: performance groups in the model's PCA space ({len(full):,} videos"
                   + (f"; {len(sub):,} drawn, stratified sample)" if len(sub) < len(full) else ")")
                   + f"<br><sup>cohort {cohort} · {labels_state} · axis meaning in performance_pca_loadings.csv</sup>"),
            labels={**axis, "rank_label": "Performance group"},
        )
        fig.update_traces(marker={"size": 3})
        path = out_dir / f"performance_3d_{fmt.lower().replace('-', '_').replace(' ', '_')}.html"
        fig.write_html(path, include_plotlyjs="cdn")
        written.append(path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write interactive 3D performance-cluster HTML")
    parser.add_argument("run_dir", help="A modeling output folder containing videos.csv")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    videos = pd.read_csv(run_dir / "videos.csv", dtype={"video_id": str})
    variance_path = run_dir / "performance_pca_variance.csv"
    variance = pd.read_csv(variance_path) if variance_path.exists() else None
    manifest = run_dir / "run_manifest.json"
    max_points = None
    if manifest.exists():
        import json
        max_points = json.loads(manifest.read_text()).get("config", {}).get("max_plot_points")
    for path in write_3d(videos, run_dir / "figures", variance=variance, max_points=max_points):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
