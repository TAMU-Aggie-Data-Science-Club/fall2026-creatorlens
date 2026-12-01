"""CreatorLens visualization starter: interactive Plotly charts from the exported CSVs.

Needs only pandas and plotly. It does not import or run any modeling code, so no
scikit-learn, sentence-transformers, or database credentials are required.

    python starter_charts.py --data ../csv --out ../my_charts      # inside the handoff folder
    python modeling/viz_starter/starter_charts.py --data data/processed/modeling/tech_kaggle_2025 --out /tmp/charts

Each chart is a function that takes DataFrames and returns a plotly Figure, so you can
reuse them directly in Streamlit:  st.plotly_chart(fig_semantic_map(tables["videos.csv"]))
"""

import argparse
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Same color conventions as the static review figures.
TOPIC_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#9c9c9c"
RANK_COLORS = ["#0f4a96", "#2370cd", "#519ced", "#84b9f3", "#b6d5f8", "#cce3fd"]
SEQUENTIAL = [[0, "#ffffff"], [0.25, "#cce3fd"], [0.5, "#6aabf1"], [0.75, "#2370cd"], [1, "#0e3d7e"]]
DIVERGING = [[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f7a77d"], [1, "#c4501a"]]
FEATURES = ["log_views", "log_likes", "log_comments", "like_rate", "comment_rate", "log_views_per_day"]
FEATURE_NAMES = ["views", "likes", "comments", "like rate", "comment rate", "views per day"]

CSV_FILES = ["videos.csv", "topic_summary.csv", "topic_performance_matrix.csv", "topic_performance_summary.csv",
             "highest_reach_by_topic.csv", "performance_profiles.csv", "performance_pca_loadings.csv",
             "topic_k_evaluation.csv", "performance_k_evaluation.csv", "performance_pca_variance.csv"]


def load(data_dir) -> dict:
    """Read the exported CSVs that the charts below use."""
    data_dir = Path(data_dir)
    return {name: pd.read_csv(data_dir / name, dtype={"video_id": str}) for name in CSV_FILES}


FORMAT_ORDER = ["Shorts", "Long-form", "All videos"]
FORMAT_COLUMNS = {"Shorts": "shorts_rank1_pct", "Long-form": "long_form_rank1_pct", "All videos": "all_videos_rank1_pct"}
# Browsers struggle with very large scatter plots; draw at most this many points (stratified sample).
MAX_POINTS = 20000


def formats(videos):
    return [f for f in FORMAT_ORDER if f in set(videos["video_format"])]


def sample_points(df, max_points=MAX_POINTS, by=None, seed=0):
    """Stratified, deterministic sample for drawing only (all statistics still use every row)."""
    if not max_points or len(df) <= max_points:
        return df
    if by is None:
        return df.sample(max_points, random_state=seed)
    share = max_points / len(df)
    return pd.concat(g.sample(max(1, min(len(g), int(round(len(g) * share)))), random_state=seed)
                     for _, g in df.groupby(by))


def topic_color_map(videos) -> dict:
    """Largest eight topics get fixed colors (in size order); any others share gray."""
    order = videos["topic_label"].value_counts().index
    return {t: (TOPIC_COLORS[i] if i < len(TOPIC_COLORS) else OTHER_COLOR) for i, t in enumerate(order)}


def _hover(df, fields):
    """Hover fields that exist in this export (older exports may lack optional columns)."""
    return {k: v for k, v in fields.items() if k in df.columns}


def _axis_labels(variance, video_format):
    names = {f"perf_pc{i}": f"perf PC{i}" for i in (1, 2, 3)}
    if variance is None:
        return names
    v = variance[variance["video_format"] == video_format].set_index("component")["explained_variance_ratio"]
    return {c: f"{n} ({v[c]:.0%} of variance)" if c in v else n for c, n in names.items()}


def _rank_label(df):
    return ("Rank " + df["performance_rank"].astype(int).astype(str) + " · "
            + df["performance_description"].str.split(" \\(").str[0])


# 1. 3D performance clusters ------------------------------------------------------------------
def fig_performance_3d(videos, video_format, variance=None, max_points=MAX_POINTS):
    """3D performance groups. ``variance`` (performance_pca_variance.csv) adds explained variance to the axes.
    Large formats are drawn from a stratified sample of ``max_points`` videos."""
    full = videos[(videos["video_format"] == video_format) & videos["performance_rank"].notna()]
    sub = sample_points(full, max_points, by="performance_rank").copy()
    sub["performance_group"] = _rank_label(sub)
    order = sorted(sub["performance_group"].unique())
    fig = px.scatter_3d(
        sub, x="perf_pc1", y="perf_pc2", z="perf_pc3", color="performance_group",
        category_orders={"performance_group": order}, color_discrete_sequence=RANK_COLORS,
        hover_name="title",
        hover_data=_hover(sub, {"channel_name": True, "cohort": True, "topic_label": True,
                                "topic_quality_flag": True, "genre_category": True, "performance_cluster": True,
                                "views_per_day": ":,.0f", "like_rate_pct": ":.2f", "performance_group": False,
                                "perf_pc1": False, "perf_pc2": False, "perf_pc3": False}),
        opacity=0.75, title=f"{video_format}: performance groups ({len(full):,} videos"
                             + (f"; {len(sub):,} drawn)" if len(sub) < len(full) else ")"),
        labels={**_axis_labels(variance, video_format), "performance_group": "Performance group"})
    fig.update_traces(marker={"size": 3})
    return fig


# 2. Semantic map ----------------------------------------------------------------------------------
def fig_semantic_map(videos, video_format=None, max_points=MAX_POINTS):
    sub = videos if video_format is None else videos[videos["video_format"] == video_format]
    total = len(sub)
    sub = sample_points(sub, max_points, by="topic_label")
    colors = topic_color_map(videos)
    # Topics beyond the largest eight share one gray legend entry; hover still names the real topic.
    sub = sub.assign(topic_group=sub["topic_label"].where(sub["topic_label"].map(colors) != OTHER_COLOR,
                                                          "Other topics"))
    group_colors = {**{t: c for t, c in colors.items() if c != OTHER_COLOR}, "Other topics": OTHER_COLOR}
    fig = px.scatter(
        sub, x="semantic_viz_x", y="semantic_viz_y", color="topic_group", size="log_views_per_day",
        size_max=14, color_discrete_map=group_colors, hover_name="title",
        category_orders={"topic_group": list(group_colors)},
        hover_data=_hover(sub, {"topic_label": True, "topic_quality_flag": True, "genre_category": True, "channel_name": True,
                                "video_format": True, "views_per_day": ":,.0f", "performance_rank": True,
                                "semantic_viz_x": False, "semantic_viz_y": False,
                                "log_views_per_day": False, "topic_group": False}),
        facet_col=None if video_format else "video_format", opacity=0.7,
        title="What videos are about (closer = more similar titles); size = reach"
              + (f" — {len(sub):,} of {total:,} videos drawn" if len(sub) < total else ""),
        labels={"semantic_viz_x": "semantic map x", "semantic_viz_y": "semantic map y",
                "topic_group": "Topic", "topic_label": "Topic"})
    return fig


# 3. Topic x performance heatmap ----------------------------------------------------------------
def fig_topic_performance_heatmap(matrix, video_format):
    sub = matrix[matrix["video_format"] == video_format]
    pct = sub.pivot_table(index="topic_label", columns="performance_rank", values="pct_within_topic", fill_value=0)
    counts = sub.pivot_table(index="topic_label", columns="performance_rank", values="video_count", fill_value=0)
    pct = pct.sort_values(pct.columns[0], ascending=False)
    counts = counts.loc[pct.index, pct.columns]
    text = [[f"{p:.0f}%<br>n={int(c)}" for p, c in zip(pr, cr)] for pr, cr in zip(pct.values, counts.values)]
    fig = go.Figure(go.Heatmap(
        z=pct.values, x=[f"Rank {int(r)}" for r in pct.columns], y=list(pct.index), zmin=0, zmax=100,
        colorscale=SEQUENTIAL, text=text, texttemplate="%{text}", colorbar={"title": "% of topic"},
        hovertemplate="%{y}<br>%{x}: %{z:.1f}% of the topic's videos<extra></extra>"))
    fig.update_layout(title=f"{video_format}: where each topic's videos land (rank 1 = highest reach)",
                      yaxis={"autorange": "reversed"})
    return fig


# 4. Performance-group profiles -------------------------------------------------------------------
def fig_profile_heatmap(profiles, video_format):
    sub = profiles[profiles["video_format"] == video_format].sort_values("performance_rank")
    z = sub[[f"z_{f}" for f in FEATURES]].values
    rows = [f"Rank {r} · {d.split(' (')[0]} (n={n})"
            for r, d, n in zip(sub["performance_rank"], sub["description"], sub["video_count"])]
    limit = max(1.5, float(abs(z).max()))
    fig = go.Figure(go.Heatmap(
        z=z, x=FEATURE_NAMES, y=rows, zmin=-limit, zmax=limit, colorscale=DIVERGING,
        text=[[f"{v:+.2f}" for v in row] for row in z], texttemplate="%{text}",
        colorbar={"title": "vs. average<br>(std. dev.)"},
        hovertemplate="%{y}<br>%{x}: %{z:+.2f} standard deviations from the format average<extra></extra>"))
    fig.update_layout(title=f"{video_format}: how each performance group differs from average",
                      yaxis={"autorange": "reversed"})
    return fig


# 5. Distributions (reach and like rate) ----------------------------------------------------------
def fig_distribution(videos, column="views_per_day", log_x=True):
    order = videos.groupby("topic_label")[column].median().sort_values(ascending=False).index.tolist()
    names = {"views_per_day": "Views per day", "like_rate_pct": "Like rate (% of views)"}
    fig = px.box(videos, x=column, y="topic_label", color="video_format", orientation="h", log_x=log_x,
                 category_orders={"topic_label": order, "video_format": FORMAT_ORDER},
                 color_discrete_sequence=TOPIC_COLORS[:2], hover_name="title",
                 points="outliers" if len(videos) <= MAX_POINTS else False,
                 labels={column: names.get(column, column), "topic_label": "Topic", "video_format": "Format"},
                 title=f"{names.get(column, column)} by topic and format")
    return fig


# 6. Highest-reach comparison -----------------------------------------------------------------------
def fig_highest_reach(highest):
    cols = {f: c for f, c in FORMAT_COLUMNS.items() if c in highest and highest[c].notna().any()}
    long = highest.melt(id_vars="topic_label", value_vars=list(cols.values()),
                        var_name="format_col", value_name="rank1_pct").dropna()
    long["video_format"] = long["format_col"].map({v: k for k, v in cols.items()})
    order = highest.sort_values(next(iter(cols.values())), ascending=False)["topic_label"].tolist()
    fig = px.bar(long, x="topic_label", y="rank1_pct", color="video_format", barmode="group",
                 category_orders={"topic_label": order, "video_format": FORMAT_ORDER},
                 color_discrete_sequence=TOPIC_COLORS[:2], text_auto=".0f",
                 labels={"rank1_pct": "% of topic's videos in rank 1", "topic_label": "Topic",
                         "video_format": "Format"},
                 title="Which topics most often reach the highest-reach group")
    fig.update_yaxes(range=[0, 100])
    return fig


# 7. Model evaluation ---------------------------------------------------------------------------------
def fig_k_evaluation(evaluation, silhouette_column, title):
    """Silhouette, Davies-Bouldin, and inertia vs k as three small panels; selected k is marked."""
    metrics = [silhouette_column, "davies_bouldin", "inertia"]
    id_vars = ["k", "selected"] + (["video_format"] if "video_format" in evaluation else [])
    long = evaluation.melt(id_vars=id_vars, value_vars=metrics, var_name="metric", value_name="value")
    fig = px.line(long, x="k", y="value", facet_col="metric", markers=True,
                  color="video_format" if "video_format" in evaluation else None,
                  color_discrete_sequence=TOPIC_COLORS[:2], title=title)
    fig.update_yaxes(matches=None, showticklabels=True)
    chosen = evaluation.loc[evaluation["selected"].astype(str) == "True", "k"].unique()
    for k in chosen:
        fig.add_vline(x=int(k), line_dash="dash", line_color="#666666")
    return fig


def all_figures(tables) -> dict:
    videos = tables["videos.csv"]
    figs = {"semantic_map": fig_semantic_map(videos),
            "reach_by_topic": fig_distribution(videos, "views_per_day", log_x=True),
            "like_rate_by_topic": fig_distribution(videos, "like_rate_pct", log_x=False),
            "highest_reach_by_topic": fig_highest_reach(tables["highest_reach_by_topic.csv"]),
            "topic_k_evaluation": fig_k_evaluation(tables["topic_k_evaluation.csv"], "cosine_silhouette",
                                                   "Topic model: choosing the number of topics"),
            "performance_k_evaluation": fig_k_evaluation(tables["performance_k_evaluation.csv"], "silhouette",
                                                         "Performance model: choosing the number of groups")}
    modeled = set(tables["performance_profiles.csv"]["video_format"])
    for fmt in formats(videos):
        if fmt not in modeled:
            continue
        tag = fmt.lower().replace("-", "_").replace(" ", "_")
        figs[f"performance_3d_{tag}"] = fig_performance_3d(videos, fmt, tables.get("performance_pca_variance.csv"))
        figs[f"topic_performance_{tag}"] = fig_topic_performance_heatmap(tables["topic_performance_matrix.csv"], fmt)
        figs[f"performance_profiles_{tag}"] = fig_profile_heatmap(tables["performance_profiles.csv"], fmt)
    return figs


def main(argv=None):
    default = Path(__file__).resolve().parent.parent / "csv"
    parser = argparse.ArgumentParser(description="Write interactive CreatorLens charts from exported CSVs")
    parser.add_argument("--data", default=str(default), help=f"Folder with the CSVs (default: {default})")
    parser.add_argument("--out", default="charts", help="Folder for the HTML files (default: ./charts)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in all_figures(load(args.data)).items():
        fig.write_html(out / f"{name}.html", include_plotlyjs="cdn")
        print(f"wrote {out / name}.html")


if __name__ == "__main__":
    main()
