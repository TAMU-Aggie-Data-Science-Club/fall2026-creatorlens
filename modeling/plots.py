"""Static PNG figures for review. The visualization team should build interactive charts
from the exported CSVs; these figures document the run.

Every figure carries a small footer naming the run, the cohort, and whether topic labels are
reviewed, so a PNG shared on its own cannot be mistaken for another cohort's results.
"""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .features import FEATURE_LABELS, FORMATS, PERFORMANCE_FEATURES  # noqa: E402

# Validated categorical order (fixed, never cycled); topics past eight fold into "Other".
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#9c9c9c"
INK, INK_2 = "#191919", "#666666"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f7a77d", "#c4501a"])
SMALL_N = 10  # below this, a percentage or box is flagged as unreliable
AXIS_QUANTILE = 0.995  # linear box-plot axes stop here when a few extreme values would squash the boxes

plt.rcParams.update({
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 11,
})

# Footer text for every figure; set by set_context() before rendering a run.
_FOOTER = ""


def set_context(run_name, cohort, label_status):
    """Set the footer for the following figures; an empty run_name clears it."""
    global _FOOTER
    _FOOTER = f"CreatorLens · run {run_name} · cohort {cohort} · topic labels: {label_status}" if run_name else ""


def _save(fig, path):
    if _FOOTER:
        # Place the footer just below everything already drawn (legends included), so it never overlaps.
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        y = bbox.y0 / fig.get_figheight() - 0.01
        fig.text(0.995, y, _FOOTER, ha="right", va="top", fontsize=7, color=INK_2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _short(text, n=28):
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def sample_for_drawing(df, max_points, by=None, seed=0):
    """Rows to draw when a run is too large to plot every point. Stratified by ``by`` (so small
    groups stay visible), deterministic, and only used for drawing; statistics use all rows."""
    if not max_points or len(df) <= max_points:
        return df
    if by is None:
        return df.sample(max_points, random_state=seed)
    share = max_points / len(df)
    parts = [g.sample(max(1, min(len(g), int(round(len(g) * share)))), random_state=seed) for _, g in df.groupby(by)]
    return pd.concat(parts)


def _wrap(text, width=24):
    """Wrap long topic labels onto lines instead of truncating, so flags like '(mixed)' stay visible."""
    return "\n".join(textwrap.wrap(str(text), width)) or str(text)


def k_evaluation(metrics, silhouette_col, chosen_k, title, path, note=None):
    """Small multiples (one axis each): silhouette, Davies-Bouldin, inertia vs k."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (col, label) in zip(axes, [(silhouette_col, "Silhouette (higher = better)"),
                                       ("davies_bouldin", "Davies-Bouldin (lower = better)"),
                                       ("inertia", "Inertia (look for a bend)")]):
        ax.plot(metrics["k"], metrics[col], color=CATEGORICAL[0], lw=2, marker="o", ms=5)
        ax.axvline(chosen_k, color=INK_2, ls="--", lw=1)
        ax.set(xlabel="k", title=label)
        ax.grid(axis="y", color="#eeeeee")
    note = "\n".join(textwrap.wrap(note, 120)) if note else ""
    fig.suptitle(f"{title} (dashed line = k used: {chosen_k})" + (f"\n{note}" if note else ""), color=INK)
    fig.tight_layout()
    _save(fig, path)


def heatmap(matrix, row_labels, col_labels, title, path, cmap, vmin, vmax, fmt, cbar_label, annotations=None):
    fig, ax = plt.subplots(figsize=(1.3 * len(col_labels) + 4.0, 0.5 * len(row_labels) + 2.0))
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), [_short(r, 70) for r in row_labels])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            # Pick the text ink from the cell's own luminance so every value stays legible.
            r, g, b, _ = im.cmap(im.norm(v))
            dark_cell = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5
            text = fmt.format(v) + (annotations[i][j] if annotations is not None else "")
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="#ffffff" if dark_cell else INK)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)


def performance_profile(profile, video_format, path, model_features=None):
    """How each performance group differs from all videos of the same format in this cohort.
    Features the model did not use (``model_features``) are shown for context and marked."""
    z = profile[[f"z_{f}" for f in PERFORMANCE_FEATURES]].to_numpy()
    rows = [f"Rank {r} · {d.split(' (')[0]} (n={n})" for r, d, n in
            zip(profile["performance_rank"], profile["description"], profile["video_count"])]
    limit = max(1.5, float(np.nanmax(np.abs(z))))
    used = model_features or PERFORMANCE_FEATURES
    cols = [FEATURE_LABELS[f] + ("" if f in used else "\n(not in model)") for f in PERFORMANCE_FEATURES]
    scope = "all videos" if video_format == "All videos" else f"all {video_format} videos"
    title = f"{video_format}: how each performance group differs from {scope} in this cohort"
    if set(used) != set(PERFORMANCE_FEATURES):
        title += "\nfeatures marked 'not in model' are shown for context only"
    heatmap(z, rows, cols, title,
            path, DIVERGING, -limit, limit, "{:+.2f}", "Group median vs. format mean\n(standard deviations)")


def topic_performance(matrix, video_format, path):
    """Percentage of each topic's videos in each performance rank; row labels carry the topic size."""
    pivot = matrix.pivot_table(index="topic_label", columns="performance_rank",
                               values="pct_within_topic", fill_value=0)
    counts = matrix.pivot_table(index="topic_label", columns="performance_rank",
                                values="video_count", fill_value=0)
    pivot = pivot.sort_values(pivot.columns[0], ascending=False)
    counts = counts.loc[pivot.index, pivot.columns]
    totals = counts.sum(axis=1).astype(int)
    notes = [[f"\n(n={int(c)})" for c in row] for row in counts.to_numpy()]
    rows = [f"{t} [{n} videos]" + (" *" if n < SMALL_N else "") for t, n in totals.items()]
    cols = [f"Rank {r}" + ("\nhighest reach" if r == 1 else "") for r in pivot.columns]
    title = f"{video_format}: share of each topic's videos in each performance rank"
    if (totals < SMALL_N).any():
        title += f"\n* fewer than {SMALL_N} videos: percentages are unreliable"
    heatmap(pivot.to_numpy(), rows, cols, title, path, SEQUENTIAL, 0, 100, "{:.0f}%", "% of topic's videos", notes)


def correlations(corr_long, path):
    m = corr_long.pivot(index="feature_a", columns="feature_b", values="spearman")
    m = m.loc[PERFORMANCE_FEATURES, PERFORMANCE_FEATURES]
    labels = [FEATURE_LABELS[f] for f in PERFORMANCE_FEATURES]
    heatmap(m.to_numpy(), labels, labels, "Spearman correlation of the six performance features (all videos)",
            path, DIVERGING, -1, 1, "{:.2f}", "Spearman rho")


def _topic_colors(summary):
    """Largest eight topics get categorical hues in fixed order; the rest are 'Other'."""
    order = summary.sort_values("video_count", ascending=False)["topic_cluster"].tolist()
    return {c: (CATEGORICAL[i] if i < len(CATEGORICAL) else OTHER) for i, c in enumerate(order)}


def semantic_map(videos, summary, variance, path, max_points=None):
    colors = _topic_colors(summary)
    labels = dict(zip(summary["topic_cluster"], summary["topic_label"]))
    formats = [f for f in FORMATS if f in set(videos["video_format"])]
    fig, axes = plt.subplots(1, len(formats), figsize=(7.5 * len(formats) + (2 if len(formats) == 1 else 0), 6.5),
                             squeeze=False, sharex=True, sharey=True)
    full_counts = videos["video_format"].value_counts()
    videos = sample_for_drawing(videos, max_points, by="topic_cluster")
    reach = videos["log_views_per_day"]
    span = max(reach.max() - reach.min(), 1e-9)
    for ax, fmt in zip(axes[0], formats):
        sub = videos[videos["video_format"] == fmt]
        sizes = 10 + 120 * (sub["log_views_per_day"] - reach.min()) / span
        ax.scatter(sub["semantic_viz_x"], sub["semantic_viz_y"], s=sizes,
                   c=sub["topic_cluster"].map(colors), alpha=0.6, edgecolors="#ffffff", linewidths=0.5)
        shown = "" if len(sub) == full_counts[fmt] else f"; {len(sub):,} shown, stratified sample"
        ax.set(title=f"{fmt} ({full_counts[fmt]:,} videos{shown})", xlabel=f"Semantic PC1 ({variance[0]:.1%} of variance)")
        ax.grid(color="#eeeeee")
    axes[0][0].set_ylabel(f"Semantic PC2 ({variance[1]:.1%} of variance)")
    seen, handles = set(), []
    for c in summary.sort_values("video_count", ascending=False)["topic_cluster"]:
        name = str(labels[c]) if colors[c] != OTHER else "Other topics"
        if name in seen:
            continue
        seen.add(name)
        handles.append(plt.Line2D([0], [0], marker="o", ls="", color=colors[c], label=name, ms=7))
    fig.legend(handles=handles, loc="lower center", ncol=min(3, len(handles)), frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Title semantics: 2D map for visualization only (keeps {sum(variance[:2]):.1%} of the "
                 "embedding variance; not used for clustering)\ncolor = topic, point size = log views per day",
                 color=INK)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    _save(fig, path)


def _metric_by_topic(videos, column, xlabel, title, path, log_scale):
    """Box plot of one per-video metric for each topic, one panel per format, with the number of
    videos behind each box. Topics are ordered by their overall median so panels share one order."""
    formats = [f for f in FORMATS if f in set(videos["video_format"])]
    order = videos.groupby("topic_label")[column].median().sort_values(ascending=False).index
    # Shared x-axis so the two formats can be compared directly.
    fig, axes = plt.subplots(1, len(formats), figsize=(8 * len(formats), 0.5 * len(order) + 2.2),
                             squeeze=False, sharey=True, sharex=True)
    small = False
    for ax, fmt in zip(axes[0], formats):
        sub = videos[videos["video_format"] == fmt]
        data = [sub.loc[sub["topic_label"] == t, column].dropna().to_numpy() for t in order]
        if log_scale:
            data = [np.clip(d, 0.1, None) for d in data]
        keep = [i for i, d in enumerate(data) if len(d)]
        ax.boxplot([data[i] for i in keep], positions=keep, orientation="horizontal", widths=0.6,
                   patch_artist=True, boxprops={"facecolor": "#cce3fd", "edgecolor": "#2370cd"},
                   medianprops={"color": INK, "lw": 1.5}, flierprops={"markersize": 2, "alpha": 0.4})
        for i, d in enumerate(data):
            flag = " *" if 0 < len(d) < SMALL_N else ""
            small = small or bool(flag)
            ax.text(1.0, i, f"n={len(d)}{flag}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=7, color=INK_2, clip_on=False)
        if log_scale:
            ax.set_xscale("log")
        ax.set(title=f"{fmt} ({len(sub)} videos)", xlabel=xlabel)
        ax.grid(axis="x", color="#eeeeee")
    clip_note = ""
    if not log_scale:
        # A few extreme values (e.g. rates capped at 100% for glitchy rows) can squash every box.
        # Limit the axis view to the 99.5th percentile; boxes are still computed from all data.
        values = videos[column].dropna()
        limit = float(values.quantile(AXIS_QUANTILE)) if len(values) else 0
        beyond = int((values > limit).sum())
        if len(values) and values.max() > 1.5 * limit > 0:
            for ax in axes[0]:
                ax.set_xlim(left=min(0, float(values.min())), right=limit * 1.05)
            clip_note = (f"\naxis shown up to the {AXIS_QUANTILE:.1%} percentile ({limit:.1f}); "
                         f"{beyond:,} more extreme videos are off-axis (included in the boxes)")
    axes[0][0].set_yticks(range(len(order)), [_short(t, 60) for t in order])
    axes[0][0].invert_yaxis()
    fig.suptitle(title + (f"\n* fewer than {SMALL_N} videos: the box is unreliable" if small else "") + clip_note,
                 color=INK)
    fig.tight_layout()
    _save(fig, path)


def reach_by_topic(videos, path):
    """Distribution of views per day for each topic (log axis)."""
    _metric_by_topic(videos, "views_per_day", "Views per day (lifetime average; log scale)",
                     "Reach by topic", path, True)


def like_rate_by_topic(videos, path):
    """Distribution of like rate for each topic (restores the original like-rate box plot)."""
    _metric_by_topic(videos, "like_rate_pct", "Likes / views (%)", "Like rate by topic", path, False)


def highest_reach_by_topic(highest, path):
    """Share of each topic's videos in performance rank 1, Shorts vs. long-form (grouped bars).
    Built from highest_reach_by_topic.csv; each bar is labeled with its percentage and topic size."""
    formats = [f for f in FORMATS if f"{_tag(f)}_rank1_pct" in highest and highest[f"{_tag(f)}_rank1_pct"].notna().any()]
    data = highest.sort_values(f"{_tag(formats[0])}_rank1_pct", ascending=False, na_position="last")
    x = np.arange(len(data))
    width = 0.8 / len(formats)
    fig, ax = plt.subplots(figsize=(max(10, 1.35 * len(data) + 2), 5.8))
    small = False
    for i, fmt in enumerate(formats):
        values = data[f"{_tag(fmt)}_rank1_pct"].to_numpy(dtype=float)
        totals = data[f"{_tag(fmt)}_total"].to_numpy(dtype=float)
        bars = ax.bar(x + (i - (len(formats) - 1) / 2) * width, np.nan_to_num(values), width * 0.92,
                      color=CATEGORICAL[i], label=fmt)
        labels = []
        for v, n in zip(values, totals):
            if np.isnan(v) or np.isnan(n):
                labels.append("")
                continue
            flag = "*" if n < SMALL_N else ""
            small = small or bool(flag)
            labels.append(f"{v:.0f}%\nn={int(n)}{flag}")
        ax.bar_label(bars, labels=labels, fontsize=7, color=INK_2, padding=2)
    ax.set_xticks(x, [_wrap(t, 15) for t in data["topic_label"]], fontsize=8)
    ax.set(ylim=(0, 110), ylabel="% of topic's videos in rank 1 (highest reach)")
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("Highest-reach videos by topic and format (n = topic's videos in that format)"
                 + (f"\n* fewer than {SMALL_N} videos: percentage is unreliable" if small else ""))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, path)


def _tag(video_format):
    return video_format.lower().replace("-", "_").replace(" ", "_")


# Ordinal ramp for performance rank: rank 1 darkest; lightest step still clears contrast on white.
RANK_COLORS = ["#0f4a96", "#2370cd", "#519ced", "#84b9f3", "#b6d5f8", "#cce3fd"]


def performance_3d(videos, profiles, video_format, path, variance=None, max_points=None):
    """Static 3D view of the fitted performance model for one format.

    Uses the stored perf_pc1..3 coordinates (the PCA the model was fit on; nothing is refit).
    Group centers are the per-group means in that space, which is what K-means converged to.
    ``variance`` (three explained-variance ratios) labels the axes when given.
    """
    full = videos[(videos["video_format"] == video_format) & videos["performance_rank"].notna()]
    sub = sample_for_drawing(full, max_points, by="performance_rank")
    prof = profiles[profiles["video_format"] == video_format]
    fig = plt.figure(figsize=(9, 7.8))
    ax = fig.add_subplot(111, projection="3d")
    for rank in sorted(sub["performance_rank"].unique()):
        group = sub[sub["performance_rank"] == rank]
        n_full = int((full["performance_rank"] == rank).sum())
        color = RANK_COLORS[min(int(rank) - 1, len(RANK_COLORS) - 1)]
        desc = prof.loc[prof["performance_rank"] == rank, "description"]
        name = desc.iloc[0].split(" (")[0] if len(desc) else ""
        ax.scatter(group["perf_pc1"], group["perf_pc2"], group["perf_pc3"], s=14, alpha=0.7,
                   color=color, edgecolors="none", label=f"Rank {int(rank)} · {name} (n={n_full:,})")
        c = full.loc[full["performance_rank"] == rank, ["perf_pc1", "perf_pc2", "perf_pc3"]].mean()
        ax.scatter(*c, marker="X", s=160, color=color, edgecolors=INK, linewidths=1)
    names = [f"perf PC{i + 1}" + (f" ({variance[i]:.0%})" if variance is not None else "") for i in range(3)]
    ax.set(xlabel=names[0], ylabel=names[1], zlabel=names[2])
    kept = f"; axes keep {sum(variance):.0%} of the variance" if variance is not None else ""
    shown = "" if len(sub) == len(full) else f"; {len(sub):,} of {len(full):,} videos drawn (stratified sample)"
    ax.set_title(f"{video_format}: performance groups in the model's PCA space\n"
                 f"(X = group center{kept}; axis meaning in performance_pca_loadings.csv{shown})")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    _save(fig, path)
