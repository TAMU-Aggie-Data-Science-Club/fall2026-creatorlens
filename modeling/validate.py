"""Check that a run's dashboard exports are complete and internally consistent.

    python -m modeling.validate data/processed/modeling/<run_name>

Needs only pandas. Exits with status 1 and lists every problem if any check fails.
Columns are checked against modeling/schema.py (exact names and order).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import schema

# Columns an interactive 3D performance scatterplot needs (with hover details).
SCATTER_3D_COLUMNS = ["video_id", "title", "cohort", "video_format", "performance_cluster",
                      "performance_rank", "performance_description", "views_per_day",
                      "perf_pc1", "perf_pc2", "perf_pc3"]
# Produced only when the baseline comparison is enabled, or only by newer runs.
OPTIONAL = {"baseline_comparison.csv"} | schema.OPTIONAL_EXPORTS


def check(run_dir: Path) -> list:
    run_dir = Path(run_dir)
    problems, tables = [], {}
    for name in schema.PIPELINE_EXPORTS:
        path = run_dir / name
        if not path.exists():
            if name not in OPTIONAL:
                problems.append(f"{name}: missing")
            continue
        tables[name] = df = pd.read_csv(path, dtype={"video_id": str})
        expected = [c for c in schema.columns(name) if c not in schema.OPTIONAL_COLUMNS or c in df.columns]
        if list(df.columns) != expected:
            missing = [c for c in expected if c not in df.columns]
            extra = [c for c in df.columns if c not in expected]
            problems.append(f"{name}: columns differ from schema (missing {missing}, unexpected {extra})")
    if problems:
        return problems

    videos = tables["videos.csv"]
    if not videos["video_id"].is_unique:
        problems.append("videos.csv: duplicate video_id")
    if videos[["video_id", "title", "cohort", "video_format", "topic_cluster", "topic_label"]].isna().any().any():
        problems.append("videos.csv: blank identifiers, format, or topic")
    for name, (_, cols) in schema.EXPORTS.items():
        if name in tables:
            required = [c[0] for c in cols if c[3] == "no"]
            blank = [c for c in required if tables[name][c].isna().any()]
            if blank:
                problems.append(f"{name}: empty values in non-nullable columns {blank}")
    fitted = videos[videos["performance_rank"].notna()]
    if fitted[SCATTER_3D_COLUMNS].isna().any().any():
        problems.append("videos.csv: modeled videos missing 3D-plot columns")
    for fmt, group in fitted.groupby("video_format"):
        ranks = sorted(group["performance_rank"].astype(int).unique())
        if ranks != list(range(1, len(ranks) + 1)):
            problems.append(f"videos.csv: {fmt} ranks are not 1..k: {ranks}")
        if group.groupby("performance_rank")["performance_cluster"].nunique().max() != 1:
            problems.append(f"videos.csv: {fmt} rank/cluster mapping is not one-to-one")
        median = group.groupby("performance_rank")["views_per_day"].median()
        if not median.is_monotonic_decreasing:
            problems.append(f"videos.csv: {fmt} ranks are not ordered by median views per day")

    matrix = tables["topic_performance_matrix.csv"]
    sums = matrix.groupby(["video_format", "topic_cluster"])["pct_within_topic"].sum()
    if ((sums - 100).abs() > 0.5).any():
        problems.append("topic_performance_matrix.csv: percentages within a topic do not sum to 100")
    counted = matrix.groupby("video_format")["video_count"].sum()
    actual = fitted.groupby("video_format").size()
    if not counted.sort_index().equals(actual.sort_index()):
        problems.append("topic_performance_matrix.csv: counts do not match videos.csv")

    summary = tables["topic_summary.csv"]
    labels = dict(zip(summary["topic_cluster"], summary["topic_label"]))
    if (videos["topic_cluster"].map(labels) != videos["topic_label"]).any():
        problems.append("videos.csv: topic_label disagrees with topic_summary.csv")
    if "genre_category" in videos.columns:
        per_topic = videos.groupby("topic_cluster")[["genre_category", "genre_category_type", "genre_confidence"]].nunique()
        if (per_topic > 1).any().any():
            problems.append("videos.csv: a topic maps to more than one genre/type/confidence")
        unmapped = videos["genre_category"] == "Mixed / Unclassified"
        if (videos.loc[unmapped, "genre_confidence"] != "none").any() or \
                (videos.loc[unmapped, "genre_category_type"] == "clear genre").any():
            problems.append("videos.csv: Mixed / Unclassified rows must have confidence none and a non-genre type")
        gs = run_dir / "genre_summary.csv"
        if gs.exists() and int(pd.read_csv(gs)["video_count"].sum()) != len(videos):
            problems.append("genre_summary.csv: video counts do not add up to videos.csv")
    if tables["performance_profiles.csv"]["video_count"].sum() != len(fitted):
        problems.append("performance_profiles.csv: cluster sizes do not match videos.csv")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a modeling run's dashboard exports")
    parser.add_argument("run_dir")
    args = parser.parse_args(argv)
    problems = check(Path(args.run_dir))
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        sys.exit(1)
    print(f"OK: dashboard exports in {args.run_dir} are complete and consistent")


if __name__ == "__main__":
    main()
