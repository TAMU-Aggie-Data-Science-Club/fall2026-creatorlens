"""Apply reviewed topic labels to a finished run's exports WITHOUT refitting any model (pandas only).

    python -m modeling.relabel --config modeling/configs/tech_supabase_2026_11.json

Reads the run's labels file (`topics.manual_labels_path`), keeps only rows whose fingerprint matches the
run, and rewrites just the label columns (`topic_label`, `topic_label_source`, `manual_label`,
`label_source`, `topic_quality_flag`) in the run's CSVs, plus the manifest's applied-label count.
Cluster assignments, metrics, and every other column are left exactly as they were. It applies the same
rules as the pipeline: the manual label is used where one exists, otherwise the automatic label is kept,
and duplicate display labels get the cluster ID appended. Afterwards, rebuild figures with
`python -m modeling.replot` and re-run `python -m modeling.validate`.
"""

import argparse
import json

import numpy as np
import pandas as pd

from .config import load_config

LABELLED = ["topic_performance_matrix.csv", "topic_performance_summary.csv", "highest_reach_by_topic.csv"]


def relabel(config):
    run_dir = config.run_dir
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    fingerprint = manifest["topics"]["fingerprint"]
    labels_path = config.resolve(config.topics.manual_labels_path)
    if labels_path is None or not labels_path.exists():
        raise FileNotFoundError("topics.manual_labels_path is not set or the file does not exist")
    manual = pd.read_csv(labels_path, dtype={"fingerprint": str})
    manual = manual[manual["fingerprint"] == fingerprint]
    if manual.empty:
        raise ValueError(f"{labels_path.name} has no labels for this run's fingerprint {fingerprint}")

    summary = pd.read_csv(run_dir / "topic_summary.csv")
    ids = manual["topic_cluster"].astype(int)
    summary["manual_label"] = summary["topic_cluster"].map(dict(zip(ids, manual["manual_label"])))
    flags = dict(zip(ids, manual["quality_flag"])) if "quality_flag" in manual else {}
    summary["topic_quality_flag"] = summary["topic_cluster"].map(flags)
    has = summary["manual_label"].notna()
    summary["topic_label"] = summary["manual_label"].where(has, summary["auto_label"])
    summary["label_source"] = np.where(has, "manual_review", "automatic")
    dup = summary["topic_label"].duplicated(keep=False)
    summary.loc[dup, "topic_label"] = (summary.loc[dup, "topic_label"] + " ["
                                       + summary.loc[dup, "topic_cluster"].astype(str) + "]")
    summary.to_csv(run_dir / "topic_summary.csv", index=False)

    name = dict(zip(summary["topic_cluster"], summary["topic_label"]))
    source = dict(zip(summary["topic_cluster"], summary["label_source"]))
    flag = dict(zip(summary["topic_cluster"], summary["topic_quality_flag"]))
    videos = pd.read_csv(run_dir / "videos.csv", dtype={"video_id": str})
    videos["topic_label"] = videos["topic_cluster"].map(name)
    videos["topic_label_source"] = videos["topic_cluster"].map(source)
    videos["topic_quality_flag"] = videos["topic_cluster"].map(flag)
    videos.to_csv(run_dir / "videos.csv", index=False)
    for file in LABELLED:
        table = pd.read_csv(run_dir / file)
        table["topic_label"] = table["topic_cluster"].map(name)
        table.to_csv(run_dir / file, index=False)

    genres = apply_genres(run_dir, config.resolve(config.topics.genre_mapping_path), fingerprint, summary, videos)
    if genres is not None:
        manifest["topics"]["genre_mapping"] = genres
    manifest["topics"]["manual_labels_applied"] = int(has.sum())
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    return int(has.sum()), len(summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Apply reviewed topic labels to a run without refitting")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    applied, total = relabel(load_config(args.config))
    print(f"applied {applied} of {total} reviewed labels (no model refit); now run modeling.replot and modeling.validate")



UNCLASSIFIED = "Mixed / Unclassified"
CONFIDENCE_ORDER = {"none": 0, "medium": 1, "high": 2}


def apply_genres(run_dir, mapping_path, fingerprint, summary, videos):
    """Add reviewed genre columns to topic_summary.csv and videos.csv and write genre_summary.csv.
    Topics without a genre (mixed, language-, or format-dominated) become "Mixed / Unclassified",
    which is a display bucket, not a genre. Returns counts for the manifest, or None if not configured."""
    if mapping_path is None:
        return None
    if not mapping_path.exists():
        raise FileNotFoundError(f"genre mapping {mapping_path} does not exist")
    gm = pd.read_csv(mapping_path, dtype={"fingerprint": str})
    gm = gm[gm["fingerprint"] == fingerprint]
    if set(gm["topic_cluster"].astype(int)) != set(summary["topic_cluster"]):
        raise ValueError("genre mapping must list every topic of this run exactly once (matching fingerprint)")
    gm = gm.set_index(gm["topic_cluster"].astype(int))
    genre = gm["proposed_genre"].where(gm["proposed_genre"].notna() & (gm["proposed_genre"] != ""), UNCLASSIFIED)
    for table, key in [(summary, "topic_cluster"), (videos, "topic_cluster")]:
        table["genre_category"] = table[key].map(genre)
        table["genre_category_type"] = table[key].map(gm["grouping_type"])
        table["genre_confidence"] = table[key].map(gm["genre_confidence"].fillna("none"))
    summary.to_csv(run_dir / "topic_summary.csv", index=False)
    videos.to_csv(run_dir / "videos.csv", index=False)

    rows = []
    for g, part in videos.groupby("genre_category"):
        topics_ = part["topic_cluster"].nunique()
        conf = min(part["genre_confidence"].unique(), key=lambda c: CONFIDENCE_ORDER.get(c, 0))
        ranked = part["performance_rank"].dropna()
        rows.append({"genre_category": g, "genre_category_type": "unclassified" if g == UNCLASSIFIED else "clear genre",
                     "genre_confidence": conf, "topic_count": topics_, "video_count": len(part),
                     "share_of_videos": len(part) / len(videos), "median_views_per_day": part["views_per_day"].median(),
                     "median_like_rate_pct": part["like_rate_pct"].median(),
                     "rank1_share": (ranked == 1).mean() if len(ranked) else float("nan")})
    out = pd.DataFrame(rows).sort_values(["genre_category_type", "video_count"], ascending=[True, False])
    out.to_csv(run_dir / "genre_summary.csv", index=False)
    return {"genres": int((out["genre_category"] != UNCLASSIFIED).sum()),
            "videos_mapped": int(out.loc[out["genre_category"] != UNCLASSIFIED, "video_count"].sum()),
            "videos_unclassified": int(out.loc[out["genre_category"] == UNCLASSIFIED, "video_count"].sum())}


if __name__ == "__main__":
    main()
