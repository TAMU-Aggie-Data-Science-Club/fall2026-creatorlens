"""Assemble a self-contained visualization handoff folder (and .zip) from a finished run.

    python -m modeling.build_handoff data/processed/modeling/tech_kaggle_2025

Creates data/processed/modeling/handoff/<run_name>/ with:
  VISUALIZATION_HANDOFF.md, DATA_DICTIONARY.md, MANIFEST.md   documentation
  COHORT_SUMMARY.md   this run's counts, chosen k, scores, label status, flags, age check
  quality/    pre-modeling audit files, when `python -m modeling.cohort_audit` was run
  csv/        dashboard CSVs (+ topic_label_review.csv if built)
  figures/    static PNGs and interactive HTML
  starter/    starter_charts.py + requirements.txt (pandas + plotly only)
  review/     topic_label_review.md (if built)
  run_manifest.json
Raw inputs, embedding caches, model-internal files, and anything that looks like a secret are excluded;
the build fails if a secret-like string is found. Needs only the standard library.
"""

import argparse
import hashlib
import re
import shutil
from pathlib import Path

from . import schema

MODELING_DIR = Path(__file__).resolve().parent
HANDOFF_CSVS = [n for n in schema.EXPORTS]  # every documented export (all dashboard-relevant)
SECRET_PATTERNS = [
    re.compile(r"postgres(ql)?://\S+:\S+@", re.I),
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"(DATABASE_URL|YOUTUBE_API_KEY|SUPABASE_[A-Z_]*KEY)\s*=\s*['\"]?[^\s'\"<]{8,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def scan_for_secrets(folder: Path) -> list:
    hits = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".md", ".json", ".py", ".txt", ".html"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    hits.append(f"{path.relative_to(folder)}: matches {pattern.pattern[:30]}...")
    return hits


def _rows(path: Path) -> str:
    import csv

    with path.open(newline="", encoding="utf-8") as stream:
        return f"{max(sum(1 for _ in csv.reader(stream)) - 1, 0)} rows"


QUALITY_FILES = ["data_quality_report.md", "exclusions.csv", "channel_coverage.csv", "feature_checks.csv"]


def cohort_summary(run_dir: Path) -> str:
    """Run-specific facts for the package: counts, chosen k, scores, label status, flags, and an
    age check per performance rank. Built only from the run's own exports."""
    import json

    import pandas as pd

    run_dir = Path(run_dir)
    m = json.loads((run_dir / "run_manifest.json").read_text())
    cfg, q, topics, perf = m["config"], m["data_quality"], m["topics"], m["performance"]
    videos = pd.read_csv(run_dir / "videos.csv")
    tk = pd.read_csv(run_dir / "topic_k_evaluation.csv")
    pk = pd.read_csv(run_dir / "performance_k_evaluation.csv")
    stab = pd.read_csv(run_dir / "stability.csv")
    review_path = run_dir / "topic_label_review.csv"
    review = pd.read_csv(review_path) if review_path.exists() else None
    summary = pd.read_csv(run_dir / "topic_summary.csv")
    approved = int((summary["label_source"] == "manual_review").sum())
    chosen = tk[tk["selected"]].iloc[0]
    t_stab = stab[stab["model"] == "topics"].iloc[0]
    inp, filt = cfg["input"], cfg["filters"]
    source = (f"`{inp['path']}`, cohort `{inp.get('cohort_name')}`, snapshot date {inp.get('snapshot_date')}"
              if inp["kind"] == "supabase_export" else f"`{inp['path']}`")
    fmts = videos["video_format"].value_counts()
    lines = [
        f"# Cohort summary: `{m['run_name']}`", "",
        "Everything in this file comes from this package's own CSVs. The worked examples in "
        "`VISUALIZATION_HANDOFF.md` come from the finalized tech Kaggle 2025 run; use the numbers here for this cohort.", "",
        f"- **Cohort:** `{m['cohort']}`. **Source:** {source}.",
        (f"- **Published:** {filt.get('published_start') or 'any'} to {filt.get('published_end') or 'any'}."
         if filt.get("published_start") or filt.get("published_end") or filt.get("min_age_days") is None else
         f"- **Age window (anchored on each video's own observation date):** {filt.get('min_age_days')} to "
         f"{filt.get('max_age_days')} days old when observed."),
        f"- **Modeled videos:** {len(videos):,} ("
        + (f"{fmts.get('Shorts', 0):,} Shorts, {fmts.get('Long-form', 0):,} long-form" if filt.get("split_formats", True)
           else "single format `All videos`; no Shorts/long-form split") + ") "
        f"from {videos['channel_id'].nunique()} channels. {q['input_rows'] - q['clean_rows']:,} loaded rows were excluded "
        "by the publication-date window and data cleaning (counts by reason in `run_manifest.json`; the full path from "
        "registered videos is in `quality/exclusions.csv` when present).",
        (f"- **\"Shorts\" means under {filt['shorts_max_seconds']:.0f} seconds,** not YouTube's official Shorts label."
         if filt.get("split_formats", True) else
         "- **No format split:** duration is missing for most videos, so performance groups cover all videos together. "
         "Do not compare them with Shorts or long-form groups from other cohorts."),
        *([f"- **Performance model features:** {', '.join(cfg['performance']['features'])}. Comment features are "
           "reported separately (`csv/comment_quality_by_topic.csv`) because disabled comments may be stored as zero."]
          if cfg.get("performance", {}).get("features") else []),
        *([f"- **Channel filter:** `{inp['channel_filter_path']}` (reviewed classification of every registered channel). "
           f"{q.get('dropped_channel_filter', 0):,} snapshot-selected videos from excluded channels were left out; the "
           "source data and cohort membership are unchanged."] if inp.get("channel_filter_path") else []),
        "",
        "## Topics", "",
        f"- **k = {topics['k']}** ({topics['selection']}). Cosine silhouette at this k is {chosen['cosine_silhouette']:.3f}, "
        f"which is weak separation. Topics overlap and are not cleanly separated categories.",
        f"- **Stability:** {t_stab['seed_ari_mean']:.2f} agreement across random restarts, "
        f"{t_stab['subsample_ari_mean']:.2f} across subsamples."
        + (" **Topic assignments are unstable:** re-running would move many videos between neighboring topics. "
           "Treat topics as exploratory groupings." if t_stab["seed_ari_mean"] < 0.6 else ""),
        *(["- **Why this k:** fixed in the run configuration after review (stability, cluster sizes, and "
           "interpretability), not chosen by silhouette alone; see the README's results section for this run."]
          if topics["selection"] == "fixed in config" else []),
        f"- **Labels:** {approved} of {topics['k']} approved. "
        + ("All labels shown are reviewed." if approved == topics["k"] else
           "**The rest are automatic labels awaiting review; do not present them as final.** Proposed labels are in "
           "`csv/topic_label_review.csv`."), ""]
    if review is not None:
        lines += ["| # | Videos | Current label | Proposed label | Status | Flags |", "|---|---:|---|---|---|---|"]
        current = dict(zip(summary["topic_cluster"], summary["topic_label"]))
        for r in review.itertuples():
            flags = "" if pd.isna(r.flags) else str(r.flags).replace(";", ", ")
            rec = "" if pd.isna(r.recommended_label) else r.recommended_label
            lines.append(f"| {r.topic_cluster} | {r.video_count} | {current[r.topic_cluster]} | {rec} | {r.review_status} | {flags} |")
        lines.append("")
    genre_path = run_dir / "genre_summary.csv"
    if genre_path.exists() and "genre_category" in summary:
        gs = pd.read_csv(genre_path)
        lines += ["## Genre categories", "",
                  "Topics are semantic clusters of titles, not genres. After review, topics that clearly match one subject "
                  "genre are mapped to it (`genre_category`, with `genre_confidence`). Topics grouped mainly by language, by "
                  "title format, or mixing several subjects are shown as **`Mixed / Unclassified`**: a display bucket for "
                  "videos without one reviewed genre, **not a genre of its own**. Use `genre_category_type` to tell them apart.", "",
                  "| Genre category | Topics | Videos | Share | Confidence | Median views/day | Median like rate |",
                  "|---|---:|---:|---:|---|---:|---:|"]
        lines += [f"| {r.genre_category} | {r.topic_count} | {r.video_count:,} | {r.share_of_videos:.0%} | {r.genre_confidence} | "
                  f"{r.median_views_per_day:,.0f} | {r.median_like_rate_pct:.1f}% |" for r in gs.itertuples()]
        by_type = summary.groupby("genre_category_type")["video_count"].agg(["size", "sum"])
        lines += ["", "Topics by grouping type: " + "; ".join(f"{t} {int(r['size'])} topics / {int(r['sum']):,} videos"
                                                          for t, r in by_type.iterrows()) + ".", ""]
    sources = inp.get("snapshot_sources") or []
    if any(str(s).startswith("kaggle:") for s in sources) or not filt.get("split_formats", True):
        has_duration = videos["duration_sec"].notna().mean() if "duration_sec" in videos else 0.0
        lines += ["## Limitations", "",
                  *([f"- **Snapshot data:** a single third-party snapshot ({', '.join(f'`{s}`' for s in sources)}, observed "
                     f"{inp.get('snapshot_date')}), not CreatorLens's own collection. Counts are as of that date; the "
                     "source's license is not verified (see DATA.md)."] if sources else []),
                  f"- **Duration is almost absent:** only {has_duration:.1%} of modeled videos have a duration, so "
                  "duration is not a model feature and videos cannot be split into Shorts and long-form.",
                  "- **No Shorts / long-form split:** performance groups mix both formats. A `#shorts` title tag is a "
                  "topic signal only, not a format label.",
                  "- **Not directly comparable** with the 2026 technology and science/math cohorts: different collection "
                  "source and date, different channel selection, a different feature set, and no format split. Compare "
                  "patterns within each cohort, not raw values or ranks across cohorts.",
                  "- **Multilingual titles:** some topics are grouped by language rather than subject (see flags); the "
                  "title-embedding model is English-centred.", ""]
    lines += ["## Performance groups", ""]
    for fmt, meta in perf.items():
        if meta["status"] != "fit":
            lines.append(f"- **{fmt}:** not modeled ({meta['status']}: {meta.get('reason', '')}).")
            continue
        row = pk[(pk["video_format"] == fmt) & (pk["k"] == meta["k"])].iloc[0]
        s = stab[(stab["model"] == "performance") & (stab["video_format"] == fmt)].iloc[0]
        lines.append(f"- **{fmt}:** {meta['videos']:,} videos, k = {meta['k']} (best-silhouette k = "
                     f"{meta['best_silhouette_k']}). Silhouette {row['silhouette']:.3f}, Davies-Bouldin "
                     f"{row['davies_bouldin']:.3f}. PCA keeps {meta['pca_total_explained_variance']:.0%} of the "
                     f"variance. Stability: seeds {s['seed_ari_mean']:.2f}, subsamples {s['subsample_ari_mean']:.2f} "
                     f"(minimum {s['subsample_ari_min']:.2f}).")
    age = (videos.dropna(subset=["performance_rank"]).groupby(["video_format", "performance_rank"])
           .agg(videos=("video_id", "size"), median_vpd=("views_per_day", "median"),
                median_age=("age_days", "median"), young=("age_days", lambda a: (a < 30).mean()),
                description=("performance_description", "first")).reset_index())
    lines += ["", "### Age check: do ranks just reflect video age?", "",
              "`views_per_day` is lifetime average reach, so newer and older videos are not directly comparable. "
              "If median age differs a lot between ranks, part of the ranking is an age effect.", "",
              "| Format | Rank | Videos | Median views/day | Median age (days) | Under 30 days old | Description |",
              "|---|---:|---:|---:|---:|---:|---|"]
    lines += [f"| {r.video_format} | {int(r.performance_rank)} | {r.videos} | {r.median_vpd:,.0f} | {r.median_age:,.0f} | "
              f"{r.young:.0%} | {r.description.split(' (')[0]} |" for r in age.itertuples()]
    lines += ["", "## Files specific to this cohort", "",
              "- `csv/topic_label_review.csv`, `review/topic_label_review.md`: label proposals and flags.",
              "- `quality/` (Supabase runs): `data_quality_report.md`, `exclusions.csv` (every exclusion step), "
              "`channel_coverage.csv` (why each registered channel is or isn't modeled), and `feature_checks.csv`.", ""]
    return "\n".join(lines)


def build(run_dir: Path, out_root: Path = None) -> Path:
    run_dir = Path(run_dir)
    out_root = Path(out_root) if out_root else run_dir.parent / "handoff"
    dest = out_root / run_dir.name
    if dest.exists():
        shutil.rmtree(dest)
    for sub in ["csv", "figures", "starter", "review"]:
        (dest / sub).mkdir(parents=True)
    quality = [f for f in QUALITY_FILES if (run_dir / f).exists()]
    if quality:
        (dest / "quality").mkdir()
        for f in quality:
            shutil.copy2(run_dir / f, dest / "quality" / f)

    missing = []
    for name in HANDOFF_CSVS:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, dest / "csv" / name)
        elif name not in {"baseline_comparison.csv", "topic_label_review.csv"} | schema.OPTIONAL_EXPORTS:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"{run_dir} is missing exports {missing}; run the pipeline first")
    for fig in sorted((run_dir / "figures").glob("*")):
        if fig.suffix in {".png", ".html"}:
            shutil.copy2(fig, dest / "figures" / fig.name)
    if (run_dir / "topic_label_review.md").exists():
        shutil.copy2(run_dir / "topic_label_review.md", dest / "review" / "topic_label_review.md")
    shutil.copy2(run_dir / "run_manifest.json", dest / "run_manifest.json")
    for doc in ["VISUALIZATION_HANDOFF.md", "DATA_DICTIONARY.md"]:
        shutil.copy2(MODELING_DIR / doc, dest / doc)
    (dest / "COHORT_SUMMARY.md").write_text(cohort_summary(run_dir), encoding="utf-8")
    for f in ["starter_charts.py", "requirements.txt"]:
        shutil.copy2(MODELING_DIR / "viz_starter" / f, dest / "starter" / f)

    hits = scan_for_secrets(dest)
    if hits:
        shutil.rmtree(dest)
        raise RuntimeError("Secret-like content found; handoff not created: " + "; ".join(hits))

    lines = [f"# Handoff manifest: `{run_dir.name}`", "",
             "Start with `VISUALIZATION_HANDOFF.md` (how to use every chart), then `COHORT_SUMMARY.md` (this cohort's results and caveats). Every file in this folder:", "",
             "| File | Size / rows | SHA-256 (first 12) |", "|---|---|---|"]
    for path in sorted(p for p in dest.rglob("*") if p.is_file()):
        rel = path.relative_to(dest).as_posix()
        size = _rows(path) if path.suffix == ".csv" else f"{path.stat().st_size / 1024:.0f} KB"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        lines.append(f"| `{rel}` | {size} | `{digest}` |")
    lines += ["", "Not included: raw source data, embedding caches, model-internal files "
              "(baseline assignments, outlier detail, label template), credentials.", ""]
    (dest / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.make_archive(str(dest), "zip", root_dir=dest.parent, base_dir=dest.name)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Assemble the visualization handoff folder for a run")
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="Parent folder for the handoff (default: <run_dir>/../handoff)")
    args = parser.parse_args(argv)
    dest = build(Path(args.run_dir), args.out)
    print(f"handoff folder: {dest}\nzip: {dest}.zip")


if __name__ == "__main__":
    main()
