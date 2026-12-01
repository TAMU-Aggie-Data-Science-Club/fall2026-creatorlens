"""Build the topic-label review sheet for a run (pandas only).

    python -m modeling.label_review data/processed/modeling/tech_kaggle_2025 \
        --proposals modeling/review/tech_kaggle_2025_label_proposals.csv

Writes topic_label_review.csv and topic_label_review.md into the run folder. Proposed labels are
NOT applied to the exports: once approved, copy them into modeling/configs/labels/<run_name>.csv
(columns fingerprint, topic_cluster, manual_label, review_note) and re-run the pipeline.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from . import schema

# Frequent function words in the non-English languages seen in YouTube tech titles.
NON_ENGLISH_WORDS = {
    "para", "com", "uma", "como", "você", "não", "ng", "sa", "ang", "mga", "ko", "ini", "kamu", "yang",
    "dan", "dengan", "pada", "kaise", "kare", "hai", "nahi", "kya", "aur", "mein", "el", "los", "las",
    "que", "con", "por", "und", "der", "die", "das", "mit", "ein", "eine", "nicht", "für",
}
MULTILINGUAL_THRESHOLD = 0.3
CHANNEL_DOMINANCE_THRESHOLD = 0.3


def looks_non_english(title: str) -> bool:
    """Heuristic: a letter outside basic Latin, or a common non-English function word."""
    title = str(title)
    if any(ord(ch) > 127 and unicodedata.category(ch).startswith("L") for ch in title):
        return True
    words = set(re.findall(r"[a-zà-ÿ]+", title.lower()))
    return len(words & NON_ENGLISH_WORDS) >= 1


def build(run_dir: Path, proposals_path=None):
    run_dir = Path(run_dir)
    summary = pd.read_csv(run_dir / "topic_summary.csv")
    videos = pd.read_csv(run_dir / "videos.csv", dtype={"video_id": str})
    fingerprint = json.loads((run_dir / "run_manifest.json").read_text())["topics"]["fingerprint"]
    warnings = []

    proposals = pd.DataFrame(columns=["fingerprint", "topic_cluster", "recommended_label", "flags", "rationale"])
    if proposals_path and Path(proposals_path).exists():
        proposals = pd.read_csv(proposals_path, dtype={"fingerprint": str})
        stale = proposals[proposals["fingerprint"] != fingerprint]
        if len(stale):
            warnings.append(f"{len(stale)} proposals were written for a different topic model "
                            f"({sorted(stale['fingerprint'].unique())}) and are ignored; this run is {fingerprint}")
        proposals = proposals[proposals["fingerprint"] == fingerprint]

    share = (videos.assign(_ne=videos["title"].map(looks_non_english))
             .groupby("topic_cluster")["_ne"].mean().rename("likely_non_english_share"))
    review = (summary.merge(share, on="topic_cluster", how="left")
              .merge(proposals.drop(columns="fingerprint"), on="topic_cluster", how="left"))
    review["fingerprint"] = fingerprint

    titles = review["representative_titles"].fillna("").str.split(r" \|\| ")
    for i in range(5):
        review[f"representative_title_{i + 1}"] = titles.map(lambda t, i=i: t[i] if i < len(t) and t[i] else pd.NA)

    def flags(row):
        found = [f for f in str(row["flags"]).split(";") if f and f != "nan"]
        if row["likely_non_english_share"] >= MULTILINGUAL_THRESHOLD and "multilingual" not in found:
            found.append("multilingual")
        if row["top_channel_share"] >= CHANNEL_DOMINANCE_THRESHOLD and "channel_dominated" not in found:
            found.append("channel_dominated")
        if row["mean_silhouette"] < 0 and "low_coherence" not in found:
            found.append("low_coherence")
        return ";".join(found) if found else pd.NA

    review["flags"] = review.apply(flags, axis=1)
    review["review_status"] = "no_proposal"
    review.loc[review["recommended_label"].notna(), "review_status"] = "awaiting_approval"
    review.loc[review["label_source"] == "manual_review", "review_status"] = "approved"
    review = review[schema.columns("topic_label_review.csv")].sort_values("topic_cluster")

    review.to_csv(run_dir / "topic_label_review.csv", index=False)
    (run_dir / "topic_label_review.md").write_text(markdown(review, fingerprint, warnings), encoding="utf-8")
    return review, warnings


def markdown(review, fingerprint, warnings):
    approved = int((review["review_status"] == "approved").sum())
    if approved == len(review):
        status = [f"Topic model fingerprint `{fingerprint}`. **All {approved} labels are approved** and applied",
                  "through `modeling/configs/labels/<run_name>.csv`. The table shows the proposal next to the",
                  "automatic label for traceability; the exports use the approved labels (`topic_label`)."]
    else:
        status = [f"Topic model fingerprint `{fingerprint}`. **{approved} of {len(review)} labels approved.**",
                  "Recommended labels are proposals only; the exports keep the automatic labels for the rest.",
                  "To approve, copy the agreed labels to `modeling/configs/labels/<run_name>.csv`",
                  "(columns `fingerprint, topic_cluster, manual_label, quality_flag, review_note`) and re-run the pipeline."]
    lines = ["# Topic label review", "", *status, "",
        "Flags:",
        "",
        "- `ambiguous`: titles cover several unrelated subjects.",
        "- `multilingual`: at least 30% of the titles look non-English.",
        "- `off_topic_content`: contains videos outside the cohort's subject.",
        "- `channel_dominated`: one channel supplies at least 30% of the topic.",
        "- `low_coherence`: negative coherence; its titles fit other topics about as well as their own (uncertain topic).",
        "",
    ]
    lines += [f"> Warning: {w}" for w in warnings]
    lines += ["| # | Videos | Automatic label | Recommended label | Status | Flags | Coherence | Non-English | Top terms |",
              "|---|---:|---|---|---|---|---:|---:|---|"]
    for r in review.itertuples():
        flags = "" if pd.isna(r.flags) else str(r.flags).replace(";", ", ")
        rec = "" if pd.isna(r.recommended_label) else r.recommended_label
        lines.append(f"| {r.topic_cluster} | {r.video_count} | {r.auto_label} | **{rec}** | {r.review_status} | {flags} | "
                     f"{r.mean_silhouette:.3f} | {r.likely_non_english_share:.0%} | {r.top_terms} |")
    lines += ["", "## Details", ""]
    for r in review.itertuples():
        rec = "" if pd.isna(r.recommended_label) else r.recommended_label
        lines += [f"### Topic {r.topic_cluster}: {rec or r.auto_label}", "",
                  f"- **Automatic label:** {r.auto_label}",
                  f"- **Videos:** {r.video_count}; top channel {r.top_channel} ({r.top_channel_share:.0%}); "
                  f"median {r.median_views_per_day:,.0f} views/day",
                  f"- **Why:** {'' if pd.isna(r.rationale) else r.rationale}",
                  "- **Representative titles:**"]
        for i in range(1, 6):
            t = getattr(r, f"representative_title_{i}")
            if not pd.isna(t):
                lines.append(f"  {i}. {t}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the topic-label review sheet for a run")
    parser.add_argument("run_dir")
    parser.add_argument("--proposals", help="CSV of proposed labels (fingerprint, topic_cluster, ...)")
    args = parser.parse_args(argv)
    review, warnings = build(Path(args.run_dir), args.proposals)
    for w in warnings:
        print(f"WARNING {w}")
    print(f"wrote topic_label_review.csv/.md ({len(review)} topics, "
          f"{int((review['review_status'] == 'awaiting_approval').sum())} awaiting approval)")


if __name__ == "__main__":
    main()
