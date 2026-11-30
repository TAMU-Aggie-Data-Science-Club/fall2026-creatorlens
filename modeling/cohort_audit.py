"""Pre-modeling data-quality audit for a Supabase-export cohort (pandas only).

    python -m modeling.cohort_audit --config modeling/configs/science_math_supabase_2026_11.json

Writes into the run folder:
- exclusions.csv        every step from registered videos to modeled videos, with counts and reasons;
- channel_coverage.csv  per registered channel: videos at each step and why it is not modeled (if not);
- data_quality_report.md a readable summary, including feature checks and the Shorts caveat.
"""

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config
from .dataset import apply_channel_filter, clean, load_supabase_export, read_channel_filter
from .features import add_features

API_PREFIX = "youtube_api"


def _read(folder, name):
    return pd.read_csv(Path(folder) / f"{name}.csv", dtype=str)


def audit(config):
    spec, filt = config.input, config.filters
    if spec.kind != "supabase_export":
        raise ValueError("cohort_audit works on supabase_export inputs")
    folder = config.resolve(spec.path)
    cohorts, members, channels = _read(folder, "cohorts"), _read(folder, "cohort_channels"), _read(folder, "channels")
    cohort_ids = cohorts.loc[cohorts["cohort_name"] == spec.cohort_name, "cohort_id"]
    member_ids = set(members.loc[members["cohort_id"].isin(cohort_ids), "channel_id"])
    videos = _read(folder, "videos")
    videos = videos[videos["channel_id"].isin(member_ids)]
    snaps = _read(folder, "video_snapshots")
    snaps = snaps[snaps["video_id"].isin(set(videos["video_id"]))]

    allowed = snaps if not spec.snapshot_sources else snaps[snaps["source"].isin(spec.snapshot_sources)]
    on_date = set(allowed.loc[allowed["collection_date"] == spec.snapshot_date, "video_id"]) if spec.snapshot_date \
        else set(allowed["video_id"])
    api_ids = set(snaps.loc[snaps["source"].str.startswith(API_PREFIX), "video_id"])
    no_api = set(videos["video_id"]) - api_ids
    api_not_on_date = (api_ids & set(videos["video_id"])) - on_date
    non_api_sources = (snaps[snaps["video_id"].isin(no_api)].groupby("video_id")["source"]
                       .agg(lambda s: "+".join(sorted(set(s)))).value_counts())

    raw = load_supabase_export(folder, spec.cohort_name, spec.snapshot_sources, spec.as_of_date, spec.snapshot_date)
    loaded = raw
    filter_table, filtered_out = None, raw.iloc[0:0]
    if spec.channel_filter_path:
        filter_table = read_channel_filter(config.resolve(spec.channel_filter_path))
        raw, filtered_out = apply_channel_filter(raw, filter_table)
    modeled, quality = clean(raw, filt.published_start, filt.published_end)
    modeled = add_features(modeled, filt.shorts_max_seconds)

    steps = [("registered", "videos table rows for the cohort's channels", len(videos))]
    for src, n in non_api_sources.items():
        steps.append(("excluded", f"no November API snapshot; only observed in {src}", -int(n)))
    if api_not_on_date:
        steps.append(("excluded", f"API-tracked but no snapshot on {spec.snapshot_date} (unavailable or removed)",
                      -len(api_not_on_date)))
    steps.append(("selected", f"one snapshot per video on {spec.snapshot_date}", len(loaded)))
    if filter_table is not None:
        cats = filter_table.set_index("channel_id").get("category")
        by_cat = (filtered_out["channel_id"].map(cats).fillna("excluded channel").value_counts()
                  if cats is not None else pd.Series({"excluded channel": len(filtered_out)}))
        for cat, n in by_cat.items():
            steps.append(("excluded", f"channel filter: {cat}", -int(n)))
        steps.append(("kept", "videos from channels marked include", len(raw)))
    for key, n in quality.items():
        if key.startswith("dropped_") and n:
            steps.append(("excluded", key.removeprefix("dropped_").replace("_", " "), -int(n)))
    steps.append(("modeled", "videos used by both models", len(modeled)))
    exclusions = pd.DataFrame(steps, columns=["stage", "reason", "videos"])

    def per_channel(ids):
        return videos[videos["video_id"].isin(ids)].groupby("channel_id").size()
    cov = pd.DataFrame({"channel_id": sorted(member_ids)})
    cov = cov.merge(channels[["channel_id", "channel_name"]], on="channel_id", how="left")
    cov["registered_videos"] = cov["channel_id"].map(videos.groupby("channel_id").size()).fillna(0).astype(int)
    cov["with_snapshot_on_date"] = cov["channel_id"].map(per_channel(on_date)).fillna(0).astype(int)
    window = loaded.copy()
    window["_pub"] = pd.to_datetime(window["published_at"], utc=True, format="mixed")
    if filt.published_start:
        window = window[window["_pub"] >= pd.Timestamp(filt.published_start, tz="UTC")]
    if filt.published_end:
        window = window[window["_pub"] < pd.Timestamp(filt.published_end, tz="UTC") + pd.Timedelta(days=1)]
    cov["in_publication_window"] = cov["channel_id"].map(window.groupby("channel_id").size()).fillna(0).astype(int)
    cov["modeled_videos"] = cov["channel_id"].map(modeled.groupby("channel_id").size()).fillna(0).astype(int)
    cov["modeled_shorts"] = cov["channel_id"].map(
        modeled[modeled["video_format"] == "Shorts"].groupby("channel_id").size()).fillna(0).astype(int)

    if filter_table is not None:
        info = filter_table.set_index("channel_id")
        for col in ["decision", "category", "reason"]:
            if col in info:
                cov[f"channel_filter_{col}"] = cov["channel_id"].map(info[col])

    def reason(r):
        if r.modeled_videos:
            return ""
        if not r.registered_videos:
            return "no videos in the database"
        if getattr(r, "channel_filter_decision", "include") == "exclude":
            return f"excluded by channel filter ({getattr(r, 'channel_filter_category', 'reviewed')})"
        if not r.with_snapshot_on_date:
            return f"no snapshot on {spec.snapshot_date}"
        if not r.in_publication_window:
            return "no videos published inside the analysis window"
        return "all remaining videos failed cleaning (e.g. hidden counts, zero views)"
    cov["not_modeled_reason"] = cov.apply(reason, axis=1)

    checks = feature_checks(modeled)
    return exclusions, cov, checks, quality, modeled


def feature_checks(df):
    rows = []
    for fmt, g in [("All", df), *df.groupby("video_format")]:
        dur = g["duration_sec"]
        rows.append({
            "video_format": fmt, "videos": len(g), "channels": g["channel_id"].nunique(),
            "zero_comment_share": (g["comment_count"] == 0).mean(),
            "zero_like_share": (g["like_count"] == 0).mean(),
            "median_age_days": g["age_days"].median(),
            "age_under_30d_share": (g["age_days"] < 30).mean(),
            "duration_le_60s_share": (dur <= 60).mean(),
            "median_duration_sec": dur.median(),
            # Spearman = Pearson on ranks (computed this way so the audit needs only pandas).
            "spearman_age_vs_views_per_day": (g["age_days"].rank().corr(g["views_per_day"].rank())
                                              if len(g) >= 3 else float("nan")),
        })
    return pd.DataFrame(rows)


def report_markdown(config, exclusions, cov, checks, quality):
    spec, filt = config.input, config.filters
    lost = cov[cov["not_modeled_reason"] != ""]
    shorts = checks[checks["video_format"] == "Shorts"]
    lines = [
        f"# Data-quality report: `{config.run_name}`", "",
        f"- **Cohort:** `{spec.cohort_name}`, from the offline export `{spec.path}` (the live database is not used).",
        f"- **Snapshot selection:** sources {spec.snapshot_sources}, collection date **{spec.snapshot_date}** only, so "
        "every video is observed on the same day.",
        f"- **Publication window:** {filt.published_start} to {filt.published_end}. That is a two-year window like the "
        "original research, ending 7 days before observation so first-week spikes are excluded.",
        (f"- **Channel filter:** `{spec.channel_filter_path}`, a reviewed classification of every registered channel. "
         "Channels marked `exclude` are left out; the source data and cohort membership are unchanged."
         if spec.channel_filter_path else "- **Channel filter:** none (full cohort)."),
        "",
        "## From registered videos to modeled videos", "",
        "| Stage | Reason | Videos |", "|---|---|---:|"]
    lines += [f"| {r.stage} | {r.reason} | {r.videos:+,}" if r.videos < 0 else f"| {r.stage} | {r.reason} | {r.videos:,} |"
              for r in exclusions.itertuples()]
    lines = [l if l.endswith("|") else l + " |" for l in lines]
    lines += ["", "## Channels", "",
              f"{len(cov)} channels are registered in the cohort. {int((cov['modeled_videos'] > 0).sum())} have at least one "
              f"modeled video; {len(lost)} do not:", ""]
    if len(lost):
        lines += ["| Channel | Registered videos | Snapshot on date | In window | Reason |", "|---|---:|---:|---:|---|"]
        lines += [f"| {r.channel_name} | {r.registered_videos} | {r.with_snapshot_on_date} | {r.in_publication_window} | "
                  f"{r.not_modeled_reason} |" for r in lost.itertuples()]
    lines += ["", "## Feature checks", "",
              "| Format | Videos | Channels | Zero comments | Zero likes | Median age (days) | Under 30 days old | "
              "<= 60 s | Median length (s) | Age vs. views/day (Spearman) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r.video_format} | {r.videos:,} | {r.channels} | {r.zero_comment_share:.0%} | {r.zero_like_share:.0%} | "
              f"{r.median_age_days:,.0f} | {r.age_under_30d_share:.0%} | {r.duration_le_60s_share:.0%} | "
              f"{r.median_duration_sec:,.0f} | {r.spearman_age_vs_views_per_day:+.2f} |" for r in checks.itertuples()]
    lines += ["", "## Notes", "",
              f"- **\"Shorts\" here means duration under {filt.shorts_max_seconds:.0f} seconds. It is NOT YouTube's official "
              "Shorts classification:** the API does not expose that flag. "
              + (f"Only {shorts['duration_le_60s_share'].iloc[0]:.0%} of these videos are 60 s or shorter "
                 f"(median {shorts['median_duration_sec'].iloc[0]:.0f} s), so many are short regular uploads."
                 if len(shorts) else "This cohort has no videos under the threshold."),
              "- **Zero comments are real values,** not missing data. They are kept as zeros, which makes "
              "`log_comments` and `comment_rate` skewed toward zero.",
              "- **Hidden counts.** Videos with hidden likes or comments cannot have rates computed, so they are "
              "excluded and counted above.",
              "- **Age.** `views_per_day` is lifetime average reach, so it depends strongly on video age (see the "
              "Spearman column). Performance ranks partly reflect age; check `COHORT_SUMMARY.md` for the median age per "
              "rank before interpreting them.", ""]
    return "\n".join(lines)


def run(config):
    exclusions, cov, checks, quality, modeled = audit(config)
    out = config.run_dir
    out.mkdir(parents=True, exist_ok=True)
    exclusions.to_csv(out / "exclusions.csv", index=False)
    cov.to_csv(out / "channel_coverage.csv", index=False)
    checks.to_csv(out / "feature_checks.csv", index=False)
    (out / "data_quality_report.md").write_text(report_markdown(config, exclusions, cov, checks, quality), encoding="utf-8")
    return exclusions, cov, checks


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit a Supabase-export cohort before modeling")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    exclusions, cov, checks = run(config)
    print(exclusions.to_string(index=False))
    print(f"\nchannels: {len(cov)} registered, {int((cov['modeled_videos'] > 0).sum())} modeled")
    print(f"wrote exclusions.csv, channel_coverage.csv, feature_checks.csv, data_quality_report.md to {config.run_dir}")


if __name__ == "__main__":
    main()
