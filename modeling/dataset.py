"""Build one validated row per video, independent of where the data came from.

Every loader returns the same schema (``SCHEMA``); the models only ever see that schema.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = [
    "video_id", "channel_id", "channel_name", "title", "published_at", "duration",
    "view_count", "like_count", "comment_count", "observed_at",
]
REQUIRED_TEXT = ["video_id", "channel_id", "title", "duration"]
COUNTS = ["view_count", "like_count", "comment_count"]
SUPABASE_TABLES = ["channels", "cohorts", "cohort_channels", "videos", "video_snapshots",
                   "channel_snapshots"]


def _utc(values: pd.Series) -> pd.Series:
    """Parse timestamps as UTC. Naive values (e.g. Kaggle scraped_at) are assumed to be UTC."""
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")


def load_video_csv(path, column_map=None) -> pd.DataFrame:
    """Load a one-row-per-video-observation CSV and rename columns to the schema."""
    df = pd.read_csv(path, dtype={"video_id": str, "channel_id": str})
    df = df.rename(columns=column_map or {})
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name} is missing schema columns {missing}; "
                         "add them to input.column_map")
    return df[SCHEMA].copy()


def load_supabase_export(folder, cohort_name, snapshot_sources=None, as_of_date=None) -> pd.DataFrame:
    """Join exported Supabase tables into one row per cohort video (its latest snapshot).

    ``snapshot_sources`` restricts which snapshot rows count (e.g. only the November API
    observations); ``as_of_date`` (YYYY-MM-DD, inclusive) ignores later collection dates.
    """
    folder = Path(folder)
    missing = [t for t in SUPABASE_TABLES[:5] if not (folder / f"{t}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"{folder} is missing exported tables: {missing}")
    read = lambda name: pd.read_csv(folder / f"{name}.csv", dtype=str)
    cohorts, members = read("cohorts"), read("cohort_channels")
    cohort_ids = cohorts.loc[cohorts["cohort_name"] == cohort_name, "cohort_id"]
    if cohort_ids.empty:
        raise ValueError(f"Cohort {cohort_name!r} is not in the export")
    channel_ids = set(members.loc[members["cohort_id"].isin(cohort_ids), "channel_id"])

    videos = read("videos")
    videos = videos[videos["channel_id"].isin(channel_ids)]
    snaps = read("video_snapshots")
    snaps = snaps[snaps["video_id"].isin(set(videos["video_id"]))]
    if snapshot_sources:
        snaps = snaps[snaps["source"].isin(snapshot_sources)]
    if as_of_date:
        snaps = snaps[snaps["collection_date"] <= as_of_date]
    snaps = snaps.assign(_order=_utc(snaps["collected_at"]))
    latest = snaps.sort_values(["video_id", "collection_date", "_order"]).groupby("video_id").tail(1)

    channels = read("channels")[["channel_id", "channel_name"]]
    out = (videos.merge(latest, on="video_id", how="inner")
           .merge(channels, on="channel_id", how="left"))
    if "source_channel_name" in out.columns:
        out["channel_name"] = out["channel_name"].fillna(out["source_channel_name"])
    out = out.rename(columns={"collected_at": "observed_at"})
    return out[SCHEMA].copy()


def load_input(config) -> pd.DataFrame:
    spec = config.input
    path = config.resolve(spec.path)
    if spec.kind == "video_csv":
        return load_video_csv(path, spec.column_map)
    return load_supabase_export(path, spec.cohort_name, spec.snapshot_sources, spec.as_of_date)


def clean(raw: pd.DataFrame, published_start=None, published_end=None):
    """Validate and clean schema rows. Returns (clean_df, quality_report).

    Nothing is dropped silently: every exclusion is counted in the report.
    """
    df = raw.copy()
    report = {"input_rows": int(len(df))}

    for col in REQUIRED_TEXT + ["channel_name"]:
        df[col] = df[col].astype("string").str.strip()
    df["channel_name"] = df["channel_name"].fillna(df["channel_id"])
    for col in COUNTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["published_at"] = _utc(df["published_at"])
    df["observed_at"] = _utc(df["observed_at"])
    df["duration_sec"] = pd.to_timedelta(df["duration"], errors="coerce").dt.total_seconds()

    def drop(mask, reason):
        nonlocal df
        report[f"dropped_{reason}"] = int(mask.sum())
        df = df[~mask]

    drop(df[REQUIRED_TEXT].isna().any(axis=1) | (df["title"] == ""), "missing_id_title_or_duration")
    drop(df["published_at"].isna() | df["observed_at"].isna(), "invalid_timestamp")

    # Keep the most recent observation of each video, preserving input row order
    # (K-means initialization depends on row order, so this keeps runs reproducible).
    before = len(df)
    keep = df.sort_values("observed_at", kind="stable").drop_duplicates("video_id", keep="last").index
    df = df.loc[keep.sort_values()]
    report["dropped_duplicate_video_id"] = int(before - len(df))

    drop(df["duration_sec"].isna() | (df["duration_sec"] <= 0), "invalid_or_zero_duration")
    drop(df["view_count"].isna(), "missing_views")
    drop(df["view_count"] <= 0, "zero_views")
    drop(df["like_count"].isna() | df["comment_count"].isna(), "hidden_likes_or_comments")
    drop((df[COUNTS] < 0).any(axis=1), "negative_counts")
    drop(df["published_at"] > df["observed_at"], "published_after_observation")
    if published_start:
        drop(df["published_at"] < pd.Timestamp(published_start, tz="UTC"), "before_published_start")
    if published_end:
        # The end date is inclusive of the whole day.
        end = pd.Timestamp(published_end, tz="UTC") + pd.Timedelta(days=1)
        drop(df["published_at"] >= end, "after_published_end")

    report["flagged_likes_exceed_views"] = int((df["like_count"] > df["view_count"]).sum())
    report["flagged_comments_exceed_views"] = int((df["comment_count"] > df["view_count"]).sum())
    for col in COUNTS:
        df[col] = df[col].astype(np.int64)
    report["clean_rows"] = int(len(df))
    report["channels"] = int(df["channel_id"].nunique())
    return df.reset_index(drop=True), report
