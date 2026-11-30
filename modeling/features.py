"""The six numerical performance features from the original research, plus video format."""

import numpy as np
import pandas as pd

PERFORMANCE_FEATURES = [
    "log_views", "log_likes", "log_comments", "like_rate", "comment_rate", "log_views_per_day",
]
FEATURE_LABELS = {
    "log_views": "views", "log_likes": "likes", "log_comments": "comments",
    "like_rate": "like rate", "comment_rate": "comment rate", "log_views_per_day": "views per day",
}
SHORTS, LONG_FORM = "Shorts", "Long-form"


def add_features(df: pd.DataFrame, shorts_max_seconds: float = 180.0) -> pd.DataFrame:
    df = df.copy()
    # Video age at observation, at least one day so same-day uploads are not inflated.
    df["age_days"] = ((df["observed_at"] - df["published_at"]).dt.total_seconds() / 86400).clip(lower=1)
    df["views_per_day"] = df["view_count"] / df["age_days"]
    df["log_views"] = np.log1p(df["view_count"])
    df["log_likes"] = np.log1p(df["like_count"])
    df["log_comments"] = np.log1p(df["comment_count"])
    # Rates are capped at 1 so glitchy rows (likes > views) cannot form their own cluster.
    df["like_rate"] = (df["like_count"] / df["view_count"]).clip(upper=1)
    df["comment_rate"] = (df["comment_count"] / df["view_count"]).clip(upper=1)
    df["log_views_per_day"] = np.log1p(df["views_per_day"])
    df["video_format"] = np.where(df["duration_sec"] < shorts_max_seconds, SHORTS, LONG_FORM)
    return df
