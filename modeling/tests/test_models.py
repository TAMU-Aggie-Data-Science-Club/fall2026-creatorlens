"""Offline checks for features, topic and performance models, and diagnostics."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from modeling import analysis, dataset, features, performance, topics
from modeling.tests.fixtures import COLUMN_MAP, fake_embed, make_videos


def prepared(**kwargs):
    df, _ = dataset.clean(make_videos(**kwargs).rename(columns=COLUMN_MAP)[dataset.SCHEMA])
    return features.add_features(df)


class FeatureTests(unittest.TestCase):
    def test_rates_capped_age_floor_and_format_split(self):
        df = make_videos(n_per_topic=4).rename(columns=COLUMN_MAP)[dataset.SCHEMA]
        df.loc[0, ["like_count", "view_count"]] = [500, 100]
        df.loc[1, "published_at"] = "2025-11-20T13:00:00Z"  # observed the same day
        clean, report = dataset.clean(df)
        out = features.add_features(clean, shorts_max_seconds=180)
        self.assertEqual(report["flagged_likes_exceed_views"], 1)
        self.assertLessEqual(out["like_rate"].max(), 1.0)
        self.assertGreaterEqual(out["age_days"].min(), 1.0)
        self.assertEqual(set(out.loc[out["duration_sec"] < 180, "video_format"]), {"Shorts"})
        self.assertFalse(out[features.PERFORMANCE_FEATURES].isna().any().any())


class PerformanceTests(unittest.TestCase):
    def test_ranks_follow_median_views_per_day_and_profiles_describe_features(self):
        df = prepared(n_per_topic=40)
        assigned, pca, X = performance.fit(df, k=3, n_components=3, random_state=0)
        self.assertEqual(sorted(assigned["performance_rank"].unique()), [1, 2, 3])
        medians = df.merge(assigned, on="video_id").groupby("performance_rank")["views_per_day"].median()
        self.assertTrue(medians.is_monotonic_decreasing)
        prof = performance.profiles(df, assigned)
        self.assertEqual(prof["video_count"].sum(), len(df))
        self.assertIn("reach", prof.loc[0, "description"])
        self.assertTrue({f"z_{f}" for f in features.PERFORMANCE_FEATURES} <= set(prof.columns))
        self.assertGreater(prof.loc[0, "z_log_views_per_day"], prof.iloc[-1]["z_log_views_per_day"])
        loads = performance.loadings(pca)
        self.assertEqual(len(loads), 6)

    def test_k_sweep_skips_infeasible_k(self):
        df = prepared(n_per_topic=2, shorts=False)
        X, _ = performance.project(df, 3, 0)
        metrics = performance.evaluate_k(X, [2, 3, 50], 0)
        self.assertEqual(metrics["k"].tolist(), [2, 3])
        self.assertTrue({"silhouette", "davies_bouldin", "inertia", "min_cluster_size"} <= set(metrics.columns))


class TopicTests(unittest.TestCase):
    def setUp(self):
        self.df = prepared(n_per_topic=20)
        self.X = fake_embed(self.df["title"].tolist())

    def test_auto_k_recovers_planted_topics_and_respects_size_floor(self):
        metrics = topics.evaluate_k(self.X, [2, 3, 4, 5], 0)
        k, reason = topics.choose_k(metrics, "auto", min_cluster_size=5)
        self.assertEqual(k, 3)
        self.assertIn("auto", reason)
        self.assertEqual(topics.choose_k(metrics, 4, 5)[0], 4)
        k_floor, _ = topics.choose_k(metrics, "auto", min_cluster_size=1000)
        self.assertIn(k_floor, metrics["k"].tolist())

    def test_descriptions_and_manual_labels_only_apply_to_matching_fingerprint(self):
        labels, centers = topics.fit(self.X, 3, 0)
        summary = topics.describe(self.df, self.X, labels, centers, n_titles=3, n_terms=5)
        self.assertEqual(summary["video_count"].sum(), len(self.df))
        self.assertTrue(summary["auto_label"].str.len().gt(0).all())
        fp = topics.fingerprint(self.df["video_id"], "m", 3, 0)
        self.assertNotEqual(fp, topics.fingerprint(self.df["video_id"], "m", 4, 0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            pd.DataFrame({"fingerprint": [fp, "stale"], "topic_cluster": [0, 1],
                          "manual_label": ["Reviewed topic", "Old label"], "quality_flag": ["mixed", "mixed"],
                          "review_note": ["", ""]}).to_csv(path, index=False)
            out, applied = topics.apply_manual_labels(summary, path, fp)
        self.assertEqual(out.loc[0, "topic_quality_flag"], "mixed")
        self.assertTrue(pd.isna(out.loc[1, "topic_quality_flag"]))  # stale fingerprint: not applied
        self.assertEqual(out.loc[0, "auto_label"], summary.loc[0, "auto_label"])  # automatic label preserved
        self.assertEqual(applied, 1)
        self.assertEqual(out.loc[0, "topic_label"], "Reviewed topic")
        self.assertEqual(out.loc[0, "label_source"], "manual_review")
        self.assertEqual(out.loc[1, "label_source"], "automatic")
        self.assertEqual(out.loc[1, "topic_label"], out.loc[1, "auto_label"])

    def test_semantic_projection_is_two_dimensional(self):
        coords, variance = topics.semantic_projection(self.X, 0)
        self.assertEqual(coords.shape, (len(self.X), 2))
        self.assertEqual(len(variance), 2)


class DiagnosticsTests(unittest.TestCase):
    def test_outliers_flagged_and_stability_bounded(self):
        df = prepared(n_per_topic=20)
        df.loc[df.index[0], "comment_rate"] = 0.9
        flags = analysis.outlier_flags(df)
        self.assertTrue(flags.loc[0, "outlier_comment_rate"])
        self.assertEqual(len(flags), len(df))
        corr = analysis.correlations(df)
        self.assertEqual(len(corr), 36)
        X = fake_embed(df["title"].tolist())
        result = analysis.subsample_stability(X, 3, 3, 0.8, 0)
        self.assertGreater(result["subsample_ari_mean"], 0.9)
        self.assertTrue(np.isfinite(analysis.seed_stability(X, 3, [0, 1])["seed_ari_mean"]))


if __name__ == "__main__":
    unittest.main()
