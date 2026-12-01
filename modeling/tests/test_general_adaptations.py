"""General-cohort adaptations: observation-anchored age window, missing durations, no format split,
model feature subsets, sampled silhouette/coherence, comment-quality export, and drawing caps.
Defaults must keep the existing tech and science/math behavior unchanged."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from modeling import config as cfg
from modeling import dataset, features, performance, topics, validate
from modeling.tests.fixtures import COLUMN_MAP, config_dict, fake_embed, make_videos

GENERAL_FEATURES = ["log_views", "log_likes", "like_rate", "log_views_per_day"]


def schema_rows(df):
    return df.rename(columns=COLUMN_MAP)[dataset.SCHEMA]


class CleaningTests(unittest.TestCase):
    def test_observation_anchored_age_window(self):
        df = schema_rows(make_videos(n_per_topic=3))
        df["observed_at"] = "2025-10-21T00:00:00Z"
        df["published_at"] = ["2025-10-18T00:00:00Z", "2025-10-01T00:00:00Z", "2022-01-01T00:00:00Z"] * 3
        clean, report = dataset.clean(df, min_age_days=7, max_age_days=730)
        self.assertEqual(len(clean), 3)
        self.assertEqual(report["dropped_younger_than_min_age"], 3)
        self.assertEqual(report["dropped_older_than_max_age"], 3)

    def test_missing_duration_kept_only_when_allowed(self):
        df = schema_rows(make_videos(n_per_topic=3))
        df.loc[:3, "duration"] = None
        strict, r1 = dataset.clean(df)
        loose, r2 = dataset.clean(df, require_duration=False)
        self.assertEqual(len(strict), len(df) - 4)
        self.assertEqual(len(loose), len(df))
        self.assertEqual(r2["duration_missing_kept"], 4)
        out = features.add_features(loose, split_formats=False)
        self.assertEqual(set(out["video_format"]), {"All videos"})

    def test_defaults_unchanged(self):
        df = schema_rows(make_videos(n_per_topic=4))
        a, ra = dataset.clean(df)
        b, rb = dataset.clean(df, None, None, None, None, True)
        self.assertTrue(a.equals(b))
        self.assertEqual(ra, rb)
        self.assertEqual(set(features.add_features(a)["video_format"]), {"Shorts", "Long-form"})

    def test_config_rejects_inconsistent_options(self):
        base = {"run_name": "x", "cohort_label": "x", "input": {"kind": "video_csv", "path": "x"}}
        with self.assertRaises(ValueError):
            cfg.from_dict({**base, "filters": {"require_duration": False}})  # needs split_formats=false
        with self.assertRaises(ValueError):
            cfg.from_dict({**base, "performance": {"features": ["log_views", "not_a_feature"]}})
        self.assertEqual(cfg.load_config(Path(__file__).resolve().parents[1] / "configs" / "general_kaggle_2025_10.json")
                         .performance.features, GENERAL_FEATURES)


class ModelTests(unittest.TestCase):
    def setUp(self):
        df, _ = dataset.clean(schema_rows(make_videos(n_per_topic=40)))
        self.df = features.add_features(df, split_formats=False)

    def test_feature_subset_fits_and_profiles_describe_all_six(self):
        a, pca, X = performance.fit(self.df, 3, 3, 0, GENERAL_FEATURES)
        self.assertEqual(X.shape[1], 3)
        loads = performance.loadings(pca, GENERAL_FEATURES)
        self.assertEqual(sorted(loads["feature"]), sorted(GENERAL_FEATURES))
        prof = performance.profiles(self.df, a, GENERAL_FEATURES)
        self.assertTrue({"z_log_comments", "z_comment_rate"} <= set(prof.columns))  # still profiled for context
        self.assertFalse(prof["description"].str.contains("comment").any())  # but never used to describe groups

    def test_sampled_silhouette_and_coherence(self):
        X = fake_embed(self.df["title"].tolist())
        full = topics.evaluate_k(X, [3], 0)
        sampled = topics.evaluate_k(X, [3], 0, sample_size=60)
        self.assertAlmostEqual(full["cosine_silhouette"].item(), sampled["cosine_silhouette"].item(), delta=0.15)
        labels, _ = topics.fit(X, 3, 0)
        coh = topics.coherence_by_topic(X, labels, 0, sample_size=30)
        self.assertEqual(sorted(coh.index), [0, 1, 2])  # every topic keeps sampled members
        self.assertTrue(coh.notna().all())


class GeneralPipelineTests(unittest.TestCase):
    def test_general_style_run_end_to_end(self):
        from modeling import pipeline

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            videos = make_videos(n_per_topic=40)
            videos.loc[::2, "duration"] = None  # most of a general cohort has no duration
            videos.to_csv(tmp / "videos.csv", index=False)
            c = config_dict(tmp / "videos.csv", tmp / "out",
                            filters={"split_formats": False, "require_duration": False, "min_age_days": 7,
                                     "max_age_days": 730},
                            performance={"k": 3, "k_candidates": [2, 3], "min_videos": 20, "features": GENERAL_FEATURES,
                                         "silhouette_sample_size": 50},
                            max_plot_points=40)
            c["topics"]["silhouette_sample_size"] = 50
            config = cfg.from_dict(c)
            manifest = pipeline.run(config, embed_fn=fake_embed, log=lambda *_: None)
            out = config.run_dir
            self.assertEqual(list(manifest["performance"]), ["All videos"])
            v = pd.read_csv(out / "videos.csv")
            self.assertEqual(set(v["video_format"]), {"All videos"})
            self.assertTrue(v["duration_sec"].isna().any())
            hr = pd.read_csv(out / "highest_reach_by_topic.csv")
            self.assertIn("all_videos_rank1_pct", hr.columns)
            cq = pd.read_csv(out / "comment_quality_by_topic.csv")
            self.assertEqual(int(cq["video_count"].sum()), len(v))
            loads = pd.read_csv(out / "performance_pca_loadings.csv")
            self.assertEqual(sorted(loads["feature"]), sorted(GENERAL_FEATURES))
            self.assertEqual(validate.check(out), [])
            self.assertTrue((out / "figures" / "performance_3d_all_videos.png").exists())
            self.assertGreater(manifest["data_quality"]["duration_missing_kept"], 0)

    def test_smoke_sample_is_fixed_and_ordered(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_videos(n_per_topic=40).to_csv(tmp / "videos.csv", index=False)
            c = config_dict(tmp / "videos.csv", tmp / "out")
            c["input"]["max_videos"] = 50
            config = cfg.from_dict(c)
            a, b = dataset.load_input(config), dataset.load_input(config)
            self.assertEqual(len(a), 50)
            self.assertTrue(a["video_id"].equals(b["video_id"]))
            self.assertTrue(a.index.is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
