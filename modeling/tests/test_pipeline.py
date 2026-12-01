"""End-to-end modeling run on synthetic cohorts, plus config and export-script checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modeling import compare_topic_k, validate
from modeling import config as cfg
from modeling import export_supabase_tables, pipeline, schema
from modeling.tests.fixtures import COLUMN_MAP, config_dict, fake_embed, make_videos

ROOT = Path(__file__).resolve().parents[2]

EXPECTED_FILES = [
    "videos.csv", "topic_summary.csv", "topic_k_evaluation.csv", "topic_performance_matrix.csv",
    "topic_performance_summary.csv", "highest_reach_by_topic.csv", "performance_k_evaluation.csv",
    "performance_profiles.csv", "performance_pca_variance.csv", "performance_pca_loadings.csv",
    "feature_correlations.csv", "outlier_flags.csv", "stability.csv", "topic_labels_template.csv",
    "run_manifest.json",
]
EXPECTED_FIGURES = [
    "semantic_map.png", "reach_by_topic.png", "like_rate_by_topic.png", "highest_reach_by_topic.png",
    "performance_3d_shorts.png", "performance_3d_long_form.png", "topic_performance_shorts.png",
    "performance_profiles_long_form.png", "feature_correlations.png", "topic_k_evaluation.png",
]


def cfg_topics():
    return dict(config_dict("x", Path("x"))["topics"])


class PipelineTests(unittest.TestCase):
    def run_synthetic(self, tmp, shorts=True, **overrides):
        tmp = Path(tmp)
        csv = tmp / "videos.csv"
        make_videos(n_per_topic=40, shorts=shorts).to_csv(csv, index=False)
        config = cfg.from_dict(config_dict(csv, tmp / "out", **overrides))
        manifest = pipeline.run(config, embed_fn=fake_embed, log=lambda *_: None)
        return config.run_dir, manifest

    def test_video_filter_keeps_only_selected_videos(self):
        with TemporaryDirectory() as tmp:
            csv = Path(tmp) / "videos.csv"
            vids = make_videos(n_per_topic=40)
            vids.to_csv(csv, index=False)
            ids = Path(tmp) / "selected.csv"
            keep = vids["video_id"].iloc[::2]
            pd.DataFrame({"video_id": keep}).to_csv(ids, index=False)
            data = config_dict(csv, Path(tmp) / "out")
            data["input"]["video_filter_path"] = str(ids)
            manifest = pipeline.run(cfg.from_dict(data), embed_fn=fake_embed, log=lambda *_: None)
            out = pd.read_csv(Path(tmp) / "out" / "synthetic" / "videos.csv", dtype={"video_id": str})
            self.assertTrue(set(out["video_id"]) <= set(keep.astype(str)))
            self.assertEqual(manifest["data_quality"]["dropped_video_filter"], len(vids) - len(keep))

    def test_video_filter_refuses_unknown_ids(self):
        from modeling import dataset
        raw = pd.DataFrame({"video_id": ["a", "b"]})
        kept, dropped = dataset.apply_video_filter(raw, {"a"})
        self.assertEqual((len(kept), len(dropped)), (1, 1))
        with self.assertRaises(ValueError):
            dataset.apply_video_filter(raw, {"a", "zzz"})

    def test_genre_mapping_applied_on_rerun(self):
        with TemporaryDirectory() as tmp:
            out, manifest = self.run_synthetic(tmp)
            fp = manifest["topics"]["fingerprint"]
            k = manifest["topics"]["k"]
            mapping = Path(tmp) / "genres.csv"
            pd.DataFrame({"fingerprint": [fp] * k, "topic_cluster": range(k),
                          "grouping_type": ["clear genre"] + ["mixed"] * (k - 1),
                          "proposed_genre": ["Science"] + [None] * (k - 1),
                          "genre_confidence": ["high"] + [None] * (k - 1)}).to_csv(mapping, index=False)
            topics_cfg = {**cfg_topics(), "genre_mapping_path": str(mapping)}
            out, manifest = self.run_synthetic(tmp, topics=topics_cfg)
            self.assertEqual(manifest["topics"]["fingerprint"], fp)
            videos = pd.read_csv(out / "videos.csv")
            self.assertEqual(set(videos["genre_category"]), {"Science", "Mixed / Unclassified"})
            self.assertTrue((out / "genre_summary.csv").exists())
            self.assertEqual(manifest["topics"]["genre_mapping"]["genres"], 1)

    def test_end_to_end_outputs(self):
        with TemporaryDirectory() as tmp:
            out, manifest = self.run_synthetic(tmp)
            for name in EXPECTED_FILES:
                self.assertTrue((out / name).exists(), name)
            videos = pd.read_csv(out / "videos.csv")
            self.assertEqual(list(videos.columns),
                             [c for c in pipeline.VIDEO_COLUMNS if c not in schema.OPTIONAL_COLUMNS])
            self.assertTrue(videos["video_id"].is_unique)
            self.assertEqual(len(videos), 120)
            self.assertEqual(manifest["topics"]["k"], 3)
            self.assertEqual(set(manifest["performance"]), {"Shorts", "Long-form"})
            matrix = pd.read_csv(out / "topic_performance_matrix.csv")
            sums = matrix.groupby(["video_format", "topic_cluster"])["pct_within_topic"].sum()
            self.assertTrue(((sums - 100).abs() < 0.1).all())
            for name in EXPECTED_FIGURES:
                self.assertTrue((out / "figures" / name).exists(), name)
            self.assertTrue(json.loads((out / "run_manifest.json").read_text())["data_quality"])
            self.assertEqual(validate.check(out), [])

    def test_highest_reach_table_matches_matrix(self):
        with TemporaryDirectory() as tmp:
            out, _ = self.run_synthetic(tmp)
            highest = pd.read_csv(out / "highest_reach_by_topic.csv")
            matrix = pd.read_csv(out / "topic_performance_matrix.csv")
            for fmt, tag in [("Shorts", "shorts"), ("Long-form", "long_form")]:
                rank1 = matrix[(matrix["video_format"] == fmt) & (matrix["performance_rank"] == 1)]
                merged = highest.merge(rank1, on="topic_cluster")
                self.assertTrue((merged[f"{tag}_rank1_count"] == merged["video_count"]).all())
                self.assertTrue(((merged[f"{tag}_rank1_pct"] - merged["pct_within_topic"]).abs() < 0.01).all())

    def test_validator_catches_broken_exports(self):
        with TemporaryDirectory() as tmp:
            out, _ = self.run_synthetic(tmp)
            videos = pd.read_csv(out / "videos.csv")
            broken = pd.concat([videos, videos.iloc[[0]]]).drop(columns=["perf_pc3"])
            broken.to_csv(out / "videos.csv", index=False)
            problems = validate.check(out)
            self.assertTrue(any("perf_pc3" in p for p in problems))
            videos.assign(performance_rank=videos["performance_rank"].replace({1: 9})).to_csv(
                out / "videos.csv", index=False)
            self.assertTrue(any("ranks are not 1..k" in p for p in validate.check(out)))

    def test_topic_k_comparison(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "videos.csv"
            make_videos(n_per_topic=40).to_csv(csv, index=False)
            config = cfg.from_dict(config_dict(csv, tmp / "out"))
            out, results, lines = compare_topic_k.compare(config, [2, 3], embed_fn=fake_embed)
            for name in ["topics_k2.csv", "topics_k3.csv", "crosswalk_k2_k3.csv", "splits_k2_k3.csv"]:
                self.assertTrue((out / name).exists(), name)
            splits = pd.read_csv(out / "splits_k2_k3.csv")
            self.assertEqual(int(splits["splits"].sum()), 1)  # one k=2 cluster holds two planted topics
            self.assertEqual(results[3][1]["video_count"].sum(), 120)

    def test_channel_filter_is_applied_and_counted(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            videos = make_videos(n_per_topic=40)
            ids = sorted(videos["channel_id"].unique())
            drop = ids[0]
            pd.DataFrame({"channel_id": ids, "decision": ["exclude" if c == drop else "include" for c in ids]}
                         ).to_csv(tmp / "filter.csv", index=False)
            out, manifest = self.run_synthetic(tmp, input={"kind": "video_csv", "path": str(tmp / "videos.csv"),
                                                          "column_map": COLUMN_MAP,
                                                          "channel_filter_path": str(tmp / "filter.csv")})
            q = manifest["data_quality"]
            self.assertEqual(q["dropped_channel_filter"], int((videos["channel_id"] == drop).sum()))
            self.assertEqual(q["loaded_rows_before_channel_filter"], len(videos))
            self.assertNotIn(drop, set(pd.read_csv(out / "videos.csv")["channel_id"]))

    def test_cohort_without_shorts_is_handled(self):
        with TemporaryDirectory() as tmp:
            out, manifest = self.run_synthetic(tmp, shorts=False)
            self.assertEqual(manifest["performance"]["Shorts"]["status"], "absent")
            self.assertEqual(manifest["performance"]["Long-form"]["status"], "fit")
            videos = pd.read_csv(out / "videos.csv")
            self.assertEqual(set(videos["video_format"]), {"Long-form"})

    def test_small_format_subset_is_skipped_not_crashed(self):
        with TemporaryDirectory() as tmp:
            # 30 Shorts in the synthetic cohort; require more than that.
            out, manifest = self.run_synthetic(
                tmp, performance={"k": 3, "k_candidates": [2, 3], "min_videos": 31})
            self.assertEqual(manifest["performance"]["Shorts"]["status"], "skipped")
            videos = pd.read_csv(out / "videos.csv")
            self.assertTrue(videos.loc[videos["video_format"] == "Shorts", "performance_rank"].isna().all())

    def test_baseline_reproduction_and_comparison(self):
        with TemporaryDirectory() as tmp:
            out, _ = self.run_synthetic(tmp, baseline={"enabled": True, "topic_k": 3, "performance_k": 3})
            comparison = pd.read_csv(out / "baseline_comparison.csv")
            topic_row = comparison[comparison["comparison"].str.startswith("topics")].iloc[0]
            self.assertEqual(topic_row["matched_videos"], 120)
            self.assertGreater(topic_row["adjusted_rand_index"], 0.9)


class ConfigTests(unittest.TestCase):
    def test_repository_configs_load(self):
        paths = sorted((ROOT / "modeling" / "configs").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            config = cfg.load_config(path)
            self.assertTrue(config.run_name)

    def test_invalid_topic_k_rejected(self):
        with self.assertRaises(ValueError):
            cfg.from_dict({"run_name": "x", "cohort_label": "x",
                           "input": {"kind": "video_csv", "path": "x"}, "topics": {"k": 1}})


class FakeCopy:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return iter([self.data])

    def __exit__(self, *args):
        return False


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql):
        self.log.append(sql)

    def fetchone(self):
        return (1,)

    def copy(self, sql):
        self.log.append(sql)
        return FakeCopy(b"id,name\n1,\"a, b\"\n")


class FakeConn:
    def __init__(self):
        self.log = []

    def transaction(self):
        return FakeCursor(self.log)

    def cursor(self):
        return FakeCursor(self.log)


class ExportTests(unittest.TestCase):
    def test_export_is_read_only_and_writes_every_table(self):
        conn = FakeConn()
        with TemporaryDirectory() as tmp:
            counts = export_supabase_tables.export(conn, Path(tmp))
            self.assertEqual(set(counts), set(export_supabase_tables.TABLES))
            for table in export_supabase_tables.TABLES:
                self.assertEqual(export_supabase_tables.csv_rows(Path(tmp) / f"{table}.csv"), 1)
            self.assertTrue((Path(tmp) / "export_manifest.json").exists())
        self.assertIn("READ ONLY", conn.log[0])
        writes = ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "DROP", "ALTER")
        self.assertFalse(any(word in sql.upper() for sql in conn.log for word in writes))


if __name__ == "__main__":
    unittest.main()
