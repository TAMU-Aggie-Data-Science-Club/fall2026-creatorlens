"""Cohort audit and cohort summary on a synthetic Supabase export (pandas only)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modeling import build_handoff, cohort_audit
from modeling.config import from_dict
from modeling.tests.export_fixture import make_export


def write_supabase_export(folder: Path):
    """Two cohorts; videos covering every exclusion path the audit reports."""
    pd.DataFrame({"cohort_id": ["1", "2"], "cohort_name": ["sci", "other"]}).to_csv(folder / "cohorts.csv", index=False)
    pd.DataFrame({"cohort_id": ["1", "1", "1", "2"], "channel_id": ["UCa", "UCb", "UCc", "UCz"]}).to_csv(
        folder / "cohort_channels.csv", index=False)
    pd.DataFrame({"channel_id": ["UCa", "UCb", "UCc", "UCz"], "channel_name": ["A", "B", "C", "Z"]}).to_csv(
        folder / "channels.csv", index=False)
    vids = [
        # (video, channel, published, duration, source of snapshots, date)
        ("ok1", "UCa", "2026-06-01T00:00:00+00:00", "PT10M", "youtube_api", "2026-11-30"),
        ("ok2", "UCa", "2026-07-01T00:00:00+00:00", "PT40S", "youtube_api", "2026-11-30"),
        ("seed", "UCa", "2026-05-01T00:00:00+00:00", "PT9M", "youtube:seed_csv", "2026-11-12"),
        ("gone", "UCb", "2026-05-01T00:00:00+00:00", "PT9M", "youtube_api", "2026-11-20"),
        ("old", "UCc", "2020-01-01T00:00:00+00:00", "PT9M", "youtube_api", "2026-11-30"),
        ("other", "UCz", "2026-06-01T00:00:00+00:00", "PT9M", "youtube_api", "2026-11-30"),
    ]
    pd.DataFrame({"video_id": [v[0] for v in vids], "channel_id": [v[1] for v in vids],
                  "title": [f"title {v[0]}" for v in vids], "published_at": [v[2] for v in vids],
                  "duration": [v[3] for v in vids], "source_channel_name": ["x"] * len(vids)}
                 ).to_csv(folder / "videos.csv", index=False)
    pd.DataFrame({"video_id": [v[0] for v in vids], "collection_date": [v[5] for v in vids],
                  "collected_at": [v[5] + "T12:00:00+00:00" for v in vids], "view_count": [1000] * len(vids),
                  "like_count": [50] * len(vids), "comment_count": [5] * len(vids), "source": [v[4] for v in vids]}
                 ).to_csv(folder / "video_snapshots.csv", index=False)


class CohortAuditTests(unittest.TestCase):
    def test_exclusions_reconcile_and_channels_explained(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export = tmp / "export"
            export.mkdir()
            write_supabase_export(export)
            config = from_dict({
                "run_name": "audit_test", "cohort_label": "sci", "output_dir": str(tmp / "out"),
                "input": {"kind": "supabase_export", "path": str(export), "cohort_name": "sci",
                          "snapshot_sources": ["youtube_api"], "snapshot_date": "2026-11-30"},
                "filters": {"published_start": "2024-11-30", "published_end": "2026-11-23"}})
            exclusions, cov, checks = cohort_audit.run(config)
            # registered = 5 cohort videos; every excluded row is negative; the total equals modeled.
            registered = exclusions.loc[exclusions["stage"] == "registered", "videos"].item()
            modeled = exclusions.loc[exclusions["stage"] == "modeled", "videos"].item()
            self.assertEqual(registered, 5)
            self.assertEqual(modeled, 2)
            self.assertEqual(registered + exclusions.loc[exclusions["stage"] == "excluded", "videos"].sum(), modeled)
            reasons = " ".join(exclusions["reason"])
            self.assertIn("youtube:seed_csv", reasons)
            self.assertIn("no snapshot on 2026-11-30", reasons)
            self.assertIn("before published start", reasons)
            self.assertEqual(set(cov["channel_id"]), {"UCa", "UCb", "UCc"})
            why = dict(zip(cov["channel_id"], cov["not_modeled_reason"]))
            self.assertEqual(why["UCa"], "")
            self.assertIn("no snapshot", why["UCb"])
            self.assertIn("window", why["UCc"])
            self.assertIn("Shorts", set(checks["video_format"]))
            report = (config.run_dir / "data_quality_report.md").read_text()
            self.assertIn("NOT YouTube's official", report)


class CohortAuditFilterTests(unittest.TestCase):
    def test_channel_filter_step_and_coverage(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export = tmp / "export"
            export.mkdir()
            write_supabase_export(export)
            pd.DataFrame({"channel_id": ["UCa", "UCb", "UCc"], "decision": ["include", "include", "exclude"],
                          "category": ["science_math", "science_math", "news_politics"]}
                         ).to_csv(tmp / "filter.csv", index=False)
            config = from_dict({
                "run_name": "audit_filter", "cohort_label": "sci", "output_dir": str(tmp / "out"),
                "input": {"kind": "supabase_export", "path": str(export), "cohort_name": "sci",
                          "snapshot_sources": ["youtube_api"], "snapshot_date": "2026-11-30",
                          "channel_filter_path": str(tmp / "filter.csv")},
                "filters": {"published_start": "2024-11-30", "published_end": "2026-11-23"}})
            exclusions, cov, _ = cohort_audit.run(config)
            step = exclusions[exclusions["reason"] == "channel filter: news_politics"]
            self.assertEqual(step["videos"].item(), -1)  # UCc's one snapshot-selected video
            registered = exclusions.loc[exclusions["stage"] == "registered", "videos"].item()
            modeled = exclusions.loc[exclusions["stage"] == "modeled", "videos"].item()
            self.assertEqual(registered + exclusions.loc[exclusions["stage"] == "excluded", "videos"].sum(), modeled)
            why = dict(zip(cov["channel_id"], cov["not_modeled_reason"]))
            self.assertIn("excluded by channel filter (news_politics)", why["UCc"])


class GeneralStyleAuditTests(unittest.TestCase):
    def test_anchored_window_no_split_and_quality_sections(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export = tmp / "export"
            export.mkdir()
            write_supabase_export(export)
            v = pd.read_csv(export / "videos.csv")
            v.loc[v["video_id"] == "ok2", "duration"] = None          # missing duration is kept
            v.loc[v["video_id"] == "ok1", "title"] = "Como fazer um app para você"
            v.to_csv(export / "videos.csv", index=False)
            config = from_dict({
                "run_name": "general_audit", "cohort_label": "sci", "output_dir": str(tmp / "out"),
                "input": {"kind": "supabase_export", "path": str(export), "cohort_name": "sci",
                          "snapshot_sources": ["youtube_api"], "snapshot_date": "2026-11-30"},
                "filters": {"min_age_days": 7, "max_age_days": 730, "split_formats": False, "require_duration": False}})
            exclusions, cov, checks = cohort_audit.run(config)
            reasons = " ".join(exclusions["reason"])
            self.assertIn("older than max age", reasons)              # the 2020 video, by its own observation
            self.assertEqual(exclusions.loc[exclusions["stage"] == "modeled", "videos"].item(), 2)
            self.assertEqual(set(checks["video_format"]), {"All", "All videos"})
            allv = checks[checks["video_format"] == "All"].iloc[0]
            self.assertAlmostEqual(allv["duration_known_share"], 0.5)
            self.assertAlmostEqual(allv["likely_non_english_share"], 0.5)
            report = (config.run_dir / "data_quality_report.md").read_text()
            self.assertIn("No Shorts/long-form split", report)
            self.assertIn("Multilingual titles and sampling", report)


class CohortSummaryTests(unittest.TestCase):
    def test_summary_reports_unapproved_labels_and_age_check(self):
        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run")
            text = build_handoff.cohort_summary(run)
            self.assertIn("0 of 3 approved", text)
            self.assertIn("awaiting review", text)
            self.assertIn("Age check", text)
            self.assertIn("not YouTube's official Shorts label", text)

    def test_handoff_includes_summary_and_quality_folder(self):
        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run")
            (run / "data_quality_report.md").write_text("# report\n")
            (run / "exclusions.csv").write_text("stage,reason,videos\nmodeled,x,1\n")
            dest = build_handoff.build(run, Path(tmp) / "handoff")
            self.assertTrue((dest / "COHORT_SUMMARY.md").exists())
            self.assertTrue((dest / "quality" / "data_quality_report.md").exists())
            self.assertTrue((dest / "quality" / "exclusions.csv").exists())
            self.assertIn("COHORT_SUMMARY.md", (dest / "MANIFEST.md").read_text())


if __name__ == "__main__":
    unittest.main()
