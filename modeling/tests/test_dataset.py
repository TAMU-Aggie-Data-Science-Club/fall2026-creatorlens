"""Offline checks for modeling input loading and cleaning."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modeling import dataset
from modeling.tests.fixtures import COLUMN_MAP, make_videos


def schema_rows(df):
    return df.rename(columns=COLUMN_MAP)[dataset.SCHEMA]


class CleanTests(unittest.TestCase):
    def test_exclusions_are_counted_not_silent(self):
        df = schema_rows(make_videos(n_per_topic=4))
        df.loc[0, "view_count"] = 0
        df.loc[1, "like_count"] = None
        df.loc[2, "duration"] = "P0D"
        df.loc[3, "title"] = "  "
        clean, report = dataset.clean(df)
        self.assertEqual(report["dropped_zero_views"], 1)
        self.assertEqual(report["dropped_hidden_likes_or_comments"], 1)
        self.assertEqual(report["dropped_invalid_or_zero_duration"], 1)
        self.assertEqual(report["dropped_missing_id_title_or_duration"], 1)
        self.assertEqual(report["clean_rows"], len(df) - 4)
        self.assertEqual(len(clean), report["clean_rows"])

    def test_duplicate_video_keeps_latest_observation_and_input_order(self):
        df = schema_rows(make_videos(n_per_topic=3))
        later = df.iloc[[0]].copy()
        later["observed_at"] = "2025-11-25T00:00:00"
        later["view_count"] = 999_999
        clean, report = dataset.clean(pd.concat([df, later], ignore_index=True))
        self.assertEqual(report["dropped_duplicate_video_id"], 1)
        self.assertTrue(clean["video_id"].is_unique)
        self.assertEqual(clean.loc[clean["video_id"] == df.loc[0, "video_id"], "view_count"].item(), 999_999)
        # Remaining rows keep their input order (the refreshed duplicate takes its newer row's place).
        self.assertEqual(clean["video_id"].tolist()[:2], df["video_id"].tolist()[1:3])

    def test_published_window_is_inclusive(self):
        df = schema_rows(make_videos(n_per_topic=3))
        df["published_at"] = ["2025-01-01T23:00:00Z", "2025-01-02T00:00:00Z", "2024-12-31T23:59:59Z"] * 3
        clean, report = dataset.clean(df, "2025-01-01", "2025-01-01")
        self.assertEqual(len(clean), 3)
        self.assertEqual(report["dropped_after_published_end"], 3)
        self.assertEqual(report["dropped_before_published_start"], 3)

    def test_csv_missing_schema_column_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "videos.csv"
            make_videos(n_per_topic=2).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                dataset.load_video_csv(path, {})  # views/likes/... not mapped
            loaded = dataset.load_video_csv(path, COLUMN_MAP)
            self.assertEqual(list(loaded.columns), dataset.SCHEMA)


class ChannelFilterTests(unittest.TestCase):
    def write(self, folder, rows):
        path = Path(folder) / "filter.csv"
        pd.DataFrame(rows, columns=["channel_id", "decision", "category"]).to_csv(path, index=False)
        return path

    def test_excluded_channels_removed_and_unlisted_channels_refused(self):
        raw = schema_rows(make_videos(n_per_topic=5))
        ids = sorted(raw["channel_id"].unique())
        with TemporaryDirectory() as tmp:
            table = dataset.read_channel_filter(self.write(tmp, [(c, "exclude" if c == ids[0] else "include", "x") for c in ids]))
            kept, excluded = dataset.apply_channel_filter(raw, table)
            self.assertEqual(set(excluded["channel_id"]), {ids[0]})
            self.assertEqual(len(kept) + len(excluded), len(raw))
            partial = dataset.read_channel_filter(self.write(tmp, [(c, "include", "x") for c in ids[1:]]))
            with self.assertRaises(ValueError):
                dataset.apply_channel_filter(raw, partial)

    def test_invalid_filter_files_rejected(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                dataset.read_channel_filter(self.write(tmp, [("UC1", "maybe", "x")]))
            with self.assertRaises(ValueError):
                dataset.read_channel_filter(self.write(tmp, [("UC1", "include", "x"), ("UC1", "exclude", "x")]))


class SupabaseExportTests(unittest.TestCase):
    def write_export(self, folder):
        pd.DataFrame({"cohort_id": ["1", "2"],
                      "cohort_name": ["youtube_tech_channels", "youtube_science_math_channels"]}
                     ).to_csv(folder / "cohorts.csv", index=False)
        pd.DataFrame({"cohort_id": ["1", "2"], "channel_id": ["UCt", "UCs"]}
                     ).to_csv(folder / "cohort_channels.csv", index=False)
        pd.DataFrame({"channel_id": ["UCt", "UCs"], "channel_name": ["Tech", "Science"]}
                     ).to_csv(folder / "channels.csv", index=False)
        pd.DataFrame({"video_id": ["t1", "s1"], "channel_id": ["UCt", "UCs"], "title": ["gpu", "math"],
                      "published_at": ["2026-10-01T00:00:00+00:00"] * 2, "duration": ["PT10M", "PT12M"],
                      "source_channel_name": ["Tech", "Science"]}).to_csv(folder / "videos.csv", index=False)
        pd.DataFrame({
            "video_id": ["s1", "s1", "s1", "t1"],
            "collection_date": ["2026-11-01", "2026-11-29", "2026-11-30", "2026-11-29"],
            "collected_at": ["2026-11-01T12:00:00+00:00", "2026-11-29T12:00:00+00:00",
                             "2026-11-30T12:00:00+00:00", "2026-11-29T12:00:00+00:00"],
            "view_count": [10, 290, 300, 50], "like_count": [1, 29, 30, 5], "comment_count": [0, 2, 3, 1],
            "source": ["youtube:science_math_long_form_csv", "youtube_api:science_math",
                       "youtube_api:science_math", "youtube_api"],
        }).to_csv(folder / "video_snapshots.csv", index=False)

    def test_latest_snapshot_per_video_for_one_cohort(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write_export(folder)
            out = dataset.load_supabase_export(folder, "youtube_science_math_channels")
            self.assertEqual(out["video_id"].tolist(), ["s1"])
            self.assertEqual(out["view_count"].astype(int).item(), 300)
            self.assertEqual(out["channel_name"].item(), "Science")
            as_of = dataset.load_supabase_export(folder, "youtube_science_math_channels", as_of_date="2026-11-29")
            self.assertEqual(as_of["view_count"].astype(int).item(), 290)
            seed_only = dataset.load_supabase_export(
                folder, "youtube_science_math_channels",
                snapshot_sources=["youtube:science_math_long_form_csv"])
            self.assertEqual(seed_only["view_count"].astype(int).item(), 10)
            clean, _ = dataset.clean(out)
            self.assertEqual(len(clean), 1)

    def test_snapshot_date_keeps_one_observation_day(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write_export(folder)
            day = dataset.load_supabase_export(folder, "youtube_science_math_channels", snapshot_date="2026-11-29")
            self.assertEqual(day["view_count"].astype(int).item(), 290)
            # The tech video has no snapshot on 2026-11-30, so it is left out rather than using an older one.
            none = dataset.load_supabase_export(folder, "youtube_tech_channels", snapshot_date="2026-11-30")
            self.assertTrue(none.empty)

    def test_unknown_cohort_and_missing_tables_raise(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                dataset.load_supabase_export(folder, "youtube_tech_channels")
            self.write_export(folder)
            with self.assertRaises(ValueError):
                dataset.load_supabase_export(folder, "not_a_cohort")


if __name__ == "__main__":
    unittest.main()
