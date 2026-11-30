"""Interactive 3D export from a videos.csv-shaped table. Needs only pandas + plotly."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modeling import interactive


def videos_table():
    rows = []
    for fmt, n in [("Shorts", 6), ("Long-form", 9)]:
        for i in range(n):
            rank = i % 3 + 1
            rows.append({
                "video_id": f"{fmt[0]}{i}", "title": f"Video {i}", "channel_name": "Channel",
                "cohort": "test_cohort", "video_format": fmt, "topic_label": "topic",
                "performance_cluster": rank + 10, "performance_rank": rank,
                "performance_description": f"Level {rank} reach, average engagement (most distinctive: x)",
                "views_per_day": 100.0 / rank, "like_rate_pct": 3.0,
                "perf_pc1": float(i), "perf_pc2": float(rank), "perf_pc3": float(-i),
            })
    rows.append({**rows[0], "video_id": "skipped", "performance_rank": None, "performance_cluster": None})
    return pd.DataFrame(rows)


@unittest.skipUnless(interactive.available(), "plotly not installed")
class InteractiveTests(unittest.TestCase):
    def test_one_html_per_fitted_format_with_hover_fields(self):
        with TemporaryDirectory() as tmp:
            paths = interactive.write_3d(videos_table(), Path(tmp))
            self.assertEqual(sorted(p.name for p in paths),
                             ["performance_3d_long_form.html", "performance_3d_shorts.html"])
            html = paths[0].read_text()
            self.assertIn("scatter3d", html)
            self.assertIn("performance_rank", html)
            self.assertIn("Rank 1", html)

    def test_cohort_without_shorts_writes_long_form_only(self):
        table = videos_table()
        with TemporaryDirectory() as tmp:
            paths = interactive.write_3d(table[table["video_format"] == "Long-form"], Path(tmp))
            self.assertEqual([p.name for p in paths], ["performance_3d_long_form.html"])


if __name__ == "__main__":
    unittest.main()
