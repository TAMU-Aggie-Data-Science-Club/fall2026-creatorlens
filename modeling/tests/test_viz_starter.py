"""The visualization starter runs on exported CSVs alone (pandas + plotly; skipped without plotly)."""

import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from modeling.tests.export_fixture import make_export

STARTER = Path(__file__).resolve().parents[1] / "viz_starter" / "starter_charts.py"

try:
    import plotly  # noqa: F401
    HAVE_PLOTLY = True
except ImportError:
    HAVE_PLOTLY = False


def load_starter():
    """Import the starter by file path, exactly as a teammate would use it outside the package."""
    spec = importlib.util.spec_from_file_location("starter_charts", STARTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAVE_PLOTLY, "plotly not installed")
class StarterTests(unittest.TestCase):
    def test_every_chart_builds_and_writes_html(self):
        sc = load_starter()
        with TemporaryDirectory() as tmp:
            data = make_export(Path(tmp) / "csv")
            figs = sc.all_figures(sc.load(data))
            expected = {"semantic_map", "reach_by_topic", "like_rate_by_topic", "highest_reach_by_topic",
                        "topic_k_evaluation", "performance_k_evaluation", "performance_3d_shorts",
                        "performance_3d_long_form", "topic_performance_shorts", "topic_performance_long_form",
                        "performance_profiles_shorts", "performance_profiles_long_form"}
            self.assertEqual(set(figs), expected)
            for fig in figs.values():
                self.assertGreater(len(fig.data), 0)
            sc.main(["--data", str(data), "--out", str(Path(tmp) / "out")])
            self.assertEqual(len(list((Path(tmp) / "out").glob("*.html"))), len(expected))

    def test_cohort_without_shorts(self):
        sc = load_starter()
        with TemporaryDirectory() as tmp:
            data = make_export(Path(tmp) / "csv", formats=("Long-form",))
            figs = sc.all_figures(sc.load(data))
            self.assertIn("performance_3d_long_form", figs)
            self.assertNotIn("performance_3d_shorts", figs)

    def test_semantic_map_folds_topics_beyond_eight_into_other(self):
        import pandas as pd

        sc = load_starter()
        videos = pd.DataFrame({
            "topic_label": [f"t{i}" for i in range(10) for _ in range(10 - i)],
        })
        n = len(videos)
        videos = videos.assign(semantic_viz_x=range(n), semantic_viz_y=range(n), log_views_per_day=1.0,
                               title="x", channel_name="c", video_format="Long-form", views_per_day=1.0,
                               performance_rank=1)
        fig = sc.fig_semantic_map(videos)
        names = {trace.name for trace in fig.data}
        self.assertIn("Other topics", names)
        self.assertEqual(len(names), 9)

    def test_starter_does_not_import_modeling(self):
        before = {m for m in sys.modules if m == "modeling" or m.startswith("modeling.")}
        load_starter()
        after = {m for m in sys.modules if m == "modeling" or m.startswith("modeling.")}
        self.assertEqual(after - before, set())


if __name__ == "__main__":
    unittest.main()
