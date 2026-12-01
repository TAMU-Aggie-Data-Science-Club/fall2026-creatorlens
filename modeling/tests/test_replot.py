"""Figures are rebuilt from exported CSVs alone (no model fitting). Needs matplotlib."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from modeling.tests.export_fixture import make_export

try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

FIGURES = ["topic_k_evaluation.png", "semantic_map.png", "reach_by_topic.png", "like_rate_by_topic.png",
           "highest_reach_by_topic.png", "feature_correlations.png", "performance_3d_shorts.png",
           "performance_3d_long_form.png", "performance_profiles_shorts.png", "topic_performance_long_form.png",
           "performance_k_evaluation_shorts.png"]


@unittest.skipUnless(HAVE_MPL, "matplotlib not installed")
class ReplotTests(unittest.TestCase):
    def test_all_figures_rebuilt_from_csvs(self):
        from modeling import interactive, plots, replot

        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run")
            replot.render_all(run, log=lambda *_: None)
            for name in FIGURES:
                path = run / "figures" / name
                self.assertTrue(path.exists() and path.stat().st_size > 1000, name)
            if interactive.available():
                html = (run / "figures" / "performance_3d_shorts.html").read_text()
                self.assertIn("of variance", html)
                self.assertIn("test_cohort", html)
            self.assertEqual(plots._FOOTER, "")  # context is reset after rendering

    def test_drawing_cap_samples_but_keeps_counts(self):
        import json
        from modeling import plots

        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run")
            v = __import__("pandas").read_csv(run / "videos.csv")
            drawn = plots.sample_for_drawing(v, 10, by="performance_rank")
            self.assertLessEqual(len(drawn), 13)                       # about the cap, every rank kept
            self.assertEqual(set(drawn["performance_rank"]), set(v["performance_rank"]))
            m = json.loads((run / "run_manifest.json").read_text())
            m["config"]["max_plot_points"] = 10
            (run / "run_manifest.json").write_text(json.dumps(m))
            from modeling import replot
            replot.render_all(run, log=lambda *_: None)
            self.assertTrue((run / "figures" / "semantic_map.png").exists())

    def test_cohort_without_shorts(self):
        from modeling import replot

        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run", formats=("Long-form",))
            replot.render_all(run, log=lambda *_: None)
            self.assertFalse((run / "figures" / "performance_3d_shorts.png").exists())
            self.assertTrue((run / "figures" / "performance_3d_long_form.png").exists())


if __name__ == "__main__":
    unittest.main()
