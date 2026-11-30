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

    def test_cohort_without_shorts(self):
        from modeling import replot

        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run", formats=("Long-form",))
            replot.render_all(run, log=lambda *_: None)
            self.assertFalse((run / "figures" / "performance_3d_shorts.png").exists())
            self.assertTrue((run / "figures" / "performance_3d_long_form.png").exists())


if __name__ == "__main__":
    unittest.main()
