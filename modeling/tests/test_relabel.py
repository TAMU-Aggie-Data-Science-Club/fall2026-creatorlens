"""Reviewed labels are applied to finished exports without refitting (pandas only)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modeling import relabel, validate
from modeling.config import from_dict
from modeling.tests.export_fixture import make_export


def setup(tmp, fingerprint="fp1", label_fingerprint="fp1"):
    tmp = Path(tmp)
    run = make_export(tmp / "out" / "run", fingerprint=fingerprint)
    labels = tmp / "labels.csv"
    pd.DataFrame({"fingerprint": [label_fingerprint] * 2, "topic_cluster": [0, 1],
                  "manual_label": ["Space", "Maths (mixed)"], "quality_flag": [None, "mixed"]}).to_csv(labels, index=False)
    config = from_dict({"run_name": "run", "cohort_label": "test_cohort", "output_dir": str(tmp / "out"),
                        "input": {"kind": "video_csv", "path": "unused.csv"},
                        "topics": {"k": 3, "manual_labels_path": str(labels)}})
    return run, config


class RelabelTests(unittest.TestCase):
    def test_labels_applied_and_nothing_else_changes(self):
        with TemporaryDirectory() as tmp:
            run, config = setup(tmp)
            before = pd.read_csv(run / "videos.csv", dtype={"video_id": str})
            applied, total = relabel.relabel(config)
            after = pd.read_csv(run / "videos.csv", dtype={"video_id": str})
            self.assertEqual((applied, total), (2, 3))
            label_cols = {"topic_label", "topic_label_source", "topic_quality_flag"}
            for col in before.columns:
                if col not in label_cols:
                    self.assertTrue(before[col].equals(after[col]), col)
            names = after.groupby("topic_cluster")["topic_label"].first().to_dict()
            self.assertEqual(names[0], "Space")
            self.assertEqual(names[1], "Maths (mixed)")
            self.assertEqual(after.loc[after["topic_cluster"] == 2, "topic_label_source"].iloc[0], "automatic")
            self.assertEqual(after.loc[after["topic_cluster"] == 1, "topic_quality_flag"].iloc[0], "mixed")
            matrix = pd.read_csv(run / "topic_performance_matrix.csv")
            self.assertEqual(set(matrix.loc[matrix["topic_cluster"] == 0, "topic_label"]), {"Space"})
            self.assertEqual(json.loads((run / "run_manifest.json").read_text())["topics"]["manual_labels_applied"], 2)
            self.assertEqual(validate.check(run), [])

    def test_labels_for_another_model_are_refused(self):
        with TemporaryDirectory() as tmp:
            run, config = setup(tmp, fingerprint="fp1", label_fingerprint="other")
            with self.assertRaises(ValueError):
                relabel.relabel(config)


if __name__ == "__main__":
    unittest.main()
