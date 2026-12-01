"""Subject-cohort selection rules and validation estimates (numpy/pandas only; no models or real data)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from modeling import subject_select as ss


def make_cfg(**over):
    cfg = {"subject": "s", "core_topics": [0], "similarity_quantile": 0.25,
           "channel": {"min_other_videos": 2, "min_share": 0.5, "evidence": "keywords"},
           "rule": {"core_min_signals": 2, "other_min_signals": 2, "core_sufficient": ["kw_strong"],
                    "other_sufficient": ["kw_strong"]},
           "keywords": [r"\bboxing\b"], "weak_keywords": [r"\bfight\b"], "exclusions": []}
    cfg.update(over)
    return cfg


def make_videos(titles, topics, channels):
    return pd.DataFrame({"video_id": [str(i) for i in range(len(titles))], "title": titles,
                         "topic_cluster": topics, "channel_id": channels})


class KeywordTests(unittest.TestCase):
    def test_boxing_does_not_match_unboxing(self):
        hits = ss.matches(pd.Series(["Boxing highlights", "iPhone unboxing", "kickboxing"]), [r"\bboxing\b"])
        self.assertEqual(hits.tolist(), [True, False, False])

    def test_non_latin_terms_match_as_substrings(self):
        self.assertTrue(ss.matches(pd.Series(["आसान रेसिपी हिंदी में"]), ["रेसिपी"])[0])


class ChannelSignalTests(unittest.TestCase):
    def test_leave_one_out_never_counts_the_video_itself(self):
        share, n = ss.channel_loo_share(np.array(["a", "a", "a"]), np.array([True, False, False]))
        self.assertEqual(n.tolist(), [2, 2, 2])
        self.assertEqual(share.tolist(), [0.0, 0.5, 0.5])

    def test_keyword_evidence_ignores_topic_assignments(self):
        # Channel "c": every video is in the core topic, none matches a keyword -> no channel signal.
        videos = make_videos(["a", "b", "c", "d"], [0, 0, 0, 1], ["c", "c", "c", "c"])
        X = np.eye(4, dtype=np.float32)
        r = ss.signals(make_cfg(), videos, X)
        self.assertFalse(r["chan"].any())
        r_old = ss.signals(make_cfg(channel={"min_other_videos": 2, "min_share": 0.5, "evidence": "core_or_keywords"}),
                           videos, X)
        self.assertTrue(r_old["chan"].all())


class RuleTests(unittest.TestCase):
    def test_strong_keyword_alone_and_exclusions(self):
        videos = make_videos(["Boxing night", "Boxing cartoon", "fight club", "core only"], [1, 1, 1, 0], ["x", "y", "z", "w"])
        cfg = make_cfg(exclusions=[{"name": "kids", "patterns": [r"\bcartoon\b"], "unless": []}])
        r = ss.signals(cfg, videos, np.eye(4, dtype=np.float32))
        self.assertEqual(r["selected"].tolist(), [True, False, False, False])
        self.assertEqual(r.loc[1, "excluded_by"], "kids")
        # the core video only has its own similarity signal, which is never enough alone
        self.assertEqual(r["stratum"].tolist(), ["recovered", "excluded", "near_miss", "core_dropped"])

    def test_overlap_cedes_to_named_subject(self):
        base = pd.DataFrame({"selected": [True, True], "core": [False, False], "n_signals": [2, 2],
                             "similarity_margin": [0.1, 0.1], "kw_strong": [True, False]})
        results = {"gaming": base.copy(), "sports": base.assign(similarity_margin=[0.1, 0.3])}
        configs = {"gaming": {}, "sports": {"cede_to": [{"subject": "gaming", "when_other_signal": "kw_strong"}]}}
        ss.resolve_overlaps(results, configs)
        self.assertEqual(results["sports"]["in_cohort"].tolist(), [False, True])
        self.assertEqual(results["gaming"]["in_cohort"].tolist(), [True, False])  # video 1: no game keyword, closer to sports


class EstimateTests(unittest.TestCase):
    def test_design_weighted_precision_and_recall(self):
        # 100 selected (stratum core_multi), 900 not selected (no_signal); 10 reviewed in each.
        result = pd.DataFrame({"video_id": [str(i) for i in range(1000)],
                               "stratum": ["core_multi"] * 100 + ["no_signal"] * 900,
                               "selected": [True] * 100 + [False] * 900})
        judged = pd.DataFrame({"video_id": [str(i) for i in list(range(10)) + list(range(100, 110))],
                               "judgment": ["yes"] * 8 + ["no"] * 2 + ["yes"] * 1 + ["no"] * 9})
        ev = ss.estimate(result, judged, n_boot=50)
        self.assertAlmostEqual(ev["precision"], 0.8)
        self.assertAlmostEqual(ev["est_missed"], 90.0)        # 1/10 of 900
        self.assertAlmostEqual(ev["recall"], 80 / 170)
        self.assertLessEqual(ev["precision_ci"][0], 0.8)

    def test_revised_rule_is_scored_with_the_sampling_design(self):
        design = pd.DataFrame({"video_id": ["1", "2", "3", "4"], "stratum": ["core_multi", "core_multi", "no_signal", "no_signal"],
                               "selected": [True, True, False, False]})
        now = design.assign(selected=[True, False, False, True])   # rule changed after sampling
        judged = pd.DataFrame({"video_id": ["1", "2", "3", "4"], "judgment": ["yes", "no", "no", "yes"]})
        ev = ss.estimate(now, judged, design=design, n_boot=20)
        self.assertAlmostEqual(ev["precision"], 1.0)

    def test_design_mismatch_is_detected(self):
        with TemporaryDirectory() as tmp:
            pd.DataFrame({"video_id": ["1"], "stratum": ["core_multi"]}).to_csv(Path(tmp) / "review_round1_strata.csv",
                                                                                index=False)
            with self.assertRaises(ValueError):
                ss.check_design(pd.DataFrame({"video_id": ["1"], "stratum": ["no_signal"]}), Path(tmp), 1)


class FreezeTests(unittest.TestCase):
    def test_video_filter_checksum_must_match(self):
        from modeling import dataset
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "ids.csv"
            pd.DataFrame({"video_id": ["a", "b"]}).to_csv(f, index=False)
            sha = dataset.file_sha256(f)
            self.assertEqual(dataset.read_video_filter(f, sha), {"a", "b"})
            with self.assertRaises(ValueError):
                dataset.read_video_filter(f, "0" * 64)

    def test_locked_selection_is_not_overwritten(self):
        import hashlib, json
        from unittest import mock
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            lock = d / "lock.json"
            frozen = pd.DataFrame({"video_id": ["a"]})
            lock.write_text(json.dumps({"s": {"sha256": hashlib.sha256(frozen.to_csv(index=False).encode()).hexdigest()}}))
            with mock.patch.object(ss, "LOCK", lock):
                ss.write_selection({"subject": "s"}, frozen, d)
                self.assertTrue((d / "selected_video_ids.csv").exists())
                ss.write_selection({"subject": "s"}, pd.DataFrame({"video_id": ["a", "b"]}), d)
            self.assertEqual(pd.read_csv(d / "selected_video_ids.csv")["video_id"].tolist(), ["a"])
            self.assertTrue((d / "selected_video_ids.candidate.csv").exists())


if __name__ == "__main__":
    unittest.main()
