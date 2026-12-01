"""Schema, documentation, label review, and handoff-package checks. Needs only pandas."""

import ast
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modeling import build_handoff, label_review, schema, validate
from modeling.tests.export_fixture import make_export

MODELING = Path(__file__).resolve().parents[1]
STARTER = MODELING / "viz_starter" / "starter_charts.py"
ALL_COLUMNS = {c[0] for _, cols in schema.EXPORTS.values() for c in cols}
# Backticked snake_case words in the guide that are values or function names, not columns.
NON_COLUMN_TOKENS = {
    "automatic", "manual_review", "youtube_tech_channels", "youtube_science_math_channels", "tech_kaggle_2025",
    "fig_performance_3d", "fig_semantic_map", "fig_topic_performance_heatmap", "fig_profile_heatmap",
    "fig_distribution", "fig_highest_reach", "fig_k_evaluation", "videos", "matrix", "profiles", "highest",
    "log_x", "mixed", "multilingual", "off_topic_content",
    "data_quality",  # key in run_manifest.json
    "tech_supabase_2026_11", "science_math_supabase_2026_11", "science_math_filtered_2026_11", "variance",
    "general_kaggle_2025_10_k18", "youtube_general_videos", "gaming_kaggle_2025_10", "sports_kaggle_2025_10",
    "food_cooking_kaggle_2025_10", "youtube_general_gaming", "youtube_general_sports", "youtube_general_food_cooking",
}


class SchemaDocsTests(unittest.TestCase):
    def test_data_dictionary_is_generated_from_schema(self):
        self.assertEqual((MODELING / "DATA_DICTIONARY.md").read_text(encoding="utf-8"),
                         schema.data_dictionary_markdown(),
                         "DATA_DICTIONARY.md is stale: run `python -m modeling.schema`")

    def test_schema_entries_are_complete(self):
        for name, (_, cols) in schema.EXPORTS.items():
            names = [c[0] for c in cols]
            self.assertEqual(len(names), len(set(names)), name)
            for col, dtype, units, nullable, cohorts, formats, meaning in cols:
                self.assertIn(dtype, {"string", "integer", "float", "boolean", "datetime"}, col)
                self.assertIn(nullable, {"yes", "no"}, col)
                self.assertIn(cohorts, {"yes", "no"}, col)
                self.assertIn(formats, {"yes", "no"}, col)
                self.assertTrue(meaning and units, col)

    def test_guide_references_only_existing_columns_and_files(self):
        guide = (MODELING / "VISUALIZATION_HANDOFF.md").read_text(encoding="utf-8")
        tokens = set(re.findall(r"`([a-z][a-z0-9_]*)`", guide))
        unknown = tokens - ALL_COLUMNS - NON_COLUMN_TOKENS
        self.assertEqual(unknown, set(), "guide mentions columns that do not exist")
        files = set(re.findall(r"csv/([a-z0-9_]+\.csv)", guide))
        self.assertTrue(files)
        self.assertEqual(files - set(schema.EXPORTS), set(), "guide mentions CSVs that are not exported")

    def test_starter_has_no_modeling_or_ml_imports(self):
        tree = ast.parse(STARTER.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0] if node.level == 0 else "<relative>")
        self.assertEqual(imported - {"argparse", "pathlib", "pandas", "plotly", "sys"}, set(), imported)

    def test_starter_uses_only_schema_columns(self):
        literals = {n.value for n in ast.walk(ast.parse(STARTER.read_text(encoding="utf-8")))
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        # Prefix fragments of f-strings (e.g. "performance_3d_") end with "_" and are not columns.
        column_like = {s for s in literals if re.fullmatch(r"[a-z][a-z0-9_]*[a-z0-9]", s) and "_" in s}
        allowed = ALL_COLUMNS | {"perf_pc", "performance_group", "topic_group", "format_col", "rank1_pct", "video_format",
                                 "performance_k_evaluation", "topic_k_evaluation", "semantic_map", "reach_by_topic",
                                 "like_rate_by_topic", "highest_reach_by_topic"}
        self.assertEqual(column_like - allowed, set())


class ExportValidationTests(unittest.TestCase):
    def test_fixture_export_passes_validator(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(validate.check(make_export(Path(tmp) / "run")), [])

    def test_column_drift_is_reported(self):
        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run")
            v = pd.read_csv(run / "videos.csv").rename(columns={"views_per_day": "vpd"})
            v.to_csv(run / "videos.csv", index=False)
            self.assertTrue(any("columns differ from schema" in p for p in validate.check(run)))


class LabelReviewTests(unittest.TestCase):
    def test_review_merges_matching_proposals_and_ignores_stale_ones(self):
        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run", fingerprint="fp1")
            pd.read_csv(run / "videos.csv").assign(
                title=lambda d: d["title"].where(d["topic_cluster"] != 2, "Como fazer um app para você")
            ).to_csv(run / "videos.csv", index=False)
            proposals = Path(tmp) / "p.csv"
            pd.DataFrame({"fingerprint": ["fp1", "old"], "topic_cluster": [0, 1],
                          "recommended_label": ["Good label", "Stale"], "flags": ["ambiguous", ""],
                          "rationale": ["why", "old"]}).to_csv(proposals, index=False)
            review, warnings = label_review.build(run, proposals)
        self.assertEqual(list(review.columns), schema.columns("topic_label_review.csv"))
        self.assertEqual(review.loc[review["topic_cluster"] == 0, "recommended_label"].item(), "Good label")
        self.assertEqual(review.loc[review["topic_cluster"] == 0, "review_status"].item(), "awaiting_approval")
        self.assertTrue(pd.isna(review.loc[review["topic_cluster"] == 1, "recommended_label"].item()))
        self.assertTrue(any("different topic model" in w for w in warnings))
        self.assertIn("multilingual", review.loc[review["topic_cluster"] == 2, "flags"].item())
        self.assertEqual(review["representative_title_5"].iloc[0], "Title E")

    def test_non_english_heuristic(self):
        self.assertTrue(label_review.looks_non_english("Instagram password bhul gaye to kya kare"))
        self.assertTrue(label_review.looks_non_english("Mini-Projeto 10 - Função Principal"))
        self.assertFalse(label_review.looks_non_english("Learn Python in 2 Hours"))


class HandoffPackageTests(unittest.TestCase):
    def test_package_contents_and_exclusions(self):
        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "tech_run")
            (run / "outlier_flags.csv").write_text("video_id\nx\n")       # model-internal: excluded
            (run / "baseline_assignments.csv").write_text("video_id\nx\n")
            dest = build_handoff.build(run, Path(tmp) / "handoff")
            files = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
            for required in ["VISUALIZATION_HANDOFF.md", "DATA_DICTIONARY.md", "MANIFEST.md", "run_manifest.json",
                             "csv/videos.csv", "starter/starter_charts.py", "starter/requirements.txt",
                             "figures/example.png"]:
                self.assertIn(required, files)
            self.assertNotIn("csv/outlier_flags.csv", files)
            self.assertNotIn("csv/baseline_assignments.csv", files)
            self.assertFalse(any(f.endswith((".npy", ".env")) for f in files))
            self.assertTrue((Path(tmp) / "handoff" / "tech_run.zip").exists())

    def test_secret_like_content_blocks_the_package(self):
        with TemporaryDirectory() as tmp:
            run = make_export(Path(tmp) / "run")
            # Assembled at runtime so no credential-shaped literal is committed (keeps gitleaks quiet).
            fake_uri = "postgresql" + "://" + "placeholder-user" + ":" + "not-a-real-password" + "@" + "localhost/db"
            (run / "figures" / "leak.html").write_text(fake_uri)
            with self.assertRaises(RuntimeError):
                build_handoff.build(run, Path(tmp) / "handoff")
            self.assertFalse((Path(tmp) / "handoff" / "run").exists())


if __name__ == "__main__":
    unittest.main()
