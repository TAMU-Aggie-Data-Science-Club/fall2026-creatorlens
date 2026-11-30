"""Assemble a self-contained visualization handoff folder (and .zip) from a finished run.

    python -m modeling.build_handoff data/processed/modeling/tech_kaggle_2025

Creates data/processed/modeling/handoff/<run_name>/ with:
  VISUALIZATION_HANDOFF.md, DATA_DICTIONARY.md, MANIFEST.md   documentation
  csv/        dashboard CSVs (+ topic_label_review.csv if built)
  figures/    static PNGs and interactive HTML
  starter/    starter_charts.py + requirements.txt (pandas + plotly only)
  review/     topic_label_review.md (if built)
  run_manifest.json
Raw inputs, embedding caches, model-internal files, and anything that looks like a secret are excluded;
the build fails if a secret-like string is found. Needs only the standard library.
"""

import argparse
import hashlib
import re
import shutil
from pathlib import Path

from . import schema

MODELING_DIR = Path(__file__).resolve().parent
HANDOFF_CSVS = [n for n in schema.EXPORTS]  # every documented export (all dashboard-relevant)
SECRET_PATTERNS = [
    re.compile(r"postgres(ql)?://\S+:\S+@", re.I),
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"(DATABASE_URL|YOUTUBE_API_KEY|SUPABASE_[A-Z_]*KEY)\s*=\s*['\"]?[^\s'\"<]{8,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def scan_for_secrets(folder: Path) -> list:
    hits = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".md", ".json", ".py", ".txt", ".html"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    hits.append(f"{path.relative_to(folder)}: matches {pattern.pattern[:30]}...")
    return hits


def _rows(path: Path) -> str:
    import csv

    with path.open(newline="", encoding="utf-8") as stream:
        return f"{max(sum(1 for _ in csv.reader(stream)) - 1, 0)} rows"


def build(run_dir: Path, out_root: Path = None) -> Path:
    run_dir = Path(run_dir)
    out_root = Path(out_root) if out_root else run_dir.parent / "handoff"
    dest = out_root / run_dir.name
    if dest.exists():
        shutil.rmtree(dest)
    for sub in ["csv", "figures", "starter", "review"]:
        (dest / sub).mkdir(parents=True)

    missing = []
    for name in HANDOFF_CSVS:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, dest / "csv" / name)
        elif name not in {"baseline_comparison.csv", "topic_label_review.csv"}:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"{run_dir} is missing exports {missing}; run the pipeline first")
    for fig in sorted((run_dir / "figures").glob("*")):
        if fig.suffix in {".png", ".html"}:
            shutil.copy2(fig, dest / "figures" / fig.name)
    if (run_dir / "topic_label_review.md").exists():
        shutil.copy2(run_dir / "topic_label_review.md", dest / "review" / "topic_label_review.md")
    shutil.copy2(run_dir / "run_manifest.json", dest / "run_manifest.json")
    for doc in ["VISUALIZATION_HANDOFF.md", "DATA_DICTIONARY.md"]:
        shutil.copy2(MODELING_DIR / doc, dest / doc)
    for f in ["starter_charts.py", "requirements.txt"]:
        shutil.copy2(MODELING_DIR / "viz_starter" / f, dest / "starter" / f)

    hits = scan_for_secrets(dest)
    if hits:
        shutil.rmtree(dest)
        raise RuntimeError("Secret-like content found; handoff not created: " + "; ".join(hits))

    lines = [f"# Handoff manifest: `{run_dir.name}`", "",
             "Start with `VISUALIZATION_HANDOFF.md`. Every file in this folder:", "",
             "| File | Size / rows | SHA-256 (first 12) |", "|---|---|---|"]
    for path in sorted(p for p in dest.rglob("*") if p.is_file()):
        rel = path.relative_to(dest).as_posix()
        size = _rows(path) if path.suffix == ".csv" else f"{path.stat().st_size / 1024:.0f} KB"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        lines.append(f"| `{rel}` | {size} | `{digest}` |")
    lines += ["", "Not included: raw source data, embedding caches, model-internal files "
              "(baseline assignments, outlier detail, label template), credentials.", ""]
    (dest / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.make_archive(str(dest), "zip", root_dir=dest.parent, base_dir=dest.name)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Assemble the visualization handoff folder for a run")
    parser.add_argument("run_dir")
    parser.add_argument("--out", help="Parent folder for the handoff (default: <run_dir>/../handoff)")
    args = parser.parse_args(argv)
    dest = build(Path(args.run_dir), args.out)
    print(f"handoff folder: {dest}\nzip: {dest}.zip")


if __name__ == "__main__":
    main()
