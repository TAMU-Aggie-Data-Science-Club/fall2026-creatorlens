"""Read-only export of the six CreatorLens Supabase tables to local CSVs.

    python -m modeling.export_supabase_tables           # -> data/raw/supabase/<UTC date>/
    python -m modeling.export_supabase_tables --out data/raw/supabase/2026-11-30

Requires DATABASE_URL in the repository's .env and `psycopg[binary]`. The export runs in a
single READ ONLY, REPEATABLE READ transaction, so it cannot modify data and every table
comes from the same database snapshot. Row counts are written to export_manifest.json.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

TABLES = ["channels", "cohorts", "cohort_channels", "videos", "channel_snapshots", "video_snapshots"]
REPO_ROOT = Path(__file__).resolve().parents[1]


def export(conn, out_dir: Path) -> dict:
    """Write one CSV per table plus a manifest; returns {table: row_count}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        for table in TABLES:
            # Table names are constants from TABLES, never user input.
            cur.execute(f"SELECT count(*) FROM public.{table}")
            counts[table] = int(cur.fetchone()[0])
            with (out_dir / f"{table}.csv").open("wb") as stream:
                with cur.copy(f"COPY (SELECT * FROM public.{table}) TO STDOUT WITH (FORMAT csv, HEADER)") as copy:
                    for chunk in copy:
                        stream.write(chunk)
    manifest = {"exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "row_counts": counts}
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
    return counts


def csv_rows(path: Path) -> int:
    """Data rows in an exported CSV (handles quoted newlines in titles/descriptions)."""
    import csv

    with path.open(newline="", encoding="utf-8") as stream:
        return max(sum(1 for _ in csv.reader(stream)) - 1, 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only export of CreatorLens Supabase tables")
    parser.add_argument("--out", help="Output folder (default: data/raw/supabase/<UTC date>)")
    parser.add_argument("--overwrite", action="store_true", help="Replace CSVs in an existing folder")
    args = parser.parse_args(argv)

    out_dir = Path(args.out) if args.out else (
        REPO_ROOT / "data" / "raw" / "supabase" / datetime.now(timezone.utc).date().isoformat())
    if out_dir.exists() and any(out_dir.glob("*.csv")) and not args.overwrite:
        raise SystemExit(f"{out_dir} already has CSVs; pass --overwrite to replace them.")

    from dotenv import load_dotenv
    import psycopg

    load_dotenv(REPO_ROOT / ".env")
    uri = os.getenv("DATABASE_URL")
    if not uri:
        raise SystemExit("Set DATABASE_URL in your repository's .env.")
    with psycopg.connect(uri) as conn:
        counts = export(conn, out_dir)

    mismatched = {t: (n, csv_rows(out_dir / f"{t}.csv")) for t, n in counts.items()
                  if csv_rows(out_dir / f"{t}.csv") != n}
    for table, n in counts.items():
        print(f"{table}: {n} rows")
    if mismatched:
        raise SystemExit(f"Row count mismatch (database, csv): {mismatched}")
    print(f"Export complete and verified: {out_dir}")


if __name__ == "__main__":
    main()
