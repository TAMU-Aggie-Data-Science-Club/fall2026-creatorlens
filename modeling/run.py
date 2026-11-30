"""Run the CreatorLens video-level modeling pipeline for one configured cohort.

From the repository root:

    python -m modeling.run --config modeling/configs/tech_kaggle_2025.json

Outputs go to <output_dir>/<run_name>/ (git-ignored under data/). See modeling/README.md.
"""

import argparse

from modeling.config import load_config
from modeling.pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run CreatorLens video-level modeling for one cohort")
    parser.add_argument("--config", required=True, help="Path to a JSON run configuration")
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
