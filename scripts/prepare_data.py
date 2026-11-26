"""Prepare EMSCAD for training: clean, deduplicate, group and split.

Usage:
    uv run python scripts/prepare_data.py
    uv run python scripts/prepare_data.py --threshold 0.85 --seed 7
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from jobguard import config
from jobguard.data import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=config.RAW_CSV)
    parser.add_argument("--out", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--threshold", type=float, default=config.NEAR_DUP_THRESHOLD)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"Data file not found: {args.input}\nSee data/README.md for download steps."
        )

    raw = pd.read_csv(args.input)
    df, report = prepare(raw, threshold=args.threshold, seed=args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        df[df["split"] == name].drop(columns="split").to_parquet(
            args.out / f"{name}.parquet", index=False
        )
    report_dict = {"threshold": args.threshold, "seed": args.seed, **asdict(report)}
    (args.out / "split_report.json").write_text(json.dumps(report_dict, indent=2))
    print(json.dumps(report_dict, indent=2))

    if report.largest_group > 0.05 * report.n_after_dedup:
        print(
            f"WARNING: the largest group has {report.largest_group} rows "
            f"(more than 5% of the data). Check the grouping before training."
        )


if __name__ == "__main__":
    main()
