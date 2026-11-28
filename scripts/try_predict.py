"""Explain two validation postings (one fake, one real) on CPU and time each prediction.

Usage:
    uv run python scripts/try_predict.py --threads 2   # 2 threads ~ a free Hugging Face Space
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from jobguard import config
from jobguard.predict import Predictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    predictor = Predictor()
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    for label in (1, 0):
        row = val[val[config.LABEL_COL] == label].iloc[0]
        fields = {name: row[name] for name in config.TEXT_FIELDS}
        start = time.perf_counter()
        result = predictor.predict(fields)
        seconds = time.perf_counter() - start
        print(
            f"\nlabel={label}  score={result['score']:.3f}  zone={result['zone']}  "
            f"sentences={result['sentences_checked']}  time={seconds:.1f}s  "
            f"empty={result['empty_fields']}"
        )
        for reason in result["reasons"][:3]:
            print(f"  {reason['risk_drop']:+.3f}  [{reason['field']}] {reason['sentence'][:90]}")


if __name__ == "__main__":
    main()
