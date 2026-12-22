"""Write the test scores as a small file for the app's score map (one dot per posting).

Descriptive only: it reuses the saved scores of the one-time test run
(models/test_scores.npz) and chooses nothing. The zone counts are checked against
reports/test_results.json, so the picture in the app and the numbers in the README agree.

Usage:
    uv run python scripts/export_score_map.py
Output:
    reports/score_map.json: {"real": [scores], "fake": [scores]}, sorted, no posting text
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from jobguard import config

REPORTS_DIR = config.PROJECT_ROOT / "reports"


def main() -> None:
    saved = np.load(config.PROJECT_ROOT / "models" / "test_scores.npz")
    test = pd.read_parquet(config.PROJECT_ROOT / "data" / "processed" / "test.parquet")
    if not (test["job_id"].to_numpy() == saved["job_id"]).all():
        raise ValueError("test_scores.npz and test.parquet are not in the same order")
    fake = test["fraudulent"].to_numpy() == 1
    scores = saved["average"]

    results = json.loads((REPORTS_DIR / "test_results.json").read_text(encoding="utf-8"))
    low = results["thresholds_from_validation"]["low"]
    high = results["thresholds_from_validation"]["high"]
    masks = {
        "low_risk": scores < low,
        "not_sure": (scores >= low) & (scores < high),
        "high_risk": scores >= high,
    }
    for name, mask in masks.items():
        expected = results["zones"][name]
        found = (int(mask.sum()), int((mask & fake).sum()))
        if found != (expected["postings"], expected["fakes"]):
            raise ValueError(f"{name}: {found} does not match test_results.json")

    out = {
        "real": np.sort(scores[~fake]).round(4).tolist(),
        "fake": np.sort(scores[fake]).round(4).tolist(),
    }
    path = REPORTS_DIR / "score_map.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(out['real'])} real and {len(out['fake'])} fake scores -> {path.name}")


if __name__ == "__main__":
    main()
