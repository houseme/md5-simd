#!/usr/bin/env python3
"""Validate Criterion ABBA estimates and summarize the predetermined stability gates."""

import argparse
import json
import math
from pathlib import Path
import statistics


def positive_estimate(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: expected a finite, positive numeric estimate")
    try:
        valid = math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{context}: expected a finite, positive numeric estimate")
    return float(value)


def summarize(root: Path, rounds: int, limit: float) -> dict:
    if rounds < 1 or not math.isfinite(limit) or not 0 < limit < 1:
        raise ValueError("rounds must be positive; drift limit must be between 0 and 1")
    cells = {}
    for cell in ("A1", "B1", "B2", "A2"):
        values = []
        for round_number in range(1, rounds + 1):
            label = f"{cell}-{round_number}"
            files = list((root / label).glob("**/new/estimates.json"))
            if len(files) != 1:
                raise ValueError(f"{label}: expected one result, found {len(files)}")
            try:
                estimate = json.loads(files[0].read_text(encoding="utf-8"))["median"]["point_estimate"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{label}: invalid Criterion median estimate") from error
            values.append(positive_estimate(estimate, label))
        cells[cell] = positive_estimate(statistics.median(values), cell)

    drift = abs(cells["A2"] / cells["A1"] - 1)
    variation = abs(cells["B2"] / cells["B1"] - 1)
    if not math.isfinite(drift) or not math.isfinite(variation):
        raise ValueError("ABBA stability ratios must be finite")
    summary = dict(
        cell_medians_ns=cells,
        baseline_drift=drift,
        candidate_variation=variation,
        limit=limit,
        accepted=drift <= limit and variation <= limit,
    )
    if summary["accepted"]:
        ratio = statistics.mean([cells["A1"], cells["A2"]]) / statistics.mean([cells["B1"], cells["B2"]])
        summary["baseline_over_candidate"] = positive_estimate(ratio, "baseline/candidate ratio")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rounds", type=int)
    parser.add_argument("limit", type=float)
    args = parser.parse_args()
    # Re-checking an existing artifact directory must not retain stale acceptance.
    for name in ("complete", "summary.json"):
        (args.root / name).unlink(missing_ok=True)
    try:
        summary = summarize(args.root, args.rounds, args.limit)
    except ValueError as error:
        parser.error(str(error))
    rendered = json.dumps(summary, indent=2, allow_nan=False)
    (args.root / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not summary["accepted"]:
        raise SystemExit("ABBA stability gate failed; do not attribute a speedup")
    (args.root / "complete").touch()


if __name__ == "__main__":
    main()
