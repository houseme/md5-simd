"""Exercise ABBA acceptance and rejection using synthetic Criterion artifacts."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from summarize_abba import summarize


class AbbaSummaryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_cells(self, cells=None):
        if cells is None:
            cells = {"A1": [100], "B1": [50], "B2": [50], "A2": [100]}
        for cell, values in cells.items():
            for number, value in enumerate(values, 1):
                path = self.root / f"{cell}-{number}" / "benchmark" / "new" / "estimates.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"median": {"point_estimate": value}}), encoding="utf-8")

    def run_summary(self):
        return subprocess.run(
            [sys.executable, str(Path(__file__).with_name("summarize_abba.py")), str(self.root), "1", "0.03"],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_stable_cells_are_accepted(self):
        self.write_cells()
        summary = summarize(self.root, 1, 0.03)
        self.assertTrue(summary["accepted"])
        self.assertEqual(summary["baseline_over_candidate"], 2)

    def test_round_medians_are_used(self):
        self.write_cells({"A1": [100, 99, 101], "B1": [49, 51, 50], "B2": [50, 49, 51], "A2": [101, 100, 99]})
        self.assertEqual(summarize(self.root, 3, 0.03)["baseline_over_candidate"], 2)

    def test_stability_failures_have_no_speedup(self):
        for cell in ("A2", "B2"):
            with self.subTest(cell=cell):
                self.write_cells()
                self.write_cells({cell: [200]})
                summary = summarize(self.root, 1, 0.03)
                self.assertFalse(summary["accepted"])
                self.assertNotIn("baseline_over_candidate", summary)

    def test_missing_or_multiple_results_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected one result, found 0"):
            summarize(self.root, 1, 0.03)
        self.write_cells()
        duplicate = self.root / "A1-1" / "other" / "new" / "estimates.json"
        duplicate.parent.mkdir(parents=True)
        duplicate.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected one result, found 2"):
            summarize(self.root, 1, 0.03)

    def test_each_round_is_required(self):
        self.write_cells()
        with self.assertRaisesRegex(ValueError, "A1-2: expected one result, found 0"):
            summarize(self.root, 2, 0.03)

    def test_nonpositive_nonfinite_and_nonnumeric_estimates_are_rejected(self):
        values = [0, -100, float("nan"), float("inf"), float("-inf"), "100", True, None, 10**1000]
        for value in values:
            with self.subTest(value=value):
                self.write_cells({cell: [value] for cell in ("A1", "B1", "B2", "A2")})
                with self.assertRaisesRegex(ValueError, "finite, positive numeric estimate"):
                    summarize(self.root, 1, 0.03)

    def test_malformed_estimates_are_rejected(self):
        self.write_cells()
        path = self.root / "A1-1" / "benchmark" / "new" / "estimates.json"
        for content in ("not json", "{}", '{"median": null}', '{"median": []}'):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid Criterion median estimate"):
                    summarize(self.root, 1, 0.03)

    def test_overflowed_ratios_are_rejected(self):
        self.write_cells({"A1": [1e-308], "B1": [1], "B2": [1], "A2": [1e308]})
        with self.assertRaisesRegex(ValueError, "stability ratios must be finite"):
            summarize(self.root, 1, 0.03)
        self.write_cells({"A1": [1e308], "B1": [1e-308], "B2": [1e-308], "A2": [1e308]})
        with self.assertRaisesRegex(ValueError, "baseline/candidate ratio"):
            summarize(self.root, 1, 0.03)

    def test_invalid_configuration_is_rejected(self):
        for rounds, limit in ((0, 0.03), (1, 0), (1, 1), (1, float("nan")), (1, float("inf"))):
            with self.subTest(rounds=rounds, limit=limit), self.assertRaises(ValueError):
                summarize(self.root, rounds, limit)

    def test_cli_marks_only_accepted_runs_complete(self):
        self.write_cells()
        result = self.run_summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "complete").exists())
        self.assertTrue(json.loads((self.root / "summary.json").read_text())["accepted"])

    def test_rejected_cli_retains_summary_without_complete_marker(self):
        self.write_cells()
        self.write_cells({"B2": [100]})
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "complete").exists())
        summary = json.loads((self.root / "summary.json").read_text())
        self.assertFalse(summary["accepted"])
        self.assertNotIn("baseline_over_candidate", summary)

    def test_invalid_cli_never_marks_complete(self):
        self.write_cells({cell: [-100] for cell in ("A1", "B1", "B2", "A2")})
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "complete").exists())
        self.assertFalse((self.root / "summary.json").exists())

    def test_rechecking_invalid_data_removes_stale_acceptance(self):
        self.write_cells()
        self.assertEqual(self.run_summary().returncode, 0)
        self.write_cells({"A1": [0]})
        self.assertNotEqual(self.run_summary().returncode, 0)
        self.assertFalse((self.root / "complete").exists())
        self.assertFalse((self.root / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
