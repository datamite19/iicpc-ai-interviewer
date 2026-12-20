"""Tests for the T4 model benchmark harness."""

import json
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchmarks.benchmark_qwen25_t4 import MODEL_SPECS, WORKLOADS, main  # noqa: E402


class BenchmarkHarnessTests(unittest.TestCase):
    def test_dry_run_executes_all_three_models_and_four_workloads(self) -> None:
        self.assertEqual(len(MODEL_SPECS), 3)
        self.assertEqual(len(WORKLOADS), 4)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "bench.json")
            rc = main(["--dry-run", "--out", out_path])
            self.assertEqual(rc, 0)
            with open(out_path, encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["dry_run"])
            self.assertEqual(len(data["models"]), 3)
            for m in data["models"]:
                self.assertEqual(m["json_adherence"], "4/4")
                self.assertEqual(m["reasoning_accuracy"], "4/4")
                self.assertEqual(m["reproducibility"], "4/4")


if __name__ == "__main__":
    unittest.main()
