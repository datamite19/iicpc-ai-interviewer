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
from benchmarks.profile_local import _save_transcript_artifact, _validation_messages  # noqa: E402


class BenchmarkHarnessTests(unittest.TestCase):
    def test_profile_preserves_exact_validation_messages_for_both_cold_runs(self) -> None:
        messages = _validation_messages(
            ["problem one"], ["warning first run"], [], ["warning second run"],
        )
        self.assertEqual(messages, {
            "run_1": {"problems": ["problem one"], "warnings": ["warning first run"]},
            "run_2": {"problems": [], "warnings": ["warning second run"]},
        })

    def test_private_transcript_capture_persists_full_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _save_transcript_artifact(
                tmp, "candidate_02", "copilot", 2,
                {"calls": [{"method": "record", "params": {"candidate_answer": "example"}}]},
            )
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        self.assertEqual(payload["independent_run"], 2)
        self.assertEqual(payload["transcript"]["calls"][0]["method"], "record")

    def test_dry_run_executes_all_three_models_and_four_workloads(self) -> None:
        self.assertEqual(len(MODEL_SPECS), 3)
        self.assertEqual(len(WORKLOADS), 4)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "bench.json")
            rc = main(["--dry-run", "--out", out_path, "--n-ctx", "2048", "--max-tokens", "128"])
            self.assertEqual(rc, 0)
            with open(out_path, encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["dry_run"])
            self.assertEqual(data["n_ctx"], 2048)
            self.assertEqual(data["max_tokens"], 128)
            self.assertEqual(len(data["models"]), 3)
            for m in data["models"]:
                self.assertEqual(m["n_ctx"], 2048)
                self.assertEqual(m["max_tokens"], 128)
                self.assertEqual(m["json_adherence"], "4/4")
                self.assertEqual(m["reasoning_accuracy"], "4/4")
                self.assertEqual(m["reproducibility"], "4/4")


if __name__ == "__main__":
    unittest.main()
