"""End-to-end harness schema, evidence validation, stdio protocol, reproducibility, and ranking tests."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT_DIR = os.path.join(REPO_ROOT, "starter-kit")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if KIT_DIR not in sys.path:
    sys.path.insert(0, KIT_DIR)

from copilot import AIInterviewerCopilot  # noqa: E402
from harness.candidate import load_candidate, prepare_run_folder, start_params  # noqa: E402
from harness.reference import Reference  # noqa: E402
from harness.validate import validate_ranking, validate_transcript  # noqa: E402


def _simulate_interview(system, params, turns_qa):
    calls = []

    def invoke(method, call_params):
        res = getattr(system, method)(**call_params)
        if method == "asked" and res is None:
            res = {}
        calls.append({"method": method, "params": call_params, "result": res, "error": None})
        return res

    invoke("start", params)
    invoke("notes", {})
    for q_override, ans in turns_qa:
        sugg = invoke("suggest", {})
        if sugg.get("question") is None:
            break
        actual_q = q_override if q_override is not None else sugg["question"]
        invoke("asked", {"question": actual_q})
        invoke("record", {"candidate_answer": ans})
        invoke("notes", {})
    report = invoke("report", {})
    return {"calls": calls, "run_warnings": []}, report


class HarnessContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="ai_iv_contract_")

    def tearDown(self) -> None:
        def _onerror(func, path, _exc):
            os.chmod(path, 0o700)
            func(path)

        shutil.rmtree(self.tmpdir, onerror=_onerror)

    def _prepare(self, candidate_id: str, jd_path: str = None):
        cand = load_candidate(os.path.join(KIT_DIR, "candidates", candidate_id))
        run_dir = os.path.join(self.tmpdir, candidate_id)
        os.makedirs(run_dir, exist_ok=True)
        data_dir, _ref = prepare_run_folder(cand, run_dir, job_description=jd_path)
        return run_dir, start_params(cand, data_dir, interview_mode="copilot")

    def test_baseline_reference_copilot_compatibility(self) -> None:
        ref_path = os.path.join(KIT_DIR, "examples", "docker", "copilot.py")
        spec = importlib.util.spec_from_file_location("baseline_minimal_copilot", ref_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        run_dir, params = self._prepare("candidate_01")
        transcript, _rep = _simulate_interview(
            mod.MinimalCopilot(),
            params,
            [(None, "Placeholder answer one for baseline check.")],
        )
        problems, warnings = validate_transcript(transcript, Reference(run_dir))
        self.assertEqual(problems, [])
        self.assertEqual(warnings, [])

    def test_all_candidates_validate_zero_problems_and_warnings(self) -> None:
        shared_jd = os.path.join(KIT_DIR, "ranking", "job_description.md")
        reports_for_rank = []

        for i in range(1, 7):
            cid = f"candidate_{i:02d}"
            with self.subTest(candidate=cid):
                run_dir, params = self._prepare(cid, jd_path=shared_jd)
                transcript, report = _simulate_interview(
                    AIInterviewerCopilot(),
                    params,
                    [
                        (None, "I built the core parser and storage layer in separate modules with unit tests."),
                        ("Can you explain how you handled persistence?", "Every record is appended as JSONL and tested."),
                        (None, ""),
                    ],
                )
                problems, warnings = validate_transcript(transcript, Reference(run_dir))
                self.assertEqual(problems, [], msg=f"{cid} problems: {problems}")
                self.assertEqual(warnings, [], msg=f"{cid} warnings: {warnings}")
                reports_for_rank.append({"candidate": cid, "report": report})

        rank_reply = AIInterviewerCopilot().rank({"path": shared_jd}, reports_for_rank)
        rank_problems = validate_ranking(rank_reply, [f"candidate_{i:02d}" for i in range(1, 7)])
        self.assertEqual(rank_problems, [])

    def test_reproducibility_identical_across_two_runs(self) -> None:
        run_dir, params = self._prepare("candidate_03")
        turns = [
            (None, "I implemented SQLite status queries using a composite index on events."),
            (None, "Tests run against a live HTTP server on an ephemeral port."),
        ]
        t1, _ = _simulate_interview(AIInterviewerCopilot(), params, turns)
        t2, _ = _simulate_interview(AIInterviewerCopilot(), params, turns)
        s1 = json.dumps([(c["method"], c["result"]) for c in t1["calls"]], sort_keys=True)
        s2 = json.dumps([(c["method"], c["result"]) for c in t2["calls"]], sort_keys=True)
        self.assertEqual(s1, s2)

    def test_stdio_json_lines_protocol_and_clean_exit(self) -> None:
        run_dir, params = self._prepare("candidate_01")
        requests = [
            {"method": "start", "params": params},
            {"method": "suggest", "params": {}},
            {"method": "asked", "params": {"question": "What does selfchat do?"}},
            {"method": "record", "params": {"candidate_answer": "It stores quick CLI notes in JSONL format."}},
            {"method": "notes", "params": {}},
            {"method": "report", "params": {}},
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, os.path.join(REPO_ROOT, "copilot.py")],
            input=stdin_payload.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=REPO_ROOT,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr.decode("utf-8", "replace"))
        lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), len(requests))

        calls = []
        for req, raw_line in zip(requests, lines):
            parsed = json.loads(raw_line)
            self.assertIn("result", parsed)
            calls.append({"method": req["method"], "params": req["params"], "result": parsed["result"], "error": None})
        problems, warnings = validate_transcript({"calls": calls, "run_warnings": []}, Reference(run_dir))
        self.assertEqual(problems, [])
        self.assertEqual(warnings, [])

    def test_ranking_respects_ownership_job_fit_and_inconclusive_fairness(self) -> None:
        shared_jd = os.path.join(KIT_DIR, "ranking", "job_description.md")
        synthetic_reports = [
            {
                "candidate": "cand_not_author",
                "report": {
                    "verdict": "Not Author",
                    "skills": {"ownership": {"level": 1}, "understanding": {"level": 1}, "design_reasoning": {"level": 1}},
                    "job_fit": [{"requirement": "Programming", "level": 4}],
                },
            },
            {
                "candidate": "cand_inconclusive",
                "report": {
                    "verdict": "Inconclusive",
                    "skills": {"ownership": {"level": 2}, "understanding": {"level": 3}, "design_reasoning": {"level": 2}},
                    "job_fit": [{"requirement": "Programming", "level": 3}],
                },
            },
            {
                "candidate": "cand_author_strong",
                "report": {
                    "verdict": "Author",
                    "skills": {"ownership": {"level": 4}, "understanding": {"level": 4}, "design_reasoning": {"level": 3}},
                    "job_fit": [{"requirement": "Programming", "level": 4}],
                },
            },
        ]
        res1 = AIInterviewerCopilot().rank({"path": shared_jd}, synthetic_reports)
        res2 = AIInterviewerCopilot().rank({"path": shared_jd}, list(reversed(synthetic_reports)))
        self.assertEqual(res1, res2)
        order = [entry["candidate"] for entry in res1["ranking"]]
        self.assertEqual(order, ["cand_author_strong", "cand_inconclusive", "cand_not_author"])
        self.assertEqual(validate_ranking(res1, ["cand_not_author", "cand_inconclusive", "cand_author_strong"]), [])


if __name__ == "__main__":
    unittest.main()
