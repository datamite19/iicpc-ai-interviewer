"""Local end-to-end profiler and validation sweep across all 6 sample candidates.

Runs every sample candidate in both `copilot` and `ai_only` modes, verifies:
  - 0 validation problems and 0 warnings via `harness.validate.validate_transcript`
  - 2-run deterministic reproducibility
  - Valid deterministic ranking across all 6 candidates using `ranking/job_description.md`
  - Per-method latency (`mean_seconds`, `max_seconds`) against official harness limits

Usage:
    python benchmarks/profile_local.py --out runs/local_profile.json
"""

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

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


START_LIMIT_S = 600.0
OTHER_LIMIT_S = 20.0
CANDIDATE_IDS = [f"candidate_{i:02d}" for i in range(1, 7)]
DEMO_ANSWERS = [
    "I organized the project into separate core logic and test modules and wrote automated unit tests.",
    "For persistence and core data flow, each component handles inputs step by step with explicit checks.",
    "I chose the simplest structure that stayed maintainable and would profile bottlenecks before scaling.",
]


def _rmtree_force(path: str) -> None:
    def _onerror(func, p, _exc):
        os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onerror=_onerror)


def _run_interview(
    params: Dict[str, Any],
    answers: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[float]]]:
    copilot = AIInterviewerCopilot()
    calls: List[Dict[str, Any]] = []
    timings: Dict[str, List[float]] = {}

    def invoke(method: str, call_params: Dict[str, Any]) -> Any:
        t0 = time.monotonic()
        res = getattr(copilot, method)(**call_params)
        dt = time.monotonic() - t0
        timings.setdefault(method, []).append(dt)
        if method == "asked" and res is None:
            res = {}
        calls.append({"method": method, "params": call_params, "result": res, "error": None})
        return res

    invoke("start", params)
    invoke("notes", {})
    for ans in answers:
        sugg = invoke("suggest", {})
        if sugg.get("question") is None:
            break
        invoke("asked", {"question": sugg["question"]})
        invoke("record", {"candidate_answer": ans})
        invoke("notes", {})
    report = invoke("report", {})
    return {"calls": calls, "run_warnings": []}, report, timings


def _summarize_timings(timings: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    for method, vals in sorted(timings.items()):
        summary[method] = {
            "count": len(vals),
            "mean_seconds": round(sum(vals) / len(vals), 4),
            "max_seconds": round(max(vals), 4),
        }
    return summary


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Profile local deterministic AI Interviewer across all samples.")
    parser.add_argument("--out", default="runs/local_profile.json", help="Output JSON report path.")
    args = parser.parse_args(argv)

    shared_jd = os.path.join(KIT_DIR, "ranking", "job_description.md")
    tmpdir = tempfile.mkdtemp(prefix="ai_iv_profile_")
    results: List[Dict[str, Any]] = []
    rank_inputs: List[Dict[str, Any]] = []
    all_ok = True

    try:
        for cid in CANDIDATE_IDS:
            cand = load_candidate(os.path.join(KIT_DIR, "candidates", cid))
            for mode in ("copilot", "ai_only"):
                run_dir = os.path.join(tmpdir, f"{cid}_{mode}")
                os.makedirs(run_dir, exist_ok=True)
                data_dir, _ = prepare_run_folder(cand, run_dir, job_description=shared_jd)
                params = start_params(cand, data_dir, interview_mode=mode)

                t1, rep1, timings = _run_interview(params, DEMO_ANSWERS)
                t2, _rep2, _timings2 = _run_interview(params, DEMO_ANSWERS)
                problems, warnings = validate_transcript(t1, Reference(run_dir))

                s1 = json.dumps([(c["method"], c["result"]) for c in t1["calls"]], sort_keys=True)
                s2 = json.dumps([(c["method"], c["result"]) for c in t2["calls"]], sort_keys=True)
                repro_ok = s1 == s2

                timing_summary = _summarize_timings(timings)
                start_max = timing_summary["start"]["max_seconds"]
                other_max = max(
                    v["max_seconds"] for m, v in timing_summary.items() if m != "start"
                )
                within_limits = start_max <= START_LIMIT_S and other_max <= OTHER_LIMIT_S

                if problems or warnings or not repro_ok or not within_limits:
                    all_ok = False

                if mode == "copilot":
                    rank_inputs.append({"candidate": cid, "report": rep1})

                results.append({
                    "candidate": cid,
                    "mode": mode,
                    "problems": len(problems),
                    "warnings": len(warnings),
                    "reproducible": repro_ok,
                    "within_limits": within_limits,
                    "verdict": rep1["verdict"],
                    "heuristics_count": len(rep1["heuristics"]),
                    "timings": timing_summary,
                })
                print(
                    f"{cid} [{mode:7s}]: start={start_max:.3f}s "
                    f"other_max={other_max:.4f}s problems={len(problems)} "
                    f"warnings={len(warnings)} repro={repro_ok}"
                )

        t_rank = time.monotonic()
        ranking = AIInterviewerCopilot().rank({"path": shared_jd}, rank_inputs)
        rank_seconds = round(time.monotonic() - t_rank, 6)
        rank_problems = validate_ranking(ranking, CANDIDATE_IDS)
        if rank_problems:
            all_ok = False

        payload = {
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "llm_mode": "deterministic_cpu_fallback",
            },
            "limits": {"start_seconds": START_LIMIT_S, "other_seconds": OTHER_LIMIT_S},
            "all_checks_passed": all_ok,
            "ranking": {
                "seconds": rank_seconds,
                "problems": len(rank_problems),
                "order": [entry["candidate"] for entry in ranking["ranking"]],
            },
            "runs": results,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nRanking ({rank_seconds:.6f}s, problems={len(rank_problems)}): {payload['ranking']['order']}")
        print(f"Saved profile to {args.out}")
    finally:
        _rmtree_force(tmpdir)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
