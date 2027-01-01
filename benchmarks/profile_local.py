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
import ctypes
import faulthandler
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

try:
    import resource
except ImportError:  # Windows does not ship POSIX resource module
    resource = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT_DIR = os.environ.get("STARTER_KIT_DIR", os.path.join(REPO_ROOT, "starter-kit"))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if KIT_DIR not in sys.path:
    sys.path.insert(0, KIT_DIR)

from copilot import AIInterviewerCopilot  # noqa: E402
from src.llm.client import LocalLLMClient  # noqa: E402
from harness.candidate import load_candidate, prepare_run_folder, start_params  # noqa: E402
from harness.reference import Reference  # noqa: E402
from harness.validate import validate_ranking, validate_transcript  # noqa: E402


faulthandler.enable(all_threads=True)


START_LIMIT_S = 600.0
OTHER_LIMIT_S = 20.0
MAX_QUESTIONS = 10
WORKER_TIMEOUT_S = START_LIMIT_S + (MAX_QUESTIONS * 4 + 2) * OTHER_LIMIT_S + 90.0
CANDIDATE_IDS = [f"candidate_{i:02d}" for i in range(1, 7)]
DEMO_ANSWERS = [
    "I organized the project into separate core logic and test modules and wrote automated unit tests.",
    "For persistence and core data flow, each component handles inputs step by step with explicit checks.",
    "I chose the simplest structure that stayed maintainable and would profile bottlenecks before scaling.",
] * 3 + ["I would inspect the failing tests, trace the changed code path, and add a focused regression test."]


def _rmtree_force(path: str) -> None:
    def _onerror(func, p, _exc):
        os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onerror=_onerror)


def _run_interview(
    params: Dict[str, Any],
    answers: List[str],
    configured_model: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[float]]]:
    # Keep fallback and real local inference runs explicitly selectable.
    copilot = AIInterviewerCopilot() if configured_model else AIInterviewerCopilot(llm_client=LocalLLMClient())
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
    return {
        "calls": calls,
        "run_warnings": [],
        "normalization_events": list(copilot.runtime.normalizations),
    }, report, timings


def _summarize_timings(timings: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    for method, vals in sorted(timings.items()):
        summary[method] = {
            "count": len(vals),
            "mean_seconds": round(sum(vals) / len(vals), 4),
            "max_seconds": round(max(vals), 4),
        }
    return summary


def _fallback_events(transcript: Dict[str, Any]) -> List[Dict[str, str]]:
    """Expose every user-visible fallback result and its exact diagnostic text."""
    events = []
    for call in transcript.get("calls", []):
        result = call.get("result")
        if not isinstance(result, dict):
            continue
        fields = ("summary", "assessment", "reason")
        messages = [str(result[field]) for field in fields if isinstance(result.get(field), str)]
        for message in messages:
            if "fallback" in message.lower():
                events.append({"method": str(call.get("method", "unknown")), "reason": message})
    return events


def _official_full_validation(diagnostic: bool, all_checks_passed: bool, llm_mode: str) -> bool:
    """Only a complete configured-model profile can claim official inference validation."""
    return not diagnostic and all_checks_passed and llm_mode == "configured"


def _validation_messages(
    first_problems: List[str], first_warnings: List[str],
    second_problems: List[str], second_warnings: List[str],
) -> Dict[str, Dict[str, List[str]]]:
    """Keep exact harness messages grouped by independent cold run."""
    return {
        "run_1": {"problems": list(first_problems), "warnings": list(first_warnings)},
        "run_2": {"problems": list(second_problems), "warnings": list(second_warnings)},
    }


def _save_transcript_artifact(directory: str, candidate: str, mode: str,
                              independent_run: int, transcript: Dict[str, Any]) -> str:
    """Save an opt-in private transcript artifact containing candidate data."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{candidate}_{mode}_run{independent_run}.transcript.json")
    _save_profile(path, {
        "candidate": candidate,
        "mode": mode,
        "independent_run": independent_run,
        "transcript": transcript,
    })
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def _gpu_vram_mb() -> float:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        values = [float(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
        return max(values) if values else 0.0
    except Exception:
        return 0.0


def _process_tree_rss_mb() -> float:
    """Return current parent+child RSS when psutil is installed, else current RSS."""
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        values = [proc.memory_info().rss]
        values.extend(child.memory_info().rss for child in proc.children(recursive=True))
        return round(sum(values) / (1024.0 * 1024.0), 2)
    except Exception:
        return _windows_process_rss_mb(peak=False)


def _windows_process_rss_mb(peak: bool) -> float:
    if os.name != "nt":
        return 0.0
    try:
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get_memory.restype = wintypes.BOOL
        process = get_process()
        ok = get_memory(process, ctypes.byref(counters), counters.cb)
        if ok:
            value = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
            return round(value / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _peak_process_rss_mb() -> float:
    if resource is not None:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return _windows_process_rss_mb(peak=True) or _process_tree_rss_mb()


def _run_cold_process(
    params: Dict[str, Any], configured_model: bool, work_dir: str, label: str,
    answers: List[str] = DEMO_ANSWERS,
    diagnostic_dir: str = None,
    prompt_capture_dir: str = None,
    response_capture_dir: str = None,
) -> Dict[str, Any]:
    """Run one complete interview in a new interpreter for independent reproducibility."""
    input_path = os.path.join(work_dir, label + ".input.json")
    output_path = os.path.join(work_dir, label + ".output.json")
    with open(input_path, "w", encoding="utf-8") as handle:
        json.dump({"params": params, "answers": answers, "configured_model": configured_model}, handle)
    started = time.monotonic()
    diagnostic_dir = diagnostic_dir or work_dir
    os.makedirs(diagnostic_dir, exist_ok=True)
    stdout_path = os.path.join(diagnostic_dir, f"{label}.stdout.log")
    stderr_path = os.path.join(diagnostic_dir, f"{label}.stderr.log")

    def persist_stream(path: str, value: Any) -> int:
        if value is None:
            raw = b""
        elif isinstance(value, bytes):
            raw = value
        else:
            raw = str(value).encode("utf-8", errors="replace")
        if raw:
            with open(path, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
        return len(raw)

    child_env = os.environ.copy()
    if configured_model:
        child_env["AI_IV_RUNTIME_TRACE"] = "1"
    if prompt_capture_dir:
        child_env["AI_IV_CAPTURE_PROMPT_DIR"] = prompt_capture_dir
    if response_capture_dir:
        child_env["AI_IV_CAPTURE_RESPONSE_DIR"] = response_capture_dir
    try:
        completed = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-B", os.path.abspath(__file__),
             "--worker-input", input_path, "--worker-output", output_path],
            cwd=REPO_ROOT,
            env=child_env,
            capture_output=True,
            timeout=WORKER_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout_size = persist_stream(stdout_path, exc.stdout)
        stderr_size = persist_stream(stderr_path, exc.stderr)
        raise RuntimeError(
            f"cold interview worker timed out after {WORKER_TIMEOUT_S:.1f}s; "
            f"stdout_bytes={stdout_size} stdout_log={stdout_path}; "
            f"stderr_bytes={stderr_size} stderr_log={stderr_path}"
        ) from exc
    elapsed = round(time.monotonic() - started, 4)
    stdout_size = persist_stream(stdout_path, completed.stdout)
    stderr_size = persist_stream(stderr_path, completed.stderr)
    if completed.returncode or not os.path.isfile(output_path):
        raw_details = completed.stderr or completed.stdout or b"worker did not write an output"
        details = raw_details.decode("utf-8", errors="replace")[-4000:]
        raise RuntimeError(
            f"cold interview worker failed ({completed.returncode}); "
            f"stdout_bytes={stdout_size} stdout_log={stdout_path}; "
            f"stderr_bytes={stderr_size} stderr_log={stderr_path}; tail={details}"
        )
    with open(output_path, "r", encoding="utf-8") as handle:
        result = json.load(handle)
    result["cold_process_seconds"] = elapsed
    result["worker_diagnostics"] = {
        "stdout_log": stdout_path if stdout_size else None,
        "stderr_log": stderr_path if stderr_size else None,
        "stdout_bytes": stdout_size,
        "stderr_bytes": stderr_size,
    }
    return result


def _save_profile(path: str, payload: Dict[str, Any]) -> None:
    """Atomically persist a resumable-status profile, including incomplete runs."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


class _ResourceSampler:
    """Sample process RSS and whole-device VRAM during the complete profile."""

    def __init__(self) -> None:
        self.peak_vram_mb = _gpu_vram_mb()
        self.peak_rss_mb = _process_tree_rss_mb()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(1.0):
            self.peak_vram_mb = max(self.peak_vram_mb, _gpu_vram_mb())
            self.peak_rss_mb = max(self.peak_rss_mb, _process_tree_rss_mb())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.stop.set()
        self.thread.join(timeout=6)


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Profile local deterministic AI Interviewer across all samples.")
    parser.add_argument("--out", default="runs/local_profile.json", help="Output JSON report path.")
    parser.add_argument(
        "--llm", choices=("fallback", "configured"), default="fallback",
        help="Use conservative CPU fallback or the pre-staged AI_IV_MODEL_PATH local model.",
    )
    parser.add_argument("--diagnostic", action="store_true",
                        help="Run one candidate/mode with a reduced turn count and one independent repeat; skip six-candidate ranking.")
    parser.add_argument("--candidate", choices=CANDIDATE_IDS, help="Single candidate for --diagnostic (default: candidate_01).")
    parser.add_argument("--mode", choices=("copilot", "ai_only"), help="Single mode for --diagnostic (default: ai_only).")
    parser.add_argument("--max-questions", type=int, default=3,
                        help="Diagnostic turns (1-10; default 3). Full validation remains fixed at the harness maximum workload.")
    parser.add_argument("--capture-prompts", action="store_true",
                        help="Diagnostic only: persist exact model prompts and both schemas (contains candidate data).")
    parser.add_argument("--capture-responses", action="store_true",
                        help="Diagnostic only: persist raw model responses, finish reasons and token usage.")
    parser.add_argument("--capture-transcripts", action="store_true",
                        help="Diagnostic only: persist both complete harness transcripts privately (contains candidate data).")
    parser.add_argument("--worker-input", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_input or args.worker_output:
        if not args.worker_input or not args.worker_output:
            parser.error("worker input and output must be supplied together")
        with open(args.worker_input, "r", encoding="utf-8") as handle:
            worker = json.load(handle)
        transcript, report, timings = _run_interview(
            worker["params"], worker["answers"], bool(worker["configured_model"])
        )
        _save_profile(args.worker_output, {
            "transcript": transcript,
            "report": report,
            "timings": timings,
            "peak_process_rss_mb": _peak_process_rss_mb(),
        })
        return 0
    if args.llm == "configured" and not os.environ.get("AI_IV_MODEL_PATH"):
        parser.error("--llm configured requires a pre-staged AI_IV_MODEL_PATH")
    if (args.capture_prompts or args.capture_responses) and (not args.diagnostic or args.llm != "configured"):
        parser.error("prompt/response capture requires --diagnostic --llm configured")
    if args.capture_transcripts and not args.diagnostic:
        parser.error("transcript capture requires --diagnostic")

    if args.diagnostic:
        if not 1 <= args.max_questions <= MAX_QUESTIONS:
            parser.error("--max-questions must be between 1 and 10")
        selected_candidates = [args.candidate or CANDIDATE_IDS[0]]
        selected_modes = [args.mode or "ai_only"]
        answers = DEMO_ANSWERS[:args.max_questions]
    else:
        if args.candidate or args.mode or args.max_questions != 3:
            parser.error("--candidate, --mode, and --max-questions require --diagnostic")
        selected_candidates = CANDIDATE_IDS
        selected_modes = ["copilot", "ai_only"]
        answers = DEMO_ANSWERS

    shared_jd = os.path.join(KIT_DIR, "ranking", "job_description.md")
    tmpdir = tempfile.mkdtemp(prefix="ai_iv_profile_")
    diagnostic_dir = os.path.abspath(args.out + ".diagnostics")
    os.makedirs(diagnostic_dir, exist_ok=True)
    prompt_capture_dir = os.path.join(diagnostic_dir, "prompts") if args.capture_prompts else None
    response_capture_dir = os.path.join(diagnostic_dir, "responses") if args.capture_responses else None
    transcript_capture_dir = os.path.join(diagnostic_dir, "transcripts") if args.capture_transcripts else None
    results: List[Dict[str, Any]] = []
    rank_inputs: List[Dict[str, Any]] = []
    all_ok = True
    profile_started = time.monotonic()
    payload: Dict[str, Any] = {
        "status": "running",
        "complete": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": 0.0,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "llm_mode": "configured_local_model" if args.llm == "configured" else "deterministic_cpu_fallback",
            "model_path_configured": bool(os.environ.get("AI_IV_MODEL_PATH")),
        },
        "run_type": "diagnostic" if args.diagnostic else "full_validation",
        "full_validation": not args.diagnostic,
        "diagnostic_config": ({"candidate": selected_candidates[0], "mode": selected_modes[0],
                               "max_questions": len(answers), "independent_runs": 2}
                              if args.diagnostic else None),
        "diagnostic_artifacts": {
            "directory": diagnostic_dir,
            "prompts_captured": bool(prompt_capture_dir),
            "responses_captured": bool(response_capture_dir),
            "transcripts_captured": bool(transcript_capture_dir),
            "capture_warning": "Prompt, response, or transcript captures may contain candidate content; keep them private."
            if prompt_capture_dir or response_capture_dir or transcript_capture_dir else None,
        },
        "runs": results,
        "ranking": None,
    }
    _save_profile(args.out, payload)

    sampler = _ResourceSampler()
    with sampler:
        try:
            expected_profiles = len(selected_candidates) * len(selected_modes)
            for cid in selected_candidates:
                cand = load_candidate(os.path.join(KIT_DIR, "candidates", cid))
                for mode in selected_modes:
                    run_dir = os.path.join(tmpdir, f"{cid}_{mode}")
                    os.makedirs(run_dir, exist_ok=True)
                    data_dir, _ = prepare_run_folder(cand, run_dir, job_description=shared_jd)
                    params = start_params(cand, data_dir, interview_mode=mode)

                    configured_model = args.llm == "configured"
                    print(f"Starting {cid} [{mode}] independent run 1/2", flush=True)
                    first = _run_cold_process(
                        params, configured_model, tmpdir, f"{cid}_{mode}_run1", answers,
                        diagnostic_dir, prompt_capture_dir, response_capture_dir,
                    )
                    print(f"Starting {cid} [{mode}] independent run 2/2", flush=True)
                    second = _run_cold_process(
                        params, configured_model, tmpdir, f"{cid}_{mode}_run2", answers,
                        diagnostic_dir, prompt_capture_dir, response_capture_dir,
                    )
                    t1, rep1, timings = first["transcript"], first["report"], first["timings"]
                    t2, rep2 = second["transcript"], second["report"]
                    problems, warnings = validate_transcript(t1, Reference(run_dir))
                    second_problems, second_warnings = validate_transcript(t2, Reference(run_dir))
                    validation_messages = _validation_messages(
                        problems, warnings, second_problems, second_warnings
                    )
                    if transcript_capture_dir:
                        _save_transcript_artifact(transcript_capture_dir, cid, mode, 1, t1)
                        _save_transcript_artifact(transcript_capture_dir, cid, mode, 2, t2)
                    problems.extend(second_problems)
                    warnings.extend(second_warnings)
                    fallback_events = _fallback_events(t1)
                    model_diagnostic = str(t1["calls"][0]["result"].get("summary", ""))
                    model_available = (not configured_model or
                                       "Local evaluator LlamaCppClient available." in model_diagnostic)
                    model_fallback_free = (not configured_model or not fallback_events)

                    s1 = json.dumps({
                        "calls": [(c["method"], c["result"]) for c in t1["calls"]],
                        "normalization_events": t1.get("normalization_events", []),
                    }, sort_keys=True)
                    s2 = json.dumps({
                        "calls": [(c["method"], c["result"]) for c in t2["calls"]],
                        "normalization_events": t2.get("normalization_events", []),
                    }, sort_keys=True)
                    repro_ok = s1 == s2

                    timing_summary = _summarize_timings(timings)
                    start_max = timing_summary["start"]["max_seconds"]
                    other_max = max(
                        v["max_seconds"] for m, v in timing_summary.items() if m != "start"
                    )
                    within_limits = start_max <= START_LIMIT_S and other_max <= OTHER_LIMIT_S

                    if problems or warnings or not repro_ok or not within_limits or not model_available or not model_fallback_free:
                        all_ok = False

                    if mode == "copilot":
                        rank_inputs.append({"candidate": cid, "report": rep1})

                    diagnostic_details = {}
                    if args.diagnostic:
                        diagnostic_details["cold_runs"] = {
                            f"run_{index}": {
                                "timings": _summarize_timings(worker["timings"]),
                                "questions": len(worker["timings"].get("asked", [])),
                                "fallback_events": _fallback_events(worker["transcript"]),
                            }
                            for index, worker in enumerate((first, second), 1)
                        }
                    results.append({
                        **diagnostic_details,
                        "candidate": cid,
                        "mode": mode,
                        "problems": len(problems),
                        "warnings": len(warnings),
                        "validation_messages": validation_messages,
                        "reproducible": repro_ok,
                        "within_limits": within_limits,
                        "verdict": rep1["verdict"],
                        "heuristics_count": len(rep1["heuristics"]),
                        "summary": rep1["summary"],
                        "second_run_summary": rep2["summary"],
                        "model_available": model_available,
                        "model_fallback_free": model_fallback_free,
                        "fallback_count": len(fallback_events),
                        "fallback_events": fallback_events,
                        "normalization_count": len(t1.get("normalization_events", [])),
                        "normalization_events": t1.get("normalization_events", []),
                        "second_run_normalization_events": t2.get("normalization_events", []),
                        "normalization_reproducible": (
                            t1.get("normalization_events", []) == t2.get("normalization_events", [])
                        ),
                        "timings": timing_summary,
                        "cold_start_seconds": timing_summary["start"]["max_seconds"],
                        "cold_process_seconds": [first["cold_process_seconds"], second["cold_process_seconds"]],
                        "cold_process_reproducibility": repro_ok,
                        "worker_diagnostics": [
                            first.get("worker_diagnostics"), second.get("worker_diagnostics")
                        ],
                        "peak_process_rss_mb": max(
                            float(first.get("peak_process_rss_mb") or 0.0),
                            float(second.get("peak_process_rss_mb") or 0.0),
                        ) or None,
                    })
                    payload.update({
                        "status": "running",
                        "complete": False,
                        "elapsed_seconds": round(time.monotonic() - profile_started, 3),
                        "runs": results,
                        "ranking": None,
                        "progress": {"completed_profiles": len(results), "expected_profiles": expected_profiles},
                    })
                    _save_profile(args.out, payload)
                    print(
                        f"{cid} [{mode:7s}]: start={start_max:.3f}s "
                        f"other_max={other_max:.4f}s problems={len(problems)} "
                        f"warnings={len(warnings)} repro={repro_ok}"
                    )

            if args.diagnostic:
                rank_seconds = None
                rank_problems = []
                rank_within_limit = None
                ranking = None
            else:
                t_rank = time.monotonic()
                ranking = AIInterviewerCopilot().rank({"path": shared_jd}, rank_inputs)
                rank_seconds = round(time.monotonic() - t_rank, 6)
                rank_problems = validate_ranking(ranking, CANDIDATE_IDS)
                rank_within_limit = rank_seconds <= START_LIMIT_S
                if rank_problems or not rank_within_limit:
                    all_ok = False

            peak_rss_mb = max(
                float(sampler.peak_rss_mb or 0.0),
                max((float(r.get("peak_process_rss_mb") or 0.0) for r in results), default=0.0),
            ) or None
            payload.update({
                "status": "complete",
                "complete": True,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(time.monotonic() - profile_started, 3),
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "llm_mode": "configured_local_model" if args.llm == "configured" else "deterministic_cpu_fallback",
                    "model_path_configured": bool(os.environ.get("AI_IV_MODEL_PATH")),
                },
                "resources": {
                    "peak_process_rss_mb": peak_rss_mb,
                    "peak_device_vram_mb": round(sampler.peak_vram_mb, 2) if sampler.peak_vram_mb else None,
                    "vram_scope": "whole-device sampled once per second; includes other GPU processes",
                },
                "limits": {
                    "start_seconds": START_LIMIT_S,
                    "other_seconds": OTHER_LIMIT_S,
                    "max_questions": MAX_QUESTIONS,
                    "whole_interview_worker_timeout_seconds": WORKER_TIMEOUT_S,
                    "ranking_seconds": START_LIMIT_S,
                },
                "all_checks_passed": all_ok,
                "official_full_validation": _official_full_validation(
                    args.diagnostic, all_ok, args.llm
                ),
                "ranking": {
                    "seconds": rank_seconds,
                    "within_limit": rank_within_limit,
                    "problems": len(rank_problems),
                    "order": [entry["candidate"] for entry in ranking["ranking"]] if ranking else None,
                    "skipped_reason": "single-candidate diagnostic" if args.diagnostic else None,
                },
                "runs": results,
            })
            _save_profile(args.out, payload)
            if args.diagnostic:
                print("\nDiagnostic ranking skipped: one candidate profile is not a ranking validation.")
            else:
                print(f"\nRanking ({rank_seconds:.6f}s, problems={len(rank_problems)}): {payload['ranking']['order']}")
            print(f"Saved profile to {args.out}")
        except BaseException as exc:
            payload.update({
                "status": "incomplete",
                "complete": False,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(time.monotonic() - profile_started, 3),
                "failure": {"type": type(exc).__name__, "message": str(exc)[:1000]},
                "runs": results,
                "ranking": None,
            })
            _save_profile(args.out, payload)
            raise
        finally:
            _rmtree_force(tmpdir)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
