# iicpc-ai-interviewer

Evidence-grounded AI Technical Interviewer implementing all 7 official harness methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) with deterministic forensics, hallucination-proof evidence binding, prompt-injection isolation, and optional local GGUF inference (`llama-cpp-python`).

## Architecture

| Layer | Module | Purpose |
| --- | --- | --- |
| Evidence registry | `src/evidence/registry.py` | Indexes `main` tree, commits, build/run logs, resume, JD, and answers; batch-reads blobs via `git cat-file --batch`; verifies every emitted citation identically to the harness. |
| Git & build forensics | `src/forensics/repo_forensics.py` | Author attribution, commit share/count/span heuristics, rename path normalization, build/run exit code separation, and test count parsing (`unittest`, `pytest`, Node, Java). |
| Code vs. docs analysis | `src/analysis/code_analyzer.py` | Extracts JD requirements (with tiering), links/unlinks resume projects, separates source/test/config files from README TODOs, and conservatively verifies claims. |
| Prompt-injection guard | `src/security/sanitizer.py` | Scans resume, commits, READMEs, source/test files, build logs, and candidate answers; wraps untrusted spans in `<UNTRUSTED_DATA>`. |
| Local LLM adapter | `src/llm/` | `EvidenceBinder` (short prompt IDs `E1`, `E2`, ...), Draft-2020-12 strict JSON schemas (`prompts.py`), strict `parse_llm_json` (`response_parser.py`), and lazy-loading `LlamaCppClient` (`client.py`). |
| Adaptive interview engine | `src/interview/engine.py` | Full 7-method copilot supporting both `copilot` (override-aware) and `ai_only` (bounded follow-ups + early stop) modes, with deterministic fallback and `stderr` peak-RSS logging. |
| Guarded report builder | `src/reporting/builder.py` | Downgrades any `Author`/`Not Author` verdict or `1–4` level lacking paired repository + interview evidence to `Inconclusive`/`null`. |
| Deterministic ranker | `src/ranking/ranker.py` | Zero-LLM composite ranking preserving fairness for `Inconclusive` verdicts and normalizing project counts via ratios. |

See [docs/architecture_baseline.md](docs/architecture_baseline.md) for heuristic definitions and scoring weights.

## Quickstart (Local Verification)

```bash
# Run full unit, integration, adversarial, and stdio protocol test suite
python -m pytest -v

# Profile all 6 sample candidates across both copilot and ai_only modes
python benchmarks/profile_local.py --out runs/local_profile.json

# Dry-run the T4 Qwen2.5 GGUF benchmark harness (no GPU/weights required)
python benchmarks/benchmark_qwen25_t4.py --dry-run --out runs/dry_bench.json
```

Latest local deterministic CPU baseline is recorded in [docs/benchmarks/local_deterministic_profile.json](docs/benchmarks/local_deterministic_profile.json).

## Official Harness CLI (Linux / macOS / WSL)

```bash
python3 -m harness run --class copilot.py:AIInterviewerCopilot \
  --candidate starter-kit/candidates/candidate_04 \
  --script starter-kit/examples/scripts/demo_script.json

python3 -m harness run --class copilot.py:AIInterviewerCopilot \
  --candidate starter-kit/candidates/candidate_01 --mode ai_only

python3 -m harness repro --class copilot.py:AIInterviewerCopilot \
  --script starter-kit/examples/scripts/demo_script.json --out runs/repro-demo
```

## Kaggle T4 GPU Benchmark & Runner

- **Benchmark models:** Open [notebooks/kaggle_t4_benchmark.ipynb](notebooks/kaggle_t4_benchmark.ipynb) on Kaggle with a T4 GPU to benchmark `Qwen2.5-Coder-7B-Instruct`, `Qwen2.5-7B-Instruct`, and `Qwen2.5-Coder-3B-Instruct` (`Q4_K_M` GGUF).
- **Run evaluation notebook:** Open [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb); it auto-discovers the starter kit and activates `LlamaCppClient.from_env()` when `AI_IV_MODEL_PATH` or `AI_IV_MODEL_REPO_ID` + `AI_IV_MODEL_FILENAME` are configured.

## Docker Submission

```bash
docker build -t submission .
python3 -m harness run --docker-image submission \
  --candidate starter-kit/candidates/candidate_01 \
  --script starter-kit/examples/scripts/demo_script.json
```

Pinned `llama-cpp-python` and offline GGUF weights will be baked into `Dockerfile` after Kaggle T4 benchmark selection.
