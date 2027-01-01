# iicpc-ai-interviewer

Evidence-grounded AI Technical Interviewer implementing all 7 official harness methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) with deterministic forensics, turn-scoped citation checks, untrusted-input screening, and optional local GGUF inference (`llama-cpp-python`).

## Submission

Open the [submission notebook](notebooks/kaggle_submission.ipynb) on Kaggle
with a T4 GPU and the Python 3.13 / CUDA 13.0 runtime. Use saved **Version 2**
for the demonstrated run. The notebook embeds the application, dependency
lock and official harness. Setup verifies the pinned model checksum before
local inference. For the example interview, attach the complete organizer
starter kit as a Kaggle input with its original directory structure.
The last cell calls `run(AIInterviewerCopilot())` with the harness inputs.

The [latency report](doc/LATENCY.md) separates six measured opening calls
from the earlier experimental full interviews. The Version 2 example passed
the harness checks with placeholder answers and an **Inconclusive** verdict.
It validated 0 of 3 technical judgments.

- [Research](RESEARCH.md)
- [Solution](SOLUTION.md)

## Architecture

| Layer | Module | Purpose |
| --- | --- | --- |
| Evidence registry | `src/evidence/registry.py` | Indexes `main` tree, commits, build/run logs, resume, JD, and answers; batch-reads blobs via `git cat-file --batch`; verifies every emitted citation identically to the harness. |
| Git & build forensics | `src/forensics/repo_forensics.py` | Author attribution, commit share/count/span heuristics, rename path normalization, build/run exit code separation, and test count parsing (`unittest`, `pytest`, Node, Java). |
| Code vs. docs analysis | `src/analysis/code_analyzer.py` | Extracts JD requirements (with tiering), links/unlinks resume projects, separates source/test/config files from README TODOs, and conservatively verifies claims. |
| Prompt-injection guard | `src/security/sanitizer.py` | Scans resume, commits, READMEs, source/test files, build logs, and candidate answers; wraps untrusted spans in `<UNTRUSTED_DATA>`. |
| Local LLM adapter | `src/llm/` | `EvidenceBinder` (short prompt IDs `E1`, `E2`, ...), Draft-2020-12 strict JSON schemas (`prompts.py`), strict `parse_llm_json` (`response_parser.py`), and lazy-loading `LlamaCppClient` (`client.py`). |
| Adaptive interview engine | `src/interview/engine.py` | Full 7-method copilot supporting both `copilot` (override-aware) and `ai_only` (bounded follow-ups + early stop) modes, with deterministic fallback and `stderr` peak-RSS logging. |
| Guarded report builder | `src/reporting/builder.py` | Derives each verdict and 1 to 4 level only from validated, session- and turn-scoped evidence; regenerates summaries from final decisions. |
| Deterministic ranker | `src/ranking/ranker.py` | Zero-LLM ranking by supported ownership and job fit, then technical depth, with deterministic candidate-ID tie-breaking and no project-count bonus. |

See [docs/architecture_baseline.md](docs/architecture_baseline.md) for heuristic definitions and scoring weights.

## Quickstart (Local Verification)

From a clean checkout, install the pinned runtime dependencies and the pinned
test runner:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest==8.3.4
```

Extract the organizer-provided starter kit into `starter-kit/` before running
the tests, candidate profiles or official harness commands. Check that
`starter-kit/harness/` and `starter-kit/candidates/` exist. The kit is a
local validation input and is excluded from Git.

```bash
# Run full unit, integration, adversarial, and stdio protocol test suite
python -B -m pytest -p no:cacheprovider -q --tb=short

# Profile all 6 sample candidates across both copilot and ai_only modes
python benchmarks/profile_local.py --out runs/local_profile.json

# Dry-run the T4 Qwen2.5 GGUF benchmark harness (no GPU/weights required)
python benchmarks/benchmark_qwen25_t4.py --dry-run --out runs/dry_bench.json
```

Latest local deterministic CPU baseline is recorded in [docs/benchmarks/local_deterministic_profile.json](docs/benchmarks/local_deterministic_profile.json).

## Model and software attribution

The optional local model is Qwen2.5-Coder-7B-Instruct-GGUF by the Qwen team,
Q5_K_M quantization, from the immutable revision
[`13fb94bfda8c8cf22497dc57b78f391a9acb426a`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a).
The model repository identifies it as Apache-2.0 licensed; see its
[license](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/blob/13fb94bfda8c8cf22497dc57b78f391a9acb426a/LICENSE).
The expected GGUF SHA-256 and source are recorded in `models/MODEL_SOURCE.txt`
and the adjacent checksum manifest. Inference uses
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python); the pinned
local dependencies are listed in `requirements.txt`. Kaggle setup reads
`runtime-kaggle.lock` from the embedded source archive in the submission notebook.

## Official Harness CLI (Linux / macOS / WSL)

Extract the supplied kit into `starter-kit/` first. The kit is excluded from Git.
Install the pinned application dependency from `requirements.txt` and supply pytest for the tests.
From the project root, make the kit importable in this shell.

```bash
export PYTHONPATH="$PWD/starter-kit"
```

```bash
python3 -m harness run --class copilot.py:AIInterviewerCopilot \
  --candidate starter-kit/candidates/candidate_04 \
  --script starter-kit/examples/scripts/demo_script.json

python3 -m harness run --class copilot.py:AIInterviewerCopilot \
  --candidate starter-kit/candidates/candidate_01 --mode ai_only

python3 -m harness repro --class copilot.py:AIInterviewerCopilot \
  --script starter-kit/examples/scripts/demo_script.json --out runs/repro-demo
```

## Alternative Docker deployment

The Docker build expects the pinned GGUF to be staged at `models/qwen2.5-coder-7b-instruct-q5_k_m.gguf`; Git excludes model weights. The Dockerfile verifies its SHA-256 and embeds it with the CUDA 12.4-compatible llama.cpp runtime. Build-time dependencies are pinned; the official harness starts the container with `--network none` and mounts candidate input read-only. Docker is not installed in the current Windows environment, so the image remains unverified.

```bash
docker build -t iicpc-ai-interviewer:submission .
PYTHONPATH="$PWD/starter-kit" python3 -m harness run --docker-image iicpc-ai-interviewer:submission --gpus all \
  --candidate starter-kit/candidates/candidate_01 \
  --script starter-kit/examples/scripts/demo_script.json
```

On a machine with NVIDIA Container Toolkit, `--gpus all` exposes the container devices and the image sets `CUDA_VISIBLE_DEVICES=0` so the application uses one visible GPU. The Docker image build and execution have not been validated locally.
