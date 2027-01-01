# Technical latency report - T4

## Verified production openings

Each of the six official samples ran in a fresh class-mode worker in copilot
mode. The starter-kit timer includes object creation in `start` and excludes
data staging and process startup. All six calls to `suggest` returned a usable
question. Every worker reported model availability. All 12 timed calls
finished within their limits, with zero recorded fallback events, harness
failures or violations.

| Candidate | Preparation `start` (s) | Opening suggestions | Mean `suggest` (s) | Max `suggest` (s) |
| --- | ---: | ---: | ---: | ---: |
| candidate_01 | 36.983784 | 1 | 4.156580 | 4.156580 |
| candidate_02 | 34.895862 | 1 | 4.947415 | 4.947415 |
| candidate_03 | 37.804732 | 1 | 4.811132 | 4.811132 |
| candidate_04 | 16.574077 | 1 | 0.000144 | 0.000144 |
| candidate_05 | 35.631688 | 1 | 4.324285 | 4.324285 |
| candidate_06 | 36.047990 | 1 | 4.127823 | 4.127823 |
| All six | 32.989689 (mean) | 6 | 3.7278965 | 4.947415 |

Peak preparation took **37.804732 s** against the 600 s limit.
The opening suggestion ceiling is 20 s. Each per-candidate mean and
maximum derives from one observation. This opening-only protocol excludes
follow-ups, AI-only mode, ranking, reproducibility and peak resource sampling.

### Candidate 04 and the opening distribution

The 144-microsecond response is included in the six-call mean. A separate
CPU replay of the same fixture used the shared job description and a counting
client that reported itself available. Preparation flagged prompt-injection
patterns in the project README and one application source file. The guard
in `src/interview/engine.py` skipped both claim refinement and optional question
refinement. The engine returned a queued understanding question, with zero
generation calls and zero runtime failures in the replay. Model initialization
still occurs in preparation. The checkpoint stores a usable-question flag
without a dispatch trace. This explains the likely fast path and distinguishes
system latency from model generation latency.

### Measurement provenance

- Downloaded `opening_latency.zip`, SHA-256 `1f3795ac1b468c1072263245ceb5382ea879e1aa12f3d06ac8948ad93c760226`.
- Production manifest SHA-256 `20275e584b10f6feb3524b3b9a6be0bbaadf5568501814618dc9eb3c58c087d5`. The Kaggle dataset was an extracted input. Its recorded source ZIP hash is null. All 158 manifest entries match the local working files and the local `Focused_T4.zip` payload. The archived worker matches the latency notebook byte-for-byte.
- Checked all ten ZIP members and reconciled all six candidate JSON files against combined results and CSV. Means and maxima use the harness-rounded seconds. Verification covers the supplied artifacts and source consistency.
- One Kaggle session, Python 3.13.16, CUDA 13.0, host with two T4s, `CUDA_VISIBLE_DEVICES=0`. The build reports offload capability. The session records no per-call GPU utilization. Packages: diskcache==5.6.3, huggingface-hub==0.26.5, llama-cpp-python==0.3.37.
- Model Qwen/Qwen2.5-Coder-7B-Instruct-GGUF at `13fb94bfda8c8cf22497dc57b78f391a9acb426a`, `qwen2.5-coder-7b-instruct-q5_k_m.gguf`, SHA-256 `586844eac4d6d6321689f0192c8aa8e69cd8625974a5cc2d925b1a03366e4d16`. Context 4096, generation cap 384, seed 42, requested GPU layers -1. The recorded digest matches the pinned manifest and Kaggle setup enforces it. Weights are absent from the result ZIP.

## Historical full interviews - separate experimental workspace

The earlier writable Kaggle run used a different source snapshot. Twelve rows
come from a participant-preserved console transcription. The original full JSON
is unavailable. The profiler printed the first interview's preparation time
per mode. The other-method maximum combines several methods. It cannot supply
historical suggestion count, mean or maximum. The earlier memory, VRAM and rank
figures below apply only to that experimental run.

| Candidate | Copilot start (s) | AI-only start (s) | Copilot other max (s) | AI-only other max (s) |
| --- | ---: | ---: | ---: | ---: |
| candidate_01 | 50.051 | 49.830 | 18.0008 | 9.4602 |
| candidate_02 | 49.111 | 48.501 | 10.5173 | 10.6222 |
| candidate_03 | 48.921 | 49.133 | 8.9590 | 8.7472 |
| candidate_04 | 18.316 | 18.337 | 9.0984 | 8.8801 |
| candidate_05 | 48.802 | 48.077 | 11.0921 | 10.7539 |
| candidate_06 | 46.016 | 45.903 | 11.3993 | 8.6884 |

RSS retains the historical console unit (MB). The current profiler divides
bytes by 1024 squared. The exact historical worker is unavailable.

## Historical runtime and model

| Field | Reported/configured value |
| --- | --- |
| Runtime | Kaggle Python 3.13.16, CUDA Toolkit 13.0 |
| GPU | Tesla T4 x2 host; process restricted with `CUDA_VISIBLE_DEVICES=0` |
| Inference runtime | `llama-cpp-python==0.3.37`, official cu130 wheel; `diskcache==5.6.3` |
| Model | Qwen2.5-Coder-7B-Instruct-GGUF, Q5_K_M |
| Immutable model revision | `13fb94bfda8c8cf22497dc57b78f391a9acb426a` |
| Configured model SHA-256 | `586844eac4d6d6321689f0192c8aa8e69cd8625974a5cc2d925b1a03366e4d16` |
| Interview model settings in staging | Context 4096, maximum generation 384 tokens, all layers requested on GPU, seed 42 |
| Grammar and response handling | Native generation grammar omits nested string min/max bounds; original application schema remains strict. Concise prompts and audited abstention-ID normalization were enabled. |

The revision and digest above are the pinned production values. The raw full
profile report is not available here to independently prove that its staged
artifact digest was recorded at runtime.

## Historical experimental profile

| Measurement | Actual reported result | Requirement/result |
| --- | ---: | --- |
| Candidate/mode profiles | 12/12 | Six candidates × two modes |
| Independent cold interviews | 24/24 | Two per profile |
| Reproducible profiles | 12/12 | Passed |
| Harness problems | 0 | Passed |
| Harness warnings | 0 | Passed |
| Maximum `start` latency | 50.051 s | Within 600 s |
| Maximum other-method latency | 18.0008 s | Within 20 s |
| Ranking latency | 0.000421 s | Within 600 s |
| Total elapsed time | 3426.661 s | About 57.1 min |
| Peak sampled VRAM | 5685 MiB | Profiler's whole-device sampling; sampling can miss short peaks or include other processes |
| Peak process RSS | 5631.09 MB | Profiler-reported process-tree high-water measurement |
| Strict `all_checks_passed` | `false`, exit 1 | Failed due reported inference fallback events |

Per-method mean and percentile latency values were not provided in the
measurements supplied for this report, so they are omitted.

The earlier profile completed with 28 reported fallback events. Its internal zero-fallback check failed.
