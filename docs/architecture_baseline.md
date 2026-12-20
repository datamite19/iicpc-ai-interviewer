# Technical Architecture Baseline (Milestone 2 Foundation)

This document tracks engineering design facts, harness contracts, and documented heuristic definitions for the AI Interviewer system. (Note: `RESEARCH.md` and `SOLUTION.md` are strictly human-authored.)

## 1. Architecture Layers

1. **Deterministic Evidence & Forensics Engine (`src/evidence/`, `src/forensics/`, `src/analysis/`)**
   - Reads candidate resumes, job descriptions, build/run logs, and `main` branch git history via `git -c safe.directory=*`.
   - Separates executable source/test code from Markdown documentation and unchecked TODO lists (`- [ ]`).
   - Registers all evidence items (`code`, `commit`, `build`, `resume`, `job_description`, `answer`) in an `EvidenceRegistry` that verifies line bounds, commit reachability on `main`, and case-sensitive whitespace-normalized quotes before any method returns.
2. **Prompt-Injection Isolation (`src/security/`)**
   - Treats all repository content, resume text, and candidate answers as untrusted data.
   - Detects instruction-override patterns and isolates untrusted spans with deterministic delimiters.
3. **Local LLM Engine (`src/llm/`) — Adapter Ready, Pending T4 Benchmark Selection**
   - `evidence_binder.py`: Maps verified `EvidenceRegistry` items to short prompt IDs (`E1`, `E2`, ...); resolves LLM-selected IDs back into harness-verified evidence dicts so fabricated paths, line bounds, commits, or quotes are structurally impossible.
   - `prompts.py`: Injection-hardened prompts (`<UNTRUSTED_DATA>`) and strict Draft-2020-12 JSON schemas (`additionalProperties: false`) for claim verification, adaptive question generation, answer evaluation against the *actual* asked question, and report synthesis.
   - `response_parser.py`: Strict JSON parser rejecting markdown fences, duplicate keys, non-standard constants (`NaN`/`Infinity`), and schema violations (used by both runtime and `benchmarks/benchmark_qwen25_t4.py`).
   - `client.py`: Lazy-loading `LlamaCppClient` (`temperature=0.0`, `top_p=1.0`, `top_k=1`, `seed=42`) activated via env vars (`AI_IV_MODEL_PATH` or `AI_IV_MODEL_REPO_ID` + `AI_IV_MODEL_FILENAME`); falls back gracefully to deterministic mode if unavailable or invalid.
4. **Adaptive Interview, Reporting & Deterministic Ranking (`src/interview/`, `src/reporting/`, `src/ranking/`)**
   - Exposes all 7 harness methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`).
   - `notes()`, `asked()`, and `rank()` are strictly deterministic and require zero LLM calls.
   - `report()` downgrades any `Author`/`Not Author` verdict or `1..4` level lacking paired repository and interview evidence to `Inconclusive`/`null`.
   - `ai_only` mode stops early (`question: null`) once all four rubric areas and linked projects reach clear (`verified`/`contradicted`) evidence after at least 4 turns.

## 2. Documented Heuristics (Emitted in `report.heuristics`)

- `author_commit_share`: Fraction of commits on `main` authored by identities matching candidate resume tokens (`threshold`: `0.50` single-owner vs. multi-contributor boundary; `source`: engineering collaboration baseline — triggers targeted module-ownership probing, never automatic `Not Author`).
- `commit_count_on_main`: Number of commits on `main` (`threshold`: `3`; `source`: iterative development probe threshold — single/two-commit repos may be squashed pushes, so flagged as a probe rather than proof of non-authorship).
- `active_history_span_days`: Days between earliest and latest commit on `main` (`threshold`: `1`; `source`: single-day commit history indicator for probing development workflow).

## 3. Deterministic Ranking Model (`src/ranking/ranker.py`)

- **Disqualification tier**: Only `verdict == "Not Author"` is placed in the bottom disqualified tier (`0`). Both `Author` and `Inconclusive` share tier `1` so `Inconclusive` is never treated as `Not Author` or penalized by an arbitrary hard cliff.
- **Composite evidence score** (all normalized to `[0, 1]`):
  - `0.45 * (mean_job_fit / 4.0)`
  - `0.30 * (ownership_level / 4.0)`
  - `0.15 * ((understanding_level + design_reasoning_level) / 8.0)`
  - `0.05 * (authored_projects / total_projects)` (ratio prevents longer resumes or extra projects from inflating rank)
  - `+0.05` confidence tie-breaker when `verdict == "Author"`
  - `-0.25 * (not_author_projects / total_projects)` when individual projects are explicitly `Not Author`

