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
3. **Local LLM Engine (`src/llm/`) — Pending Benchmark Approval**
   - Reserved for quantized local model integration (`llama-cpp-python` / GGUF) once T4 latency, VRAM, and determinism benchmarks are completed.
4. **Adaptive Interview, Reporting & Deterministic Ranking (`src/interview/`, `src/reporting/`, `src/ranking/`)**
   - Exposes all 7 harness methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`).
   - `notes()`, `asked()`, and `rank()` are strictly deterministic and require zero LLM calls.

## 2. Documented Heuristics (Emitted in `report.heuristics`)

- `author_commit_share`: Fraction of commits on `main` authored by identities matching candidate resume tokens (`threshold`: `0.50` single-owner vs. multi-contributor boundary; `source`: engineering collaboration baseline — triggers targeted module-ownership probing, never automatic `Not Author`).
- `commit_count_on_main`: Number of commits on `main` (`threshold`: `3`; `source`: iterative development probe threshold — single/two-commit repos may be squashed pushes, so flagged as a probe rather than proof of non-authorship).
- `active_history_span_days`: Days between earliest and latest commit on `main` (`threshold`: `1`; `source`: single-day commit history indicator for probing development workflow).
