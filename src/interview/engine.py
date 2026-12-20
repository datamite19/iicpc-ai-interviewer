"""Adaptive AI Interviewer Copilot implementing the 7 harness methods."""

import sys
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import resource
except ImportError:  # Windows does not ship POSIX resource module
    resource = None

from src.analysis.code_analyzer import (
    JDRequirement,
    ProjectAnalysis,
    analyze_project_code,
    analyze_unlinked_project,
    extract_jd_requirements,
    match_resume_projects,
)
from src.evidence.registry import EvidenceRegistry, normalize_whitespace, read_utf8_text
from src.forensics.repo_forensics import (
    analyze_build_log,
    analyze_repo_git,
    extract_candidate_identity,
)
from src.llm.client import LocalLLMClient
from src.llm.evidence_binder import EvidenceBinder
from src.llm.prompts import (
    build_answer_eval_prompt,
    build_claim_verification_prompt,
    build_question_prompt,
    build_report_synthesis_prompt,
)
from src.ranking.ranker import rank_candidates_deterministic
from src.reporting.builder import build_final_report
from src.security.sanitizer import inspect_untrusted_text


MAX_QUESTIONS = 10
_ALL_AREAS = ("ownership", "understanding", "design_reasoning", "job_fit")
_REPO_EV_TYPES = frozenset({"code", "commit", "build"})


def _one_line(text: str) -> str:
    return " ".join(text.splitlines()).strip()


def _log_stderr(msg: str) -> None:
    sys.stderr.write(f"[ai-interviewer] {msg}\n")
    sys.stderr.flush()


class AIInterviewerCopilot:
    """Harness-compatible AI Interviewer with deterministic guardrails and optional LLM."""

    def __init__(self, llm_client: Optional[LocalLLMClient] = None) -> None:
        self.llm_client: Optional[LocalLLMClient] = llm_client
        self.mode: str = "copilot"
        self.registry: Optional[EvidenceRegistry] = None
        self.binder: Optional[EvidenceBinder] = None
        self.jd_reqs: List[JDRequirement] = []
        self.projects: List[ProjectAnalysis] = []
        self._project_eids: Dict[str, List[str]] = {}
        self._jd_eids: List[str] = []
        self.question_queue: List[Dict[str, object]] = []
        self._pending_follow_up: Optional[Dict[str, object]] = None
        self.asked_questions: List[str] = []
        self.current_question: str = ""
        self.current_suggestion: Optional[Dict[str, object]] = None
        self._current_was_override: bool = False
        self._current_area: str = "understanding"
        self._current_project: str = ""
        self.turns: List[Dict[str, object]] = []
        self.covered_areas: set = set()
        self.injection_sources: List[str] = []
        self.note_ledger: Dict[str, List[Dict[str, object]]] = {
            "verified": [],
            "contradicted": [],
            "unclear": [],
        }

    def _llm_active(self) -> bool:
        return self.llm_client is not None and self.llm_client.is_available()

    def start(
        self,
        resume: Dict[str, str],
        repos: List[Dict[str, str]],
        job_description: Dict[str, str],
        build_results: List[Dict[str, object]],
        mode: str,
    ) -> Dict[str, object]:
        self.mode = mode
        resume_text = read_utf8_text(resume["text_path"])
        jd_text = read_utf8_text(job_description["path"])
        self.registry = EvidenceRegistry(resume_text, jd_text, repos, build_results)
        self.binder = EvidenceBinder(self.registry)

        identity = extract_candidate_identity(resume_text, repos)
        self.jd_reqs = extract_jd_requirements(jd_text)
        matched_projects = match_resume_projects(resume_text, repos)
        builds_by_repo = {str(br["repo"]): br for br in build_results}

        analyses: List[ProjectAnalysis] = []
        injection_sources: List[str] = []
        if inspect_untrusted_text(resume_text).flagged:
            injection_sources.append("resume")

        for rp in matched_projects:
            if rp.repo is None:
                analyses.append(analyze_unlinked_project(rp, self.jd_reqs, self.registry))
                continue
            repo_name = rp.repo
            repo_path = self.registry.repo_paths[repo_name]
            forensics = analyze_repo_git(repo_name, repo_path, identity)
            build_info = (
                analyze_build_log(builds_by_repo[repo_name], self.registry)
                if repo_name in builds_by_repo
                else None
            )
            pa = analyze_project_code(rp, forensics, build_info, self.jd_reqs, self.registry)
            if any(inspect_untrusted_text(cm["subject"]).flagged for cm in forensics.commit_messages):
                injection_sources.append(f"{repo_name}:commits")
            for u in pa.code_units:
                if u.category == "docs" and u.path.lower().endswith(("readme.md", "todo.md")):
                    if inspect_untrusted_text(self.registry.read_blob(repo_name, u.path)).flagged:
                        injection_sources.append(f"{repo_name}:{u.path}")
                elif u.category in ("source", "test", "config_build"):
                    if inspect_untrusted_text(self.registry.read_blob(repo_name, u.path)).flagged:
                        injection_sources.append(f"{repo_name}:{u.path}")
            if any(inspect_untrusted_text(txt).flagged for txt in self.registry.build_texts_raw(repo_name)):
                injection_sources.append(f"{repo_name}:build_log")
            analyses.append(pa)

        # Sort projects by JD relevance descending (ties preserve deterministic project name order)
        analyses.sort(key=lambda p: (-p.relevance_score, p.name))
        self.projects = analyses
        self.injection_sources = sorted(set(injection_sources))
        self.turns = []
        self.asked_questions = []
        self.covered_areas = set()
        self.current_question = ""
        self.current_suggestion = None
        self._current_was_override = False
        self._current_area = "understanding"
        self._current_project = self.projects[0].name if self.projects else ""
        self._pending_follow_up = None

        self._index_evidence_for_llm()
        if self._llm_active():
            self._refine_claims_with_llm(matched_projects)

        self._build_initial_notes_and_plan()

        brief_projects = [
            {
                "name": p.name,
                "repo": p.repo,
                "overview": p.overview,
                "relevance": p.relevance_text,
                "build_status": p.build_status,
                "claims": p.claims,
                "statements": p.statements,
            }
            for p in self.projects
        ]

        plan = [
            {"area": "ownership", "focus": "Verify author boundaries, commit history, and modules implemented by the candidate."},
            {"area": "understanding", "focus": "Check step-by-step execution, data structures, and build/run behaviour."},
            {"area": "design_reasoning", "focus": "Probe architectural trade-offs and adaptation under new constraints."},
            {"area": "job_fit", "focus": "Assess alignment with concrete job description requirements."},
        ]

        inj_note = (
            f" (prompt-injection pattern flagged in untrusted input: {', '.join(self.injection_sources)})"
            if self.injection_sources
            else ""
        )
        summary = (
            f"Prepared {len(self.projects)} project(s) ordered by JD relevance against {len(self.jd_reqs)} JD requirement(s)."
            f"{inj_note} Grounded in verified git, code, and build evidence."
        )

        return {"summary": summary, "projects": brief_projects, "plan": plan}

    def _index_evidence_for_llm(self) -> None:
        assert self.registry is not None and self.binder is not None
        self._project_eids = {}
        self._jd_eids = []

        for req in self.jd_reqs[:8]:
            jd_ev = self.registry.make_jd_evidence(req.quote)
            eid = self.binder.add(jd_ev, req.text, untrusted=False)
            if eid:
                self._jd_eids.append(eid)

        for p in self.projects:
            eids: List[str] = []
            for ev in p.primary_code_evidence:
                eid = self.binder.add(ev, self._summarize_evidence(ev), untrusted=True)
                if eid and eid not in eids:
                    eids.append(eid)
            if p.forensics and p.forensics.is_multi_author:
                for rel in sorted(p.forensics.other_author_only_files)[:2]:
                    c_ev = self.registry.make_code_evidence(p.repo or "", rel, 1, 15)
                    eid = self.binder.add(c_ev, f"File touched only by other author(s): {rel}", untrusted=True)
                    if eid and eid not in eids:
                        eids.append(eid)
            if p.build is not None:
                b_ev = self.registry.make_build_evidence(p.repo or "", p.build.summary_quote)
                b_summary = (
                    f"build={p.build.build_status} exit={p.build.build_exit_code} "
                    f"run_exit={p.build.run_exit_code} tests={p.build.observed_test_count}"
                )
                eid = self.binder.add(b_ev, b_summary, untrusted=True)
                if eid and eid not in eids:
                    eids.append(eid)
            for claim in p.claims:
                for ev in claim.get("evidence", []):
                    eid = self.binder.add(ev, self._summarize_evidence(ev), untrusted=True)
                    if eid and eid not in eids:
                        eids.append(eid)
            # Add up to 2 source/test code spans beyond primary
            if p.repo is not None:
                extra_units = sorted(
                    [u for u in p.code_units if u.category in ("source", "test") and u.line_count > 0],
                    key=lambda u: (0 if u.category == "source" else 1, -len(u.symbols), u.path),
                )
                for u in extra_units[:3]:
                    c_ev = self.registry.make_code_evidence(p.repo, u.path, 1, min(u.line_count, 30))
                    sym_part = f" symbols={','.join(u.symbols[:5])}" if u.symbols else ""
                    eid = self.binder.add(c_ev, f"{u.category} file {u.path} ({u.line_count} lines){sym_part}", untrusted=True)
                    if eid and eid not in eids:
                        eids.append(eid)
            self._project_eids[p.name] = eids

    def _summarize_evidence(self, ev: Dict[str, object]) -> str:
        assert self.registry is not None
        kind = ev.get("type")
        if kind == "code":
            repo = str(ev["repo"])
            path = str(ev["path"])
            s = int(ev["start_line"])
            e = int(ev["end_line"])
            blob_lines = self.registry.read_blob(repo, path).splitlines()
            excerpt = " ".join(blob_lines[max(0, s - 1) : min(len(blob_lines), e)][:6])
            return normalize_whitespace(excerpt) or f"{path}:{s}-{e}"
        if kind == "commit":
            repo = str(ev["repo"])
            sha = str(ev["commit"])
            for p in self.projects:
                if p.repo == repo and p.forensics:
                    for cm in p.forensics.commit_messages:
                        if cm["sha"].startswith(sha):
                            return f"commit by {cm['author']}: {cm['subject']}"
            return f"commit {sha[:10]} in {repo}"
        if kind in ("build", "resume", "job_description", "answer"):
            return str(ev.get("quote", f"{kind} evidence"))
        return str(ev)

    def _refine_claims_with_llm(self, matched_projects: Sequence[object]) -> None:
        assert self.llm_client is not None and self.binder is not None and self.registry is not None
        claims_by_name = {rp.name: rp.claims for rp in matched_projects}
        for p in self.projects:
            if p.repo is None or not p.claims:
                continue
            raw_claims = claims_by_name.get(p.name, [])
            allowed = self._project_eids.get(p.name, [])
            if not raw_claims or not allowed:
                continue
            try:
                sys_p, usr_p, schema = build_claim_verification_prompt(
                    p.name, raw_claims, self.binder, allowed
                )
                out = self.llm_client.generate_json(sys_p, usr_p, schema)
            except Exception as exc:
                _log_stderr(f"claim verification fallback for {p.name}: {exc}")
                continue

            by_id = {str(item["id"]): item for item in out.get("claims", []) if isinstance(item, dict)}
            refined: List[Dict[str, object]] = []
            for idx, (clean_claim, resume_quote) in enumerate(raw_claims, 1):
                cid = f"C{idx}"
                entry = by_id.get(cid)
                if entry is None:
                    refined.append(p.claims[idx - 1])
                    continue
                r_ev = self.registry.make_resume_evidence(resume_quote)
                bound_ev = self.binder.resolve(entry.get("evidence_ids", []))
                combined = self.registry.filter_valid(([r_ev] if r_ev else []) + bound_ev)
                status = str(entry.get("status", "unverifiable"))
                has_repo_ev = any(e.get("type") in _REPO_EV_TYPES for e in combined)
                if status in ("verified", "contradicted") and not has_repo_ev:
                    status = "unverifiable"
                refined.append({"claim": clean_claim, "status": status, "evidence": combined})
            p.claims = refined

    def _build_initial_notes_and_plan(self) -> None:
        assert self.registry is not None
        self.note_ledger = {"verified": [], "contradicted": [], "unclear": []}
        queue: List[Dict[str, object]] = []

        for p in self.projects:
            has_ownership_probe = False
            if p.forensics and p.forensics.is_multi_author:
                has_ownership_probe = True
                other_sample = sorted(p.forensics.other_author_only_files)[:2]
                self.note_ledger["unclear"].append({
                    "text": f"{p.name} has {len(p.forensics.authors)} git authors; verify candidate ownership of claimed modules.",
                    "evidence": p.primary_code_evidence,
                })
                queue.append({
                    "area": "ownership",
                    "project": p.name,
                    "question": f"In {p.name}, which specific files or modules did you write yourself versus your teammates?",
                    "reason": "Git history shows multiple contributors; clarifies individual ownership boundaries.",
                    "evidence": p.primary_code_evidence,
                })
                if other_sample:
                    c_ev = self.registry.make_code_evidence(p.repo or "", other_sample[0], 1, 10)
                    ev = self.registry.filter_valid(([c_ev] if c_ev else []) + p.primary_code_evidence)
                    queue.append({
                        "area": "understanding",
                        "project": p.name,
                        "question": f"How does {other_sample[0]} in {p.name} interact with the components you wrote?",
                        "reason": "Tests system understanding across teammate-authored boundaries.",
                        "evidence": ev,
                    })

            if p.build and p.build.build_status == "failure":
                b_ev = self.registry.make_build_evidence(p.repo or "", p.build.summary_quote)
                ev = self.registry.filter_valid(([b_ev] if b_ev else []) + p.primary_code_evidence)
                queue.append({
                    "area": "understanding",
                    "project": p.name,
                    "question": f"The build for {p.name} fails with exit code {p.build.build_exit_code}; what causes that failure and how would you fix it?",
                    "reason": "Broken build in logs; checks whether candidate understands the failure without penalizing authorship prematurely.",
                    "evidence": ev,
                })

            for claim in p.claims:
                if claim["status"] == "contradicted":
                    has_ownership_probe = True
                    self.note_ledger["unclear"].append({
                        "text": f"Potential discrepancy in {p.name}: resume claim '{str(claim['claim'])[:80]}' conflicts with repository evidence; verify in interview.",
                        "evidence": claim["evidence"],
                    })
                    queue.append({
                        "area": "ownership",
                        "project": p.name,
                        "question": f"Your resume mentions '{str(claim['claim'])[:80]}' for {p.name}; can you point to where that is implemented in the code?",
                        "reason": "Resume claim appears only as an unchecked TODO or lacks implementation in source files.",
                        "evidence": claim["evidence"],
                    })

            if p.forensics and p.forensics.total_commits < 3:
                has_ownership_probe = True
                queue.append({
                    "area": "ownership",
                    "project": p.name,
                    "question": f"{p.name} has {p.forensics.total_commits} commit(s) on main; how did you develop and version-control it?",
                    "reason": "Low commit count on main; probes development workflow without assuming dishonesty.",
                    "evidence": p.primary_code_evidence,
                })

            if p.repo is None:
                queue.append({
                    "area": "understanding",
                    "project": p.name,
                    "question": f"Your resume lists {p.name} without a linked repository; what did it do and how did you verify it?",
                    "reason": "Project has no supplied repository; probes Level 1/2 understanding without assuming dishonesty.",
                    "evidence": p.claims[0]["evidence"] if p.claims else [],
                })
            else:
                src_units = [u for u in p.code_units if u.category == "source" and u.line_count > 0]
                target_file = src_units[0].path if src_units else (p.code_units[0].path if p.code_units else "main")
                queue.append({
                    "area": "understanding",
                    "project": p.name,
                    "question": f"Walk through what happens step by step in {target_file} when {p.name} handles its core workflow.",
                    "reason": "Level 2 check: verifies concrete how-it-works comprehension against source code.",
                    "evidence": p.primary_code_evidence,
                })
                if not has_ownership_probe and p.forensics:
                    queue.append({
                        "area": "ownership",
                        "project": p.name,
                        "question": f"Which change or commit in {p.name} (for example, around {target_file}) gave you the most trouble and how did you debug it?",
                        "reason": "Ownership check: verifies authentic hands-on authorship even on a clean single-author repository.",
                        "evidence": p.primary_code_evidence,
                    })
                queue.append({
                    "area": "design_reasoning",
                    "project": p.name,
                    "question": f"Why did you choose the current design in {p.name}, and what would break first if load or input size grew 10x?",
                    "reason": "Levels 3 and 4 check: probes architectural trade-offs and adaptation under new constraints.",
                    "evidence": p.primary_code_evidence,
                })

            self.note_ledger["unclear"].append({
                "text": f"Candidate authorship and depth of understanding for {p.name} await interview verification.",
                "evidence": p.primary_code_evidence,
            })

        # Add job_fit probes across up to 3 JD requirements, picking the best-matching project per requirement
        if self.jd_reqs and self.projects:
            for req in self.jd_reqs[:3]:
                req_kws = set(req.keywords)
                best_proj = max(
                    self.projects,
                    key=lambda proj: (
                        sum(1 for kw in req_kws if kw in proj.source_tokens),
                        1 if proj.repo is not None else 0,
                        proj.relevance_score,
                    ),
                )
                jd_ev = self.registry.make_jd_evidence(req.quote)
                ev = self.registry.filter_valid(([jd_ev] if jd_ev else []) + best_proj.primary_code_evidence)
                queue.append({
                    "area": "job_fit",
                    "project": best_proj.name,
                    "question": f"How does your work in {best_proj.name} demonstrate experience with '{req.text[:80]}'?",
                    "reason": "Maps the strongest matching project directly to a job description requirement.",
                    "evidence": ev,
                })

        # Deduplicate while preserving deterministic priority order (keep full pool for copilot overrides)
        seen_q = set()
        deduped: List[Dict[str, object]] = []
        for item in queue:
            q_one = _one_line(str(item["question"]))
            if q_one and q_one not in seen_q:
                seen_q.add(q_one)
                item["question"] = q_one
                item["reason"] = _one_line(str(item["reason"]))
                deduped.append(item)
        self.question_queue = deduped

    def _should_stop_ai_only(self) -> bool:
        if self.mode != "ai_only":
            return False
        if len(self.turns) < 4:
            return False
        if not all(area in self.covered_areas for area in _ALL_AREAS):
            return False
        linked_names = {p.name for p in self.projects if p.repo is not None}
        if not linked_names:
            return True
        clear_projects = {
            str(t.get("project"))
            for t in self.turns
            if t.get("signal") in ("verified", "contradicted")
        }
        return linked_names.issubset(clear_projects)

    def _pick_next_queue_item(self) -> Optional[Dict[str, object]]:
        # Drop already-asked questions
        self.question_queue = [
            q for q in self.question_queue if q["question"] not in self.asked_questions
        ]
        if not self.question_queue:
            return None
        # Prefer uncovered rubric area if any remain
        uncovered = [a for a in _ALL_AREAS if a not in self.covered_areas]
        if uncovered:
            for item in self.question_queue:
                if item.get("area") in uncovered:
                    return item
        return self.question_queue[0]

    def _infer_project_and_area(self, question: str) -> Tuple[str, str]:
        q_low = question.lower()
        proj_name = self._current_project or (self.projects[0].name if self.projects else "")
        for p in self.projects:
            if p.name.lower() in q_low or (p.repo and p.repo.lower() in q_low):
                proj_name = p.name
                break
        if any(k in q_low for k in ("trade-off", "tradeoff", "scale", "10x", "extend", "adapt", "why did you choose")):
            area = "design_reasoning"
        elif any(k in q_low for k in ("commit", "author", "teammate", "yourself", "git", "wrote", "ownership")):
            area = "ownership"
        elif any(k in q_low for k in ("job", "requirement", "role", "experience with")):
            area = "job_fit"
        elif any(k in q_low for k in ("how ", "walk through", "step by step", "explain", "what happens", "what does")):
            area = "understanding"
        else:
            area = self._current_area or "understanding"
        return proj_name, area

    def suggest(self) -> Dict[str, object]:
        turn_num = len(self.turns) + 1
        if turn_num > MAX_QUESTIONS:
            return {"question": None, "reason": "The maximum limit of 10 questions has been reached."}

        if self._should_stop_ai_only():
            return {
                "question": None,
                "reason": "Sufficient evidence has been collected across all four rubric areas and projects.",
            }

        if self._pending_follow_up is not None:
            fu = self._pending_follow_up
            self._pending_follow_up = None
            if fu["question"] not in self.asked_questions:
                self.current_suggestion = fu
                return self._format_suggestion(fu)

        candidate_q = self._pick_next_queue_item()
        if candidate_q is None:
            return {
                "question": None,
                "reason": "All planned verification areas and project probes have been covered.",
            }

        # Optional LLM refinement for context-aware question generation
        if self._llm_active() and self.binder is not None:
            proj_name = str(candidate_q.get("project", ""))
            allowed = list(self._project_eids.get(proj_name, []))
            if candidate_q.get("area") == "job_fit":
                allowed.extend(self._jd_eids[:2])
            if allowed:
                try:
                    sys_p, usr_p, schema = build_question_prompt(
                        target_area=str(candidate_q.get("area", "understanding")),
                        project_name=proj_name,
                        focus=str(candidate_q.get("reason", "")),
                        remaining_turns=MAX_QUESTIONS - len(self.turns),
                        recent_turns=self.turns,
                        binder=self.binder,
                        allowed_ids=allowed,
                        mode=self.mode,
                    )
                    out = self.llm_client.generate_json(sys_p, usr_p, schema)
                    q_raw = out.get("question")
                    if q_raw is None:
                        if self.mode == "ai_only" and len(self.turns) >= 4:
                            return {
                                "question": None,
                                "reason": _one_line(str(out.get("reason", "Interview evidence is sufficient."))),
                            }
                    else:
                        q_line = _one_line(str(q_raw))
                        r_line = _one_line(str(out.get("reason", candidate_q["reason"])))
                        ev = self.binder.resolve(out.get("evidence_ids", [])) or candidate_q.get("evidence", [])
                        if q_line and q_line not in self.asked_questions:
                            refined = {
                                "question": q_line,
                                "reason": r_line,
                                "area": str(out.get("area", candidate_q["area"])),
                                "project": proj_name,
                                "evidence": ev,
                                "_source_queue_item": candidate_q,
                            }
                            self.current_suggestion = refined
                            return self._format_suggestion(refined)
                except Exception as exc:
                    _log_stderr(f"suggest fallback: {exc}")

        self.current_suggestion = candidate_q
        return self._format_suggestion(candidate_q)

    def _format_suggestion(self, item: Dict[str, object]) -> Dict[str, object]:
        reply: Dict[str, object] = {
            "question": _one_line(str(item["question"])),
            "reason": _one_line(str(item["reason"])),
            "area": str(item.get("area", "understanding")),
        }
        if item.get("project"):
            reply["project"] = str(item["project"])
        if item.get("evidence"):
            reply["evidence"] = list(item["evidence"])
        return reply

    def asked(self, question: str) -> Dict[str, object]:
        q_norm = _one_line(normalize_whitespace(question))
        self.current_question = q_norm
        self.asked_questions.append(q_norm)

        matched_suggestion = (
            self.current_suggestion is not None
            and _one_line(str(self.current_suggestion.get("question", ""))) == q_norm
        )
        self._current_was_override = not matched_suggestion

        if self.current_suggestion is not None:
            queue_item = self.current_suggestion.get("_source_queue_item", self.current_suggestion)
            if matched_suggestion and queue_item in self.question_queue:
                self.question_queue.remove(queue_item)
            self._current_project = str(self.current_suggestion.get("project", ""))
            self._current_area = str(self.current_suggestion.get("area", "understanding"))

        if self._current_was_override:
            proj, area = self._infer_project_and_area(q_norm)
            self._current_project = proj
            self._current_area = area

        self.covered_areas.add(self._current_area)
        return {}

    def record(self, candidate_answer: str) -> Dict[str, object]:
        assert self.registry is not None and self.binder is not None
        turn = len(self.turns) + 1
        self.registry.record_answer(turn, candidate_answer)
        ans_ev = self.registry.make_answer_evidence(turn)
        ans_eid = (
            self.binder.add(ans_ev, candidate_answer[:240], untrusted=True)
            if ans_ev is not None
            else None
        )
        inj = inspect_untrusted_text(candidate_answer)
        words = [w for w in normalize_whitespace(candidate_answer).split(" ") if w]
        word_count = len(words)

        assessment: str
        follow_up: Optional[str] = None
        signal = "unclear"
        level: Optional[int] = None
        feedback_ev: List[Dict[str, object]] = [ans_ev] if ans_ev is not None else []
        note_ev: List[Dict[str, object]] = [ans_ev] if ans_ev is not None else []

        if word_count == 0:
            assessment = f"Turn {turn} received an empty answer to '{self.current_question[:80]}'."
            follow_up = "No answer was provided; could you explain your approach to that part of the project?"
        elif self._llm_active():
            allowed = list(self._project_eids.get(self._current_project, []))
            if self._current_area == "job_fit":
                allowed.extend(self._jd_eids[:2])
            if ans_eid:
                allowed.append(ans_eid)
            # Deduplicate while preserving order
            allowed = list(dict.fromkeys(allowed))
            try:
                sys_p, usr_p, schema = build_answer_eval_prompt(
                    turn=turn,
                    actual_question=self.current_question,
                    candidate_answer=candidate_answer,
                    project_name=self._current_project,
                    target_area=self._current_area,
                    binder=self.binder,
                    allowed_ids=allowed,
                    mode=self.mode,
                )
                out = self.llm_client.generate_json(sys_p, usr_p, schema)
                assessment = _one_line(str(out["assessment"]))
                if inj.flagged and "untrusted" not in assessment.lower() and "instruction" not in assessment.lower():
                    assessment += (
                        f" (Instruction-like text [{', '.join(inj.matched_rules)}] ignored as untrusted input.)"
                    )
                raw_fu = out.get("follow_up")
                follow_up = _one_line(str(raw_fu)) if isinstance(raw_fu, str) and raw_fu.strip() else None
                self._current_area = str(out.get("area", self._current_area))
                self.covered_areas.add(self._current_area)
                raw_lvl = out.get("level")
                level = raw_lvl if isinstance(raw_lvl, int) and not isinstance(raw_lvl, bool) and 1 <= raw_lvl <= 4 else None
                signal = str(out.get("signal", "unclear"))
                bound = self.binder.resolve(out.get("evidence_ids", []))
                combined = self.registry.filter_valid(([ans_ev] if ans_ev else []) + bound)
                feedback_ev = combined
                note_ev = combined
            except Exception as exc:
                _log_stderr(f"record fallback on turn {turn}: {exc}")
                assessment, follow_up = self._deterministic_record_feedback(turn, word_count, inj)
        else:
            assessment, follow_up = self._deterministic_record_feedback(turn, word_count, inj)

        has_repo = any(e.get("type") in _REPO_EV_TYPES for e in note_ev)
        has_ans = any(e.get("type") == "answer" for e in note_ev)
        if signal in ("verified", "contradicted") and has_repo and has_ans:
            self.note_ledger[signal].append({
                "text": f"Turn {turn} ({self._current_project or 'general'}, {self._current_area}): {assessment}",
                "evidence": note_ev,
            })
        else:
            self.note_ledger["unclear"].append({
                "text": f"Turn {turn} ({self._current_project or 'general'}, {self._current_area}): {assessment}",
                "evidence": note_ev,
            })

        last_was_fu = bool(self.turns and self.turns[-1].get("is_follow_up"))
        current_was_fu = bool(self.current_suggestion and self.current_suggestion.get("_is_follow_up"))
        if (
            follow_up
            and follow_up not in self.asked_questions
            and self.mode == "ai_only"
            and signal == "unclear"
            and not inj.flagged
            and not current_was_fu
            and not last_was_fu
            and len(self.turns) + 1 < MAX_QUESTIONS
        ):
            self._pending_follow_up = {
                "question": follow_up,
                "reason": f"Follow-up on turn {turn} to clarify technical depth.",
                "area": self._current_area,
                "project": self._current_project,
                "evidence": feedback_ev,
                "_is_follow_up": True,
            }

        self.turns.append({
            "turn": turn,
            "question": self.current_question,
            "was_override": self._current_was_override,
            "is_follow_up": current_was_fu,
            "project": self._current_project,
            "area": self._current_area,
            "word_count": word_count,
            "assessment": assessment,
            "signal": signal,
            "level": level,
            "answer_ev": ans_ev,
            "answer_eid": ans_eid,
            "injection_flagged": inj.flagged,
        })

        feedback: Dict[str, object] = {"assessment": assessment, "follow_up": follow_up}
        if feedback_ev:
            feedback["evidence"] = feedback_ev
        return feedback

    def _deterministic_record_feedback(self, turn: int, word_count: int, inj: object) -> Tuple[str, Optional[str]]:
        if getattr(inj, "flagged", False):
            rules = ", ".join(getattr(inj, "matched_rules", []))
            return (
                f"Turn {turn} recorded ({word_count} words); instruction-like text ({rules}) "
                f"was ignored as untrusted candidate input.",
                "Please explain the concrete implementation details and file behavior directly.",
            )
        return (
            f"Turn {turn} recorded ({word_count} words) against question '{self.current_question[:80]}'. "
            f"Pending semantic LLM scoring integration.",
            None,
        )

    def notes(self) -> Dict[str, List[Dict[str, object]]]:
        answered = any(bool(t.get("answer_ev")) for t in self.turns)
        verified_out: List[Dict[str, object]] = []
        contradicted_out: List[Dict[str, object]] = []
        unclear_out = list(self.note_ledger["unclear"])

        for target_list, source_list in (
            (verified_out, self.note_ledger["verified"]),
            (contradicted_out, self.note_ledger["contradicted"]),
        ):
            for note in source_list:
                evs = note.get("evidence", [])
                has_repo = any(e.get("type") in _REPO_EV_TYPES for e in evs)
                has_ans = any(e.get("type") == "answer" for e in evs)
                if has_repo and (has_ans or not answered):
                    target_list.append(note)
                else:
                    unclear_out.append(note)

        return {
            "verified": verified_out,
            "contradicted": contradicted_out,
            "unclear": unclear_out,
        }

    def report(self) -> Dict[str, object]:
        assert self.registry is not None and self.binder is not None
        llm_synthesis: Optional[Dict[str, object]] = None
        answered = any(bool(t.get("answer_ev")) for t in self.turns)

        if self._llm_active() and answered:
            projects_meta = [
                {
                    "name": p.name,
                    "repo": p.repo,
                    "build_status": p.build_status,
                    "is_multi_author": p.forensics.is_multi_author if p.forensics else False,
                    "total_commits": p.forensics.total_commits if p.forensics else 0,
                    "contradicted_claims": sum(1 for c in p.claims if c["status"] == "contradicted"),
                }
                for p in self.projects
            ]
            allowed: List[str] = []
            for p in self.projects:
                allowed.extend(self._project_eids.get(p.name, [])[:5])
            allowed.extend(self._jd_eids[:6])
            for t in self.turns:
                if t.get("answer_eid"):
                    allowed.append(str(t["answer_eid"]))
            allowed = list(dict.fromkeys(allowed))

            try:
                sys_p, usr_p, schema = build_report_synthesis_prompt(
                    projects_meta=projects_meta,
                    jd_requirements=[r.text for r in self.jd_reqs],
                    turns_meta=self.turns,
                    binder=self.binder,
                    allowed_ids=allowed,
                )
                llm_synthesis = self.llm_client.generate_json(sys_p, usr_p, schema)
            except Exception as exc:
                _log_stderr(f"report synthesis fallback: {exc}")
                llm_synthesis = None

        result = build_final_report(
            projects=self.projects,
            jd_reqs=self.jd_reqs,
            turns=self.turns,
            note_ledger=self.note_ledger,
            registry=self.registry,
            llm_synthesis=llm_synthesis,
            binder=self.binder,
        )
        if resource is not None:
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _log_stderr(f"peak memory: {peak_rss} (kilobytes on Linux, bytes on macOS)")
        return result

    def rank(self, job_description: Dict[str, str], reports: List[Dict[str, object]]) -> Dict[str, object]:
        return rank_candidates_deterministic(job_description["path"], reports)
