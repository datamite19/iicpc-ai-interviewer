"""Adaptive AI Interviewer Copilot implementing the 7 harness methods."""

import sys
import re
from time import monotonic
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import resource
except ImportError:  # Windows does not ship POSIX resource module
    resource = None

from src.analysis.code_analyzer import (
    JDRequirement,
    ProjectAnalysis,
    claim_category,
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
from src.llm.client import InterviewRuntime, LlamaCppClient, LocalLLMClient
from src.interview.assessment import Assessment, TurnScope, abstains, validate_observation
from src.llm.evidence_binder import executable_line, names_file, terms
from src.llm.evidence_binder import EvidenceBinder
from src.llm.prompts import (
    build_answer_eval_prompt,
    build_claim_verification_prompt,
    build_question_prompt,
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
        self.llm_client = llm_client if llm_client is not None else LlamaCppClient.from_env()
        self.runtime = InterviewRuntime(self.llm_client)
        self.observations: List[Assessment] = []
        self._current_req = None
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
        return self.runtime.available

    def start(
        self,
        resume: Dict[str, str],
        repos: List[Dict[str, str]],
        job_description: Dict[str, str],
        build_results: List[Dict[str, object]],
        mode: str,
    ) -> Dict[str, object]:
        self.runtime.begin(600)
        self.runtime.failures.clear()
        self.observations = []
        self._current_req = None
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
                if inspect_untrusted_text(u.path).flagged:
                    injection_sources.append(f"{repo_name}:{u.path}")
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
        self._current_project = ""
        self._pending_follow_up = None

        self.runtime.prepare()
        self._index_evidence_for_llm()
        if self._llm_active() and not self.injection_sources:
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
            f"{inj_note} {self.runtime.diagnostic()}"
        )

        return {"summary": summary, "projects": brief_projects, "plan": plan}

    def _index_evidence_for_llm(self) -> None:
        assert self.registry is not None and self.binder is not None
        self._project_eids = {}
        self._jd_eids = []

        for req in self.jd_reqs:
            jd_ev = self.registry.make_jd_evidence(req.quote)
            eid = self.binder.add(jd_ev, req.text, untrusted=True)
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
                            return f"commit {sha[:10]} in {repo}: {cm['subject']}"
            return f"commit {sha[:10]} in {repo}"
        if kind in ("build", "resume", "job_description", "answer"):
            return str(ev.get("quote", f"{kind} evidence"))
        return str(ev)

    def _refine_claims_with_llm(self, matched_projects: Sequence[object]) -> None:
        assert self.llm_client is not None and self.binder is not None and self.registry is not None
        claims_by_name = {rp.name: rp.claims for rp in matched_projects}
        for p in self.projects:
            if monotonic() >= self.runtime.deadline or not self.runtime.available:
                break
            if p.repo is None or not p.claims:
                continue
            raw_claims = claims_by_name.get(p.name, [])
            allowed = self._project_eids.get(p.name, [])[:12]
            if (not raw_claims or not allowed
                    or inspect_untrusted_text(p.name + " " + " ".join(t for t, _ in raw_claims)).flagged):
                continue
            try:
                sys_p, usr_p, schema = build_claim_verification_prompt(
                    p.name, raw_claims, self.binder, allowed
                )
                out = self.runtime.generate(sys_p, usr_p, schema)
            except Exception as exc:
                self.runtime.failed("claims", exc)
                continue

            if any(not set(c["evidence_ids"]).issubset(allowed) for c in out["claims"]):
                self.runtime.failed("claims", ValueError("outside project"))
                continue
            by_id = {str(item["id"]): item for item in out.get("claims", []) if isinstance(item, dict)}
            refined: List[Dict[str, object]] = []
            for idx, (clean_claim, resume_quote) in enumerate(raw_claims, 1):
                cid = f"C{idx}"
                entry = by_id.get(cid)
                original = p.claims[idx - 1]
                if entry is None:
                    refined.append(original)
                    continue
                r_ev = self.registry.make_resume_evidence(resume_quote)
                bound_ev = self.binder.resolve_scoped(entry.get("evidence_ids", []), allowed)
                status = original["status"]
                # Preserve deterministic repository proof when retaining a
                # prior decisive status. Model-returned resume citations alone
                # must never replace it.
                prior_decisive_evidence = (
                    original.get("evidence", [])
                    if status in ("verified", "contradicted") else []
                )
                combined = self.registry.filter_valid(
                    prior_decisive_evidence + ([r_ev] if r_ev else []) + bound_ev
                )
                model_status = str(entry.get("status", "unverifiable"))
                # The model can provide a semantic judgment, but it cannot
                # override category-specific evidence requirements.
                category_evidence = bool(bound_ev) and self._claim_has_category_evidence(clean_claim, p, bound_ev)
                if model_status == "verified" and status != "contradicted":
                    if (claim_category(clean_claim) == "execution" and p.build
                            and (p.build.build_exit_code != 0
                                 or (re.search(r"\b(run|ran|executed)\b", clean_claim, re.I)
                                     and p.build.run_passed is not True))):
                        category_evidence = False
                    if category_evidence:
                        status = "verified"
                    else:
                        status = "unverifiable"
                elif model_status == "contradicted" and status == "contradicted":
                    status = "contradicted"
                elif (model_status == "contradicted" and status == "unverifiable" and category_evidence
                      and claim_category(clean_claim) != "ownership"):
                    # Direction is the semantic model's judgment; this gate
                    # only admits a contradiction when its citation is exact,
                    # scoped and suitable for this category.
                    status = "contradicted"
                if status in ("verified", "contradicted") and not any(
                    ev.get("type") in _REPO_EV_TYPES and ev.get("repo") == p.repo
                    for ev in combined
                ):
                    status = "unverifiable"
                refined.append({"claim": clean_claim, "status": status, "evidence": combined})
            p.claims = refined

    def _claim_has_category_evidence(self, claim: str, project: ProjectAnalysis,
                                     evidence: Sequence[Dict[str, object]]) -> bool:
        """Validate model judgment against claim type and precise scoped spans."""
        assert self.registry is not None
        category = claim_category(claim)
        if category == "quantitative":
            return False
        if category == "ownership":
            if not project.forensics:
                return False
            for code in evidence:
                if code.get("type") != "code" or code.get("repo") != project.repo:
                    continue
                path = str(code.get("path", ""))
                if path not in project.forensics.candidate_files:
                    continue
                lines = self.registry.read_blob(project.repo, path).splitlines()[
                    int(code["start_line"]) - 1:int(code["end_line"])]
                if not any(executable_line(line) and terms(claim) & terms(line) for line in lines):
                    continue
                for commit_ev in evidence:
                    if commit_ev.get("type") != "commit" or commit_ev.get("repo") != project.repo:
                        continue
                    matching = next((cm for cm in project.forensics.commit_messages
                                     if str(cm["sha"]).startswith(str(commit_ev["commit"]))), None)
                    if matching and matching["matched_identity"] and path in matching["paths"]:
                        return True
            return False
        if category == "testing":
            if not project.build or project.build.observed_test_count is None:
                return False
            claimed = re.search(r"\b(\d+)\s+(?:[A-Za-z0-9_.-]+\s+){0,2}tests?\b", claim, re.I)
            if not claimed or int(claimed.group(1)) != project.build.observed_test_count:
                return False
            direct_result = False
            for ev in evidence:
                quote = ev.get("quote")
                if ev.get("type") != "build" or ev.get("repo") != project.repo or not isinstance(quote, str):
                    continue
                if (re.search(r"\bRan\s+\d+\s+tests?\b|\b\d+\s+(?:passed|failed)\b|#\s*pass\s+\d+", quote, re.I)
                        and any(quote in txt for txt in self.registry.build_texts_raw(project.repo))):
                    direct_result = True
            claims_success = bool(re.search(r"\b(all|passed|successful|passing)\b", claim, re.I))
            return direct_result and not (
                project.build.observed_test_failures and claims_success
            )
        if category == "execution":
            if not project.build:
                return False
            if re.search(r"\b(deployed|deployment)\b", claim, re.I):
                return False
            return any(e.get("type") == "build" and e.get("repo") == project.repo
                       and isinstance(e.get("quote"), str)
                       and re.search(r"\b(success|successful|complete|completed|built|failed|error|exit code)\b",
                                     e["quote"], re.I)
                       and any(e["quote"] in txt for txt in self.registry.build_texts_raw(project.repo))
                       for e in evidence)
        relevant = []
        for ev in evidence:
            if ev.get("type") != "code" or ev.get("repo") != project.repo:
                continue
            unit = next((u for u in project.code_units if u.path == ev.get("path")), None)
            expected = "config_build" if category == "technology" else "source"
            if not unit or unit.category != expected:
                continue
            lines = self.registry.read_blob(project.repo, unit.path).splitlines()
            span = lines[int(ev["start_line"]) - 1:int(ev["end_line"])]
            for line in span:
                if executable_line(line) and terms(claim) & terms(line):
                    relevant.append(line)
        if category == "algorithm":
            joined = " ".join(relevant).lower()
            cues = (("fixed", "step"), ("seed", "random"), ("seed", "replay"),
                    ("accumulator", "step"), ("timestep", "step"))
            return any(all(cue in joined for cue in pair) for pair in cues)
        if category in ("technology", "feature", "architecture"):
            return bool(relevant)
        return False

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
                    "question": f"Why did you choose the current design in {p.name}, and what would break first if load or input size grew substantially?",
                    "reason": "Levels 3 and 4 check: probes architectural trade-offs and adaptation under new constraints.",
                    "evidence": p.primary_code_evidence,
                })

            self.note_ledger["unclear"].append({
                "text": f"Candidate authorship and depth of understanding for {p.name} await interview verification.",
                "evidence": p.primary_code_evidence,
            })

        # Queue requirements in JD order. The harness turn budget limits actual coverage.
        if self.jd_reqs and self.projects:
            for req_idx, req in enumerate(self.jd_reqs):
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
                    "_requirement": req_idx,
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
            if inspect_untrusted_text(q_one).flagged:
                continue
            if q_one and q_one not in seen_q:
                seen_q.add(q_one)
                item["question"] = q_one
                item["reason"] = _one_line(str(item["reason"]))
                deduped.append(item)
        self.question_queue = deduped

    def _should_stop_ai_only(self) -> bool:
        if self.mode != "ai_only":
            return False
        if len(self.asked_questions) >= MAX_QUESTIONS:
            return True
        if any(a.outcome in ("unknown", "insufficient", "partial", "incorrect", "fallback")
               for a in self.observations):
            return False
        supported = [a for a in self.observations if a.signal in ("verified", "contradicted")]
        areas = {a.scope.area for a in supported}
        projects = {a.scope.project for a in supported}
        return (set(_ALL_AREAS).issubset(areas)
                and all(p.name in projects for p in self.projects)
                and all(any(a.scope.requirement == i for a in supported) for i in range(len(self.jd_reqs))))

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
        discussed = {a.scope.project for a in self.observations}
        for item in self.question_queue:
            if item.get("project") not in discussed:
                return item
        return self.question_queue[0]

    def _infer_project_and_area(self, question: str) -> Tuple[str, str]:
        q_low = question.lower()
        # An override has no implicit link to the previously suggested repository.
        named = [p for p in self.projects if any(
            re.search(r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)", q_low)
            for alias in (p.name, p.repo) if alias
        )]
        explicit_files = [p for p in self.projects if any(names_file(question, u.path) for u in p.code_units)]
        matches = named or explicit_files
        if named and explicit_files:
            matches = [p for p in named if p in explicit_files]
        if not matches and not named and not explicit_files and len(self.projects) == 1:
            matches = self.projects
        project = matches[0].name if len(matches) == 1 else ""
        if re.search(r"\b(ownership|authorship|authors?|commit\w*|teammates?|yourself|you (?:write|wrote|personally|implement))\b", q_low):
            area = "ownership"
        elif re.search(r"\b(job|role|requirements?|experience with)\b", q_low):
            area = "job_fit"
        elif re.search(r"\b(trade.?offs?|why|choose|adapt\w*|extend\w*|instead|constraint\w*|would|scale)\b", q_low):
            area = "design_reasoning"
        else:
            area = "understanding"
        return project, area

    def suggest(self) -> Dict[str, object]:
        self.runtime.begin()
        turn_num = len(self.asked_questions) + 1
        if turn_num > MAX_QUESTIONS:
            return {"question": None, "reason": "The maximum limit of 10 questions has been reached."}

        if len(self.asked_questions) >= MAX_QUESTIONS:
            return {"question": None, "reason": "The maximum limit of 10 questions has been reached."}
        if self._should_stop_ai_only():
            return {
                "question": None,
                "reason": "Sufficient evidence has been collected across all four rubric areas and projects.",
            }

        if self._pending_follow_up is not None:
            fu = self._pending_follow_up
            self._pending_follow_up = None
            remaining = MAX_QUESTIONS - len(self.turns)
            # Leave room for each uncovered area and each unasked project.
            unasked = {p.name for p in self.projects} - {a.scope.project for a in self.observations}
            needed = len(set(_ALL_AREAS) - self.covered_areas) + len(unasked)
            if remaining > needed and fu["question"] not in self.asked_questions:
                self.current_suggestion = fu
                return self._format_suggestion(fu)

        candidate_q = self._pick_next_queue_item()
        if candidate_q is None:
            # A null LLM recommendation is not authoritative. Continue with a
            # deterministic uncovered project/area probe when one is possible.
            candidate_q = self._fallback_coverage_question()
        if candidate_q is None:
            return {
                "question": None,
                "reason": "All planned verification areas and project probes have been covered.",
            }

        # Optional LLM refinement for context-aware question generation
        if (self._llm_active() and self.binder is not None and candidate_q["area"] != "job_fit"
                and not self.injection_sources):
            proj_name = str(candidate_q.get("project", ""))
            allowed = list(self._project_eids.get(proj_name, []))[:12]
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
                    out = self.runtime.generate(sys_p, usr_p, schema)
                    q_raw = out.get("question")
                    if q_raw is not None:
                        q_line = _one_line(str(q_raw))
                        r_line = _one_line(str(out.get("reason", candidate_q["reason"])))
                        ev = self.binder.resolve_scoped(out.get("evidence_ids", []), allowed) or candidate_q.get("evidence", [])
                        if (q_line and q_line not in self.asked_questions
                                and not inspect_untrusted_text(q_line + " " + r_line).flagged
                                and not any(p.name != proj_name and p.name.lower() in q_line.lower() for p in self.projects)
                                and (terms(q_line) & terms(candidate_q["question"]) or proj_name.lower() in q_line.lower())):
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
                    self.runtime.failed("suggest", exc)

        self.current_suggestion = candidate_q
        return self._format_suggestion(candidate_q)

    def _fallback_coverage_question(self) -> Optional[Dict[str, object]]:
        remaining_projects = [p for p in self.projects
                              if p.name not in {a.scope.project for a in self.observations}]
        if remaining_projects:
            p = remaining_projects[0]
            return {"area": "understanding", "project": p.name,
                    "question": f"Walk through one core implementation path in {p.name} and identify the code that performs it.",
                    "reason": "Deterministic project coverage probe; semantic recommendation was empty.",
                    "evidence": p.primary_code_evidence}
        uncovered = [area for area in _ALL_AREAS if area not in self.covered_areas]
        unasked_requirements = [
            i for i in range(len(self.jd_reqs))
            if not any(a.scope.requirement == i for a in self.observations)
        ]
        if unasked_requirements and self.projects:
            index = unasked_requirements[0]
            req = self.jd_reqs[index]
            p = max(self.projects, key=lambda item: (item.relevance_score, item.name))
            return {"area": "job_fit", "project": p.name,
                    "question": f"How does your work in {p.name} demonstrate '{req.text[:100]}'?",
                    "reason": "Deterministic uncovered job requirement probe.",
                    "evidence": p.primary_code_evidence, "_requirement": index}
        if uncovered and self.projects:
            area = uncovered[0]
            p = self.projects[0]
            question = {
                "ownership": f"Which specific part of {p.name} did you personally implement, and how can we verify the boundary?",
                "understanding": f"Explain one concrete execution path in {p.name} from input to output.",
                "design_reasoning": f"What trade-off shaped the design of {p.name}, and how would you adapt it under a new constraint?",
                "job_fit": None,
            }.get(area)
            if question:
                return {"area": area, "project": p.name, "question": question,
                        "reason": "Deterministic uncovered rubric area probe.",
                        "evidence": p.primary_code_evidence}
        uncertain = [a for a in self.observations
                     if a.outcome in ("unknown", "insufficient", "partial", "fallback")]
        if uncertain:
            prior = uncertain[-1]
            project = next((p for p in self.projects if p.name == prior.scope.project), None)
            if project:
                probes = [
                    f"Can you clarify the specific implementation step in {project.name} that answers: {prior.scope.question[:110]}",
                    f"Which function or test in {project.name} would you use to demonstrate your answer, and what does it do?",
                    f"What additional evidence or detail would resolve the uncertainty about your answer for {project.name}?",
                ]
                question = next((q for q in probes if q not in self.asked_questions), None)
                if question:
                    return {"area": prior.scope.area, "project": project.name,
                            "question": question,
                            "reason": "Deterministic clarification probe for an unresolved or uncertain answer.",
                            "evidence": project.primary_code_evidence,
                            "_requirement": prior.scope.requirement}
        return None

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
        if len(self.asked_questions) != len(self.turns):
            raise ValueError("record the outstanding answer before asking another question")
        if len(self.asked_questions) >= MAX_QUESTIONS:
            raise ValueError("question limit reached")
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

        self._current_req = None
        if self._current_area == "job_fit":
            if matched_suggestion:
                self._current_req = queue_item.get("_requirement")
            else:
                matched = [i for i, req in enumerate(self.jd_reqs) if req.text.lower() in q_norm.lower()]
                if len(matched) == 1:
                    self._current_req = matched[0]
        self.covered_areas.add(self._current_area)
        return {}

    def _evaluate(self, scope, project, requirement):
        """Model observations are tentative until scoped to this exact question and repository."""
        recent = [
            f"Turn {a.scope.turn}: {a.scope.question[:140]} | {a.scope.answer[:240]} | {a.outcome}"
            for a in self.observations if a.scope.project == scope.project and a.outcome != "blocked"
        ]
        prompt = build_answer_eval_prompt(
            scope.turn, scope.question, scope.answer, scope.project, scope.area,
            self.binder, scope.allowed, self.mode, history="\n".join(recent)[-1100:],
        )
        raw = self.runtime.generate(*prompt)
        if raw["injection_detected"]:
            return Assessment(scope, "blocked", "Untrusted instruction detected. Scoring withheld.", ())
        if raw["outcome"] in ("unknown", "insufficient"):
            if raw["demonstration"] != "none" or raw["contribution"] != "unspecified" or raw["reasoning_quotes"]:
                raise ValueError("contradictory observation")
            if raw["code_quote"] or raw["answer_quote"]:
                raise ValueError("citations supplied for an unsupported judgment")
            # An abstention cannot receive a rubric level or ownership credit.
            # Allowed, structurally valid IDs are redundant, so discard them
            # only after proving every reference belongs to this exact scope.
            redundant_ids = list(raw["evidence_ids"])
            if redundant_ids:
                self.binder.resolve_scoped(redundant_ids, scope.allowed)
                self.runtime.normalizations.append({
                    "type": "allowed_abstention_citations_removed",
                    "turn": scope.turn,
                    "outcome": raw["outcome"],
                    "evidence_ids": redundant_ids,
                    "reason": "validated unknown/insufficient assessment has no quotes or technical claim",
                })
            return Assessment(scope, raw["outcome"], "Insufficient support for a technical judgment.", ())
        return validate_observation(scope, raw, self.binder, project, requirement)

    def record(self, candidate_answer: str) -> Dict[str, object]:
        assert self.registry is not None and self.binder is not None
        self.runtime.begin()
        turn = len(self.turns) + 1
        if turn > MAX_QUESTIONS or len(self.asked_questions) != turn:
            raise ValueError("record requires an unanswered question within the interview limit")
        self.registry.record_answer(turn, candidate_answer)
        answer = self.registry.make_answer_evidence(turn, candidate_answer)
        proj = next((p for p in self.projects if p.name == self._current_project), None)
        req = self.jd_reqs[self._current_req] if self._current_req is not None else None
        injection = any(inspect_untrusted_text(s).flagged for s in (
            candidate_answer, self.current_question, self._current_project, req.text if req else "",
            proj.repo if proj and proj.repo else "",
        ))
        allowed = []
        if (self._llm_active() and proj and answer and not injection and not abstains(candidate_answer)
                and len(candidate_answer) <= 6000 and len(self.current_question) <= 1200):
            try:
                allowed = self.binder.answer_sources(
                    proj, self.current_question, candidate_answer, req, self._current_area, self.runtime.deadline
                )
            except TimeoutError as exc:
                self.runtime.failed(f"retrieval turn {turn}", exc)
                allowed = []
            if req:
                allowed.append(self.binder.add(self.registry.make_jd_evidence(req.quote), req.text))
            allowed.append(self.binder.add(answer, candidate_answer))

        scope = TurnScope(self.registry, turn, self.current_question, candidate_answer,
                          self._current_project, proj.repo if proj else None, self._current_area,
                          self._current_req, tuple(i for i in allowed if i))
        if injection:
            observation = Assessment(scope, "blocked", "Untrusted instruction detected. Scoring withheld.", ())
        elif not candidate_answer.strip():
            observation = Assessment(scope, "empty", "No answer was supplied.", ())
        elif abstains(candidate_answer):
            observation = Assessment(scope, "unknown", "Candidate explicitly reported uncertainty.", ())
        elif len(candidate_answer) > 6000 or len(scope.question) > 1200:
            observation = Assessment(scope, "insufficient", "Input exceeds the evaluation context budget.", ())
        elif not self._llm_active():
            observation = Assessment(scope, "fallback", self.runtime.diagnostic() + " Technical accuracy unassessed.", ())
        elif (not proj or not self.binder.ids_of_types(["code"], scope.allowed)
              or (scope.area == "job_fit" and req is None)):
            observation = Assessment(scope, "insufficient", "Missing an unambiguous project, source span or requirement.", ())
        else:
            try:
                observation = self._evaluate(scope, proj, req)
            except Exception as exc:
                self.runtime.failed(f"turn {turn}", exc)
                observation = Assessment(
                    scope, "fallback", "Semantic assessment rejected. " + self.runtime.diagnostic(), ()
                )

        self.observations.append(observation)
        signal = observation.signal
        evidence = list(observation.evidence)
        if not evidence and answer:
            evidence = [answer]
        assessment = f"{observation.outcome.capitalize()}: {observation.explanation}"
        follow_up = observation.follow_up
        if observation.level is None or observation.outcome == "partial":
            follow_up = follow_up or "Which specific function or test demonstrates that behavior, and how?"
        self.note_ledger[signal].append({
            "text": f"Turn {turn} ({scope.project or 'unresolved project'}, {scope.area}): {assessment}",
            "evidence": evidence,
        })
        current_was_fu = bool(self.current_suggestion and self.current_suggestion.get("_is_follow_up"))
        if (follow_up and follow_up not in self.asked_questions and self.mode == "ai_only"
                and signal == "unclear" and not current_was_fu and observation.outcome != "blocked"
                and turn < MAX_QUESTIONS and scope.project
                and not inspect_untrusted_text(follow_up).flagged):
            self._pending_follow_up = {
                "question": follow_up, "reason": f"Clarify the missing evidence from turn {turn}.",
                "area": scope.area, "project": scope.project, "_requirement": scope.requirement,
                "evidence": evidence, "_is_follow_up": True,
            }
        self.turns.append({
            "turn": turn, "question": scope.question, "was_override": self._current_was_override,
            "is_follow_up": current_was_fu, "project": scope.project, "area": scope.area,
            "assessment": assessment if observation.outcome != "blocked" else "Untrusted input omitted.",
            "signal": signal, "answer_ev": answer,
        })
        return {"assessment": assessment, "follow_up": follow_up, "evidence": evidence}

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

    def _evaluation_summary(self) -> str:
        evaluated = sum(bool(a.evidence) for a in self.observations)
        return (f"{self.runtime.diagnostic()} {evaluated}/{len(self.observations)} turn(s) "
                "had a validated technical judgment.")

    def report(self) -> Dict[str, object]:
        assert self.registry is not None and self.binder is not None
        result = build_final_report(
            self.projects, self.jd_reqs, self.observations, self.registry,
            self._evaluation_summary(),
        )
        if resource is not None:
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _log_stderr(f"peak memory: {peak_rss} (kilobytes on Linux, bytes on macOS)")
        return result

    def rank(self, job_description: Dict[str, str], reports: List[Dict[str, object]]) -> Dict[str, object]:
        return rank_candidates_deterministic(job_description["path"], reports)
