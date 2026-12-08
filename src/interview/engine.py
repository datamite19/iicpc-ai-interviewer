"""Deterministic-foundation Copilot implementing the 7 harness methods."""

from typing import Dict, List, Optional

from src.analysis.code_analyzer import (
    JDRequirement,
    ProjectAnalysis,
    analyze_project_code,
    extract_jd_requirements,
    match_resume_projects,
)
from src.evidence.registry import EvidenceRegistry, normalize_whitespace, read_utf8_text
from src.forensics.repo_forensics import (
    analyze_build_log,
    analyze_repo_git,
    extract_candidate_identity,
)
from src.ranking.ranker import rank_candidates_deterministic
from src.reporting.builder import build_final_report
from src.security.sanitizer import inspect_untrusted_text


MAX_QUESTIONS = 10


class AIInterviewerCopilot:
    """Harness-compatible AI Interviewer (deterministic foundation; LLM hook ready)."""

    def __init__(self) -> None:
        self.mode: str = "copilot"
        self.registry: Optional[EvidenceRegistry] = None
        self.jd_reqs: List[JDRequirement] = []
        self.projects: List[ProjectAnalysis] = []
        self.question_queue: List[Dict[str, object]] = []
        self.asked_questions: List[str] = []
        self.current_question: str = ""
        self.current_suggestion: Optional[Dict[str, object]] = None
        self.turns: List[Dict[str, object]] = []
        self.note_ledger: Dict[str, List[Dict[str, object]]] = {
            "verified": [],
            "contradicted": [],
            "unclear": [],
        }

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

        identity = extract_candidate_identity(resume_text, repos)
        self.jd_reqs = extract_jd_requirements(jd_text)
        matched_projects = match_resume_projects(resume_text, repos)
        builds_by_repo = {str(br["repo"]): br for br in build_results}

        analyses: List[ProjectAnalysis] = []
        for rp in matched_projects:
            repo_name = rp.repo or ""
            repo_path = self.registry.repo_paths[repo_name]
            forensics = analyze_repo_git(repo_name, repo_path, identity)
            build_info = (
                analyze_build_log(builds_by_repo[repo_name], self.registry)
                if repo_name in builds_by_repo
                else None
            )
            analyses.append(analyze_project_code(rp, forensics, build_info, self.jd_reqs, self.registry))

        # Sort projects by JD relevance descending (ties preserve deterministic repo order)
        analyses.sort(key=lambda p: (-p.relevance_score, p.name))
        self.projects = analyses
        self.turns = []
        self.asked_questions = []
        self.current_question = ""
        self.current_suggestion = None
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

        inj_resume = inspect_untrusted_text(resume_text)
        inj_note = " (prompt-injection pattern flagged in untrusted input)" if inj_resume.flagged else ""
        summary = (
            f"Prepared {len(self.projects)} project(s) ordered by JD relevance against {len(self.jd_reqs)} JD requirement(s)."
            f"{inj_note} Grounded in verified git, code, and build evidence."
        )

        return {"summary": summary, "projects": brief_projects, "plan": plan}

    def _build_initial_notes_and_plan(self) -> None:
        self.note_ledger = {"verified": [], "contradicted": [], "unclear": []}
        queue: List[Dict[str, object]] = []

        for p in self.projects:
            if p.forensics and p.forensics.is_multi_author:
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
                    queue.append({
                        "area": "ownership",
                        "project": p.name,
                        "question": f"Your resume mentions '{str(claim['claim'])[:80]}' for {p.name}; can you point to where that is implemented in the code?",
                        "reason": "Resume claim appears only as an unchecked TODO or lacks implementation in source files.",
                        "evidence": claim["evidence"],
                    })

            if p.forensics and p.forensics.total_commits < 3:
                queue.append({
                    "area": "ownership",
                    "project": p.name,
                    "question": f"{p.name} has {p.forensics.total_commits} commit(s) on main; how did you develop and version-control it?",
                    "reason": "Low commit count on main; probes development workflow without assuming dishonesty.",
                    "evidence": p.primary_code_evidence,
                })

            src_units = [u for u in p.code_units if u.category == "source" and u.line_count > 0]
            target_file = src_units[0].path if src_units else (p.code_units[0].path if p.code_units else "main")
            queue.append({
                "area": "understanding",
                "project": p.name,
                "question": f"Walk through what happens step by step in {target_file} when {p.name} handles its core workflow.",
                "reason": "Level 2 check: verifies concrete how-it-works comprehension against source code.",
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

        if self.jd_reqs and self.projects:
            top_proj = self.projects[0]
            top_req = self.jd_reqs[0]
            jd_ev = self.registry.make_jd_evidence(top_req.quote)
            ev = self.registry.filter_valid(([jd_ev] if jd_ev else []) + top_proj.primary_code_evidence)
            queue.append({
                "area": "job_fit",
                "project": top_proj.name,
                "question": f"How does your work in {top_proj.name} demonstrate experience with '{top_req.text[:80]}'?",
                "reason": "Directly maps the highest-relevance project to a primary job description requirement.",
                "evidence": ev,
            })

        # Deduplicate while preserving deterministic priority order
        seen_q = set()
        deduped: List[Dict[str, object]] = []
        for item in queue:
            q_one = " ".join(str(item["question"]).splitlines()).strip()
            if q_one not in seen_q:
                seen_q.add(q_one)
                item["question"] = q_one
                item["reason"] = " ".join(str(item["reason"]).splitlines()).strip()
                deduped.append(item)
        self.question_queue = deduped[:MAX_QUESTIONS]

    def suggest(self) -> Dict[str, object]:
        turn_num = len(self.turns) + 1
        if turn_num > MAX_QUESTIONS:
            return {"question": None, "reason": "The maximum limit of 10 questions has been reached."}

        while self.question_queue:
            candidate_q = self.question_queue[0]
            if candidate_q["question"] in self.asked_questions:
                self.question_queue.pop(0)
                continue
            self.current_suggestion = candidate_q
            reply: Dict[str, object] = {
                "question": candidate_q["question"],
                "reason": candidate_q["reason"],
                "area": candidate_q["area"],
            }
            if candidate_q.get("project"):
                reply["project"] = candidate_q["project"]
            if candidate_q.get("evidence"):
                reply["evidence"] = candidate_q["evidence"]
            return reply

        return {
            "question": None,
            "reason": "All planned verification areas and project probes have been covered.",
        }

    def asked(self, question: str) -> Dict[str, object]:
        self.current_question = normalize_whitespace(question)
        self.asked_questions.append(self.current_question)
        if self.question_queue and self.current_suggestion is self.question_queue[0]:
            self.question_queue.pop(0)
        return {}

    def record(self, candidate_answer: str) -> Dict[str, object]:
        assert self.registry is not None
        turn = len(self.turns) + 1
        self.registry.record_answer(turn, candidate_answer)
        ans_ev = self.registry.make_answer_evidence(turn)
        inj = inspect_untrusted_text(candidate_answer)

        words = [w for w in normalize_whitespace(candidate_answer).split(" ") if w]
        word_count = len(words)

        if word_count == 0:
            assessment = f"Turn {turn} received an empty answer to '{self.current_question[:80]}'."
            follow_up: Optional[str] = "No answer was provided; could you explain your approach to that part of the project?"
        elif inj.flagged:
            assessment = (
                f"Turn {turn} recorded ({word_count} words); instruction-like text ({', '.join(inj.matched_rules)}) "
                f"was ignored as untrusted candidate input."
            )
            follow_up = "Please explain the concrete implementation details and file behavior directly."
        else:
            assessment = (
                f"Turn {turn} recorded ({word_count} words) against question '{self.current_question[:80]}'. "
                f"Pending semantic LLM scoring integration."
            )
            follow_up = None

        self.turns.append({
            "turn": turn,
            "question": self.current_question,
            "word_count": word_count,
            "answer_ev": ans_ev,
            "injection_flagged": inj.flagged,
        })

        self.note_ledger["unclear"].append({
            "text": f"Turn {turn} answered ({word_count} words) for '{self.current_question[:70]}'; awaiting semantic rubric scoring.",
            "evidence": [ans_ev] if ans_ev else [],
        })

        feedback: Dict[str, object] = {"assessment": assessment, "follow_up": follow_up}
        if ans_ev is not None:
            feedback["evidence"] = [ans_ev]
        return feedback

    def notes(self) -> Dict[str, List[Dict[str, object]]]:
        return {
            "verified": list(self.note_ledger["verified"]),
            "contradicted": list(self.note_ledger["contradicted"]),
            "unclear": list(self.note_ledger["unclear"]),
        }

    def report(self) -> Dict[str, object]:
        assert self.registry is not None
        return build_final_report(
            projects=self.projects,
            jd_reqs=self.jd_reqs,
            turns=self.turns,
            note_ledger=self.note_ledger,
            registry=self.registry,
        )

    def rank(self, job_description: Dict[str, str], reports: List[Dict[str, object]]) -> Dict[str, object]:
        return rank_candidates_deterministic(job_description["path"], reports)
