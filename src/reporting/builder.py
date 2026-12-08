"""Deterministic evidence-grounded final report assembly."""

from typing import Dict, List, Optional

from src.analysis.code_analyzer import JDRequirement, ProjectAnalysis
from src.evidence.registry import EvidenceRegistry


def _has_repo_and_answer(ev_list: List[Dict[str, object]], answered: bool) -> bool:
    has_repo = any(e.get("type") in ("code", "commit", "build") for e in ev_list)
    has_ans = any(e.get("type") == "answer" for e in ev_list)
    return has_repo and (has_ans or not answered)


def build_final_report(
    projects: List[ProjectAnalysis],
    jd_reqs: List[JDRequirement],
    turns: List[Dict[str, object]],
    note_ledger: Dict[str, List[Dict[str, object]]],
    registry: EvidenceRegistry,
) -> Dict[str, object]:
    """Assemble a strictly schema- and evidence-validated final report.

    In this deterministic foundation (pre-LLM integration), verdicts and skill
    levels remain conservative (`Inconclusive` / `null` when semantic answer
    evaluation is not yet active) so no genuine author is falsely accused.
    """
    answered = any(bool(t.get("answer_ev")) for t in turns)
    all_answer_evs = [t["answer_ev"] for t in turns if t.get("answer_ev") is not None]
    all_repo_evs: List[Dict[str, object]] = []
    for p in projects:
        all_repo_evs.extend(p.primary_code_evidence)

    project_verdicts: List[Dict[str, object]] = []
    heuristics: List[Dict[str, object]] = []
    for p in projects:
        if p.forensics:
            heuristics.extend(p.forensics.heuristics)
        ev = registry.filter_valid(list(p.primary_code_evidence) + all_answer_evs[:1])
        project_verdicts.append({
            "name": p.name,
            "repo": p.repo,
            "verdict": "Inconclusive",
            "evidence": ev,
        })

    # Conservative deterministic baseline: never accuse without corroborated semantic evaluation.
    overall_ev = registry.filter_valid(all_repo_evs[:2] + all_answer_evs[:2])
    no_level = {"level": None, "evidence": []}

    job_fit_entries: List[Dict[str, object]] = []
    for req in jd_reqs:
        jd_ev = registry.make_jd_evidence(req.quote)
        ev = [jd_ev] if jd_ev else []
        job_fit_entries.append({
            "requirement": req.text,
            "level": None,
            "evidence": ev,
        })

    contradicted_claims = sum(
        1 for p in projects for c in p.claims if c["status"] == "contradicted"
    )
    summary = (
        f"Deterministic forensics inspected {len(projects)} project(s) across {len(turns)} interview turn(s); "
        f"found {contradicted_claims} potential claim-vs-code discrepancy(ies) and {len(note_ledger['unclear'])} open item(s). "
        f"Verdict is Inconclusive and levels are null because semantic LLM answer evaluation is not yet attached (areas not semantically scored)."
    )

    return {
        "verdict": "Inconclusive",
        "evidence": overall_ev,
        "summary": summary,
        "projects": project_verdicts,
        "skills": {
            "ownership": dict(no_level),
            "understanding": dict(no_level),
            "design_reasoning": dict(no_level),
        },
        "job_fit": job_fit_entries,
        "heuristics": heuristics,
    }
