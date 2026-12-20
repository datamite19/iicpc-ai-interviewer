"""Evidence-grounded final report assembly with deterministic guardrails."""

from typing import Dict, List, Optional, Tuple

from src.analysis.code_analyzer import JDRequirement, ProjectAnalysis
from src.evidence.registry import EvidenceRegistry
from src.llm.evidence_binder import EvidenceBinder


_SKILL_AREAS = ("ownership", "understanding", "design_reasoning")
_VERDICTS = ("Author", "Not Author", "Inconclusive")


def _has_required_evidence(
    ev_list: List[Dict[str, object]],
    answered: bool,
) -> bool:
    has_repo = any(e.get("type") in ("code", "commit", "build") for e in ev_list)
    has_ans = any(e.get("type") == "answer" for e in ev_list)
    return has_repo and has_ans if answered else False


def _guard_verdict(
    verdict: object,
    ev_list: List[Dict[str, object]],
    answered: bool,
) -> Tuple[str, bool]:
    """Allow Author/Not Author only when backed by repo + answer evidence."""
    v = str(verdict) if verdict in _VERDICTS else "Inconclusive"
    if v != "Inconclusive" and not _has_required_evidence(ev_list, answered):
        return "Inconclusive", True
    return v, False


def _guard_level(
    level: object,
    ev_list: List[Dict[str, object]],
    answered: bool,
) -> Tuple[Optional[int], bool]:
    """Allow levels 1-4 only when backed by repo + answer evidence."""
    if isinstance(level, int) and not isinstance(level, bool) and 1 <= level <= 4:
        if not _has_required_evidence(ev_list, answered):
            return None, True
        return level, False
    return None, False


def build_final_report(
    projects: List[ProjectAnalysis],
    jd_reqs: List[JDRequirement],
    turns: List[Dict[str, object]],
    note_ledger: Dict[str, List[Dict[str, object]]],
    registry: EvidenceRegistry,
    llm_synthesis: Optional[Dict[str, object]] = None,
    binder: Optional[EvidenceBinder] = None,
) -> Dict[str, object]:
    """Assemble a strictly schema- and evidence-validated final report.

    When `llm_synthesis` is absent, verdicts remain conservative (`Inconclusive`)
    and levels remain `None` so no genuine author is falsely accused. When
    `llm_synthesis` and `binder` are provided, every claim, verdict, and level
    is bound through `EvidenceBinder` and downgraded if repository + answer
    evidence is missing or no interview answer was recorded.
    """
    answered = any(bool(t.get("answer_ev")) for t in turns)
    all_answer_evs = [t["answer_ev"] for t in turns if t.get("answer_ev") is not None]
    all_repo_evs: List[Dict[str, object]] = []
    heuristics: List[Dict[str, object]] = []
    for p in projects:
        all_repo_evs.extend(p.primary_code_evidence)
        if p.forensics:
            heuristics.extend(p.forensics.heuristics)

    downgrades = 0
    llm_proj_by_name: Dict[str, Dict[str, object]] = {}
    llm_skills: Dict[str, Dict[str, object]] = {}
    llm_jf_by_id: Dict[str, Dict[str, object]] = {}
    use_llm = llm_synthesis is not None and binder is not None

    if use_llm:
        assert llm_synthesis is not None
        for entry in llm_synthesis.get("projects", []) if isinstance(llm_synthesis.get("projects"), list) else []:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                llm_proj_by_name[entry["name"]] = entry
        raw_skills = llm_synthesis.get("skills")
        if isinstance(raw_skills, dict):
            llm_skills = raw_skills
        for entry in llm_synthesis.get("job_fit", []) if isinstance(llm_synthesis.get("job_fit"), list) else []:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                llm_jf_by_id[entry["id"]] = entry

    project_verdicts: List[Dict[str, object]] = []
    for p in projects:
        fallback_ev = registry.filter_valid(list(p.primary_code_evidence) + all_answer_evs[:1])
        if use_llm and p.name in llm_proj_by_name:
            assert binder is not None
            entry = llm_proj_by_name[p.name]
            bound_ev = binder.resolve(entry.get("evidence_ids", []))
            verdict, was_downgraded = _guard_verdict(entry.get("verdict"), bound_ev, answered)
            if was_downgraded:
                downgrades += 1
            ev = bound_ev if bound_ev else fallback_ev
        else:
            ev = fallback_ev
            verdict = "Inconclusive"
        project_verdicts.append({
            "name": p.name,
            "repo": p.repo,
            "verdict": verdict,
            "evidence": ev,
        })

    if use_llm:
        assert llm_synthesis is not None and binder is not None
        bound_overall = binder.resolve(llm_synthesis.get("evidence_ids", []))
        overall_verdict, was_downgraded = _guard_verdict(llm_synthesis.get("verdict"), bound_overall, answered)
        if was_downgraded:
            downgrades += 1
        overall_ev = bound_overall if bound_overall else registry.filter_valid(all_repo_evs[:2] + all_answer_evs[:2])
    else:
        overall_ev = registry.filter_valid(all_repo_evs[:2] + all_answer_evs[:2])
        overall_verdict = "Inconclusive"

    skills_out: Dict[str, Dict[str, object]] = {}
    for area in _SKILL_AREAS:
        if use_llm and isinstance(llm_skills.get(area), dict):
            assert binder is not None
            s_entry = llm_skills[area]
            s_ev = binder.resolve(s_entry.get("evidence_ids", []))
            lvl, was_downgraded = _guard_level(s_entry.get("level"), s_ev, answered)
            if was_downgraded:
                downgrades += 1
            skills_out[area] = {"level": lvl, "evidence": s_ev if lvl is not None else []}
        else:
            skills_out[area] = {"level": None, "evidence": []}

    job_fit_entries: List[Dict[str, object]] = []
    for idx, req in enumerate(jd_reqs, 1):
        jd_ev = registry.make_jd_evidence(req.quote)
        base_ev = [jd_ev] if jd_ev else []
        rid = f"R{idx}"
        if use_llm and rid in llm_jf_by_id:
            assert binder is not None
            j_entry = llm_jf_by_id[rid]
            bound_ev = registry.filter_valid(binder.resolve(j_entry.get("evidence_ids", [])) + base_ev)
            lvl, was_downgraded = _guard_level(j_entry.get("level"), bound_ev, answered)
            if was_downgraded:
                downgrades += 1
            job_fit_entries.append({
                "requirement": req.text,
                "level": lvl,
                "evidence": bound_ev if lvl is not None else base_ev,
            })
        else:
            job_fit_entries.append({
                "requirement": req.text,
                "level": None,
                "evidence": base_ev,
            })

    contradicted_claims = sum(
        1 for p in projects for c in p.claims if c["status"] == "contradicted"
    )
    if use_llm and isinstance(llm_synthesis, dict) and isinstance(llm_synthesis.get("summary"), str):
        base_summary = " ".join(llm_synthesis["summary"].splitlines()).strip()
        if downgrades > 0:
            base_summary += (
                f" ({downgrades} verdict/level decision(s) downgraded to Inconclusive/null due to "
                "insufficient paired repository and interview evidence.)"
            )
        summary = base_summary
    else:
        summary = (
            f"Deterministic forensics inspected {len(projects)} project(s) across {len(turns)} interview turn(s); "
            f"found {contradicted_claims} potential claim-vs-code discrepancy(ies) and {len(note_ledger['unclear'])} open item(s). "
            f"Verdict is Inconclusive and levels are null because semantic LLM answer evaluation is not yet attached "
            f"(areas not semantically scored)."
        )

    return {
        "verdict": overall_verdict,
        "evidence": overall_ev,
        "summary": summary,
        "projects": project_verdicts,
        "skills": skills_out,
        "job_fit": job_fit_entries,
        "heuristics": heuristics,
    }
