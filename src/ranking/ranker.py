"""Deterministic evidence-based candidate ranking (zero LLM dependency)."""

from typing import Dict, List, Tuple


# Official rubric: ownership and requirement fit are primary, technical depth
# breaks ties. No project-count, style, identity, or arbitrary confidence bonus.
def _safe_level(obj: object) -> float:
    if isinstance(obj, dict):
        lvl = obj.get("level")
        if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4:
            return float(lvl)
    return 0.0


def _score_report(report):
    skills = report.get("skills") or {}
    ownership = _safe_level(skills.get("ownership"))
    understanding = _safe_level(skills.get("understanding"))
    design = _safe_level(skills.get("design_reasoning"))
    requirements = report.get("job_fit") or []
    # Denominator is the common job, including unassessed requirements. Zero
    # is the lower bound on demonstrated credit, never a reported skill level.
    assessed = [r for r in requirements if _safe_level(r)]
    mean_fit = sum(_safe_level(r) for r in assessed) / len(requirements) if requirements else 0.0
    verdict = report.get("verdict", "Inconclusive")
    key = (verdict != "Not Author", ownership + mean_fit, verdict == "Author",
           understanding + design, ownership, mean_fit)
    owner_text = str(int(ownership)) if ownership else "unassessed"
    reason = (
        f"{verdict}; ownership {owner_text}, demonstrated job fit {mean_fit:.2f}/4 "
        f"({len(assessed)}/{len(requirements)} assessed), understanding "
        f"{int(understanding) or 'unassessed'}, design {int(design) or 'unassessed'}."
    )
    reason += (
        " Sort keys in order: verdict is not Not Author; ownership plus job-fit; "
        "Author verdict; understanding plus design; ownership; job-fit; candidate ID."
    )
    if verdict == "Inconclusive":
        reason += " Authorship uncertain; technical credit retained."
    if len(assessed) < len(requirements):
        reason += " Unassessed requirements add no confirmed credit."
    return key, reason


def rank_candidates_deterministic(
    job_description_path: str,
    reports: List[Dict[str, object]],
) -> Dict[str, List[Dict[str, str]]]:
    """Deterministically rank candidates from best fit to worst fit using report evidence."""
    _ = job_description_path  # Same JD verified by harness; criteria encoded in report.job_fit
    scored = []
    for entry in reports:
        cid = str(entry["candidate"])
        report = entry.get("report") if isinstance(entry.get("report"), dict) else {}
        score_key, reason = _score_report(report)
        scored.append((score_key, cid, reason))

    scored.sort(key=lambda item: ([-x for x in item[0]], item[1]))
    return {
        "ranking": [
            {"candidate": cid, "reason": reason}
            for _score, cid, reason in scored
        ]
    }
