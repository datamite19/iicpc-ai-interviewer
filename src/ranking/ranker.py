"""Deterministic evidence-based candidate ranking (zero LLM dependency)."""

from typing import Dict, List, Tuple


_WEIGHT_JOB_FIT = 0.45
_WEIGHT_OWNERSHIP = 0.30
_WEIGHT_UNDERSTANDING_DESIGN = 0.15
_WEIGHT_PROJECT_AUTHORSHIP = 0.05
_AUTHOR_CONFIDENCE_BONUS = 0.05


def _safe_level(obj: object) -> float:
    if isinstance(obj, dict):
        lvl = obj.get("level")
        if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4:
            return float(lvl)
    return 0.0


def _score_report(candidate_id: str, report: Dict[str, object]) -> Tuple[Tuple[float, ...], str]:
    """Compute a deterministic, fairness-preserving score tuple and 1-line reason.

    Design guarantees:
    1. Only explicit ``Not Author`` verdicts enter the disqualified tier.
    2. ``Inconclusive`` is never treated as ``Not Author`` and carries no harsh
       automatic cliff; verified ``Author`` receives only a modest confidence
       bonus (+0.05) when evidence levels are otherwise comparable.
    3. Uses project authorship *ratio* rather than raw project count so longer
       resumes or extra projects do not inflate rank.
    """
    _ = candidate_id
    verdict = str(report.get("verdict", "Inconclusive"))
    is_not_disqualified = 0.0 if verdict == "Not Author" else 1.0

    projects = report.get("projects") if isinstance(report.get("projects"), list) else []
    total_projects = max(len(projects), 1)
    author_projects = sum(1 for p in projects if isinstance(p, dict) and p.get("verdict") == "Author")
    not_author_projects = sum(1 for p in projects if isinstance(p, dict) and p.get("verdict") == "Not Author")
    author_ratio = author_projects / total_projects
    not_author_ratio = not_author_projects / total_projects

    skills = report.get("skills") if isinstance(report.get("skills"), dict) else {}
    ownership_lvl = _safe_level(skills.get("ownership"))
    understanding_lvl = _safe_level(skills.get("understanding"))
    design_lvl = _safe_level(skills.get("design_reasoning"))

    job_fit = report.get("job_fit") if isinstance(report.get("job_fit"), list) else []
    assessed_jf = [_safe_level(e) for e in job_fit if isinstance(e, dict) and e.get("level") is not None]
    mean_jf = sum(assessed_jf) / len(job_fit) if job_fit else 0.0

    confidence_bonus = _AUTHOR_CONFIDENCE_BONUS if verdict == "Author" else 0.0
    composite = round(
        _WEIGHT_JOB_FIT * (mean_jf / 4.0)
        + _WEIGHT_OWNERSHIP * (ownership_lvl / 4.0)
        + _WEIGHT_UNDERSTANDING_DESIGN * ((understanding_lvl + design_lvl) / 8.0)
        + _WEIGHT_PROJECT_AUTHORSHIP * author_ratio
        + confidence_bonus
        - 0.25 * not_author_ratio,
        6,
    )

    key = (
        is_not_disqualified,
        composite,
        ownership_lvl,
        round(mean_jf, 4),
        understanding_lvl + design_lvl,
    )

    if verdict == "Inconclusive":
        reason = (
            f"Score={composite:.3f}; Verdict is Inconclusive (treated fairly, not as Not Author; "
            f"uncertainty in unverified areas): ownership={ownership_lvl:g}, "
            f"mean job_fit={mean_jf:.2f} across {len(job_fit)} requirement(s)."
        )
    else:
        reason = (
            f"Score={composite:.3f}; Verdict={verdict}, ownership={ownership_lvl:g}, "
            f"understanding={understanding_lvl:g}, design_reasoning={design_lvl:g}, "
            f"mean job_fit={mean_jf:.2f}."
        )
    reason_one_line = " ".join(reason.splitlines()).strip()
    return key, reason_one_line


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
        score_key, reason = _score_report(cid, report)
        scored.append((score_key, cid, reason))

    scored.sort(key=lambda item: ([-x for x in item[0]], item[1]))
    return {
        "ranking": [
            {"candidate": cid, "reason": reason}
            for _score, cid, reason in scored
        ]
    }
