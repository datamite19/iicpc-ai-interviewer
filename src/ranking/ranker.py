"""Deterministic evidence-based candidate ranking (zero LLM dependency)."""

from typing import Dict, List, Tuple


_VERDICT_TIER = {
    "Author": 2,
    "Inconclusive": 1,
    "Not Author": 0,
}


def _safe_level(obj: object) -> float:
    if isinstance(obj, dict):
        lvl = obj.get("level")
        if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4:
            return float(lvl)
    return 0.0


def _score_report(candidate_id: str, report: Dict[str, object]) -> Tuple[Tuple[float, ...], str]:
    """Compute a deterministic lexicographic/weighted score tuple and 1-line reason."""
    verdict = str(report.get("verdict", "Inconclusive"))
    v_tier = _VERDICT_TIER.get(verdict, 1)

    projects = report.get("projects") if isinstance(report.get("projects"), list) else []
    author_projects = sum(1 for p in projects if isinstance(p, dict) and p.get("verdict") == "Author")
    not_author_projects = sum(1 for p in projects if isinstance(p, dict) and p.get("verdict") == "Not Author")

    skills = report.get("skills") if isinstance(report.get("skills"), dict) else {}
    ownership_lvl = _score_level = _safe_level(skills.get("ownership"))
    understanding_lvl = _safe_level(skills.get("understanding"))
    design_lvl = _safe_level(skills.get("design_reasoning"))

    job_fit = report.get("job_fit") if isinstance(report.get("job_fit"), list) else []
    assessed_jf = [_safe_level(e) for e in job_fit if isinstance(e, dict) and e.get("level") is not None]
    mean_jf = round(sum(assessed_jf) / len(job_fit), 4) if job_fit else 0.0
    total_jf = sum(assessed_jf)

    # Prioritise: 1) verdict tier (Author > Inconclusive > Not Author),
    # 2) verified ownership, 3) mean job-fit across JD requirements,
    # 4) understanding + design reasoning, 5) authored projects, deterministic id tie-break.
    key = (
        float(v_tier),
        ownership_lvl,
        mean_jf,
        total_jf,
        understanding_lvl + design_lvl,
        float(author_projects - not_author_projects),
    )

    if verdict == "Inconclusive":
        reason = (
            f"Verdict is Inconclusive (requires further verification; not treated as Not Author): "
            f"ownership={ownership_lvl:g}, mean job_fit={mean_jf:.2f} across {len(job_fit)} requirement(s)."
        )
    else:
        reason = (
            f"Verdict={verdict}, ownership={ownership_lvl:g}, understanding={understanding_lvl:g}, "
            f"design_reasoning={design_lvl:g}, mean job_fit={mean_jf:.2f}."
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
    for idx, entry in enumerate(reports):
        cid = str(entry["candidate"])
        report = entry.get("report") if isinstance(entry.get("report"), dict) else {}
        score_key, reason = _score_report(cid, report)
        # Deterministic tie-breaking: reverse candidate_id order only if exact ties occur
        scored.append((score_key, cid, idx, reason))

    scored.sort(key=lambda item: ([-x for x in item[0]], item[1]))
    return {
        "ranking": [
            {"candidate": cid, "reason": reason}
            for _score, cid, _idx, reason in scored
        ]
    }
