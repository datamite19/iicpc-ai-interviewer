"""Evidence-grounded final report assembly with deterministic guardrails."""

from collections import defaultdict

from src.interview.assessment import Assessment

_SKILL_AREAS = ("ownership", "understanding", "design_reasoning")


def _citations(observations, registry):
    return registry.filter_valid([e for a in observations for e in a.evidence])


def _belongs(observation, registry, projects, requirements):
    """Recheck turn scope at the report boundary, including object identity across starts."""
    if not isinstance(observation, Assessment) or observation.scope.registry is not registry:
        return False
    scope = observation.scope
    if not (scope.question and scope.project in projects and projects[scope.project] == scope.repo):
        return False
    if observation.level is None and observation.outcome != "incorrect":
        return False
    evidence = observation.evidence
    if not evidence or not all(registry.verify(e) for e in evidence):
        return False
    types = {e["type"]: e for e in evidence}
    answer = types.get("answer", {})
    if (len(types) != len(evidence) or answer.get("turn") != scope.turn
            or types.get("code", {}).get("repo") != scope.repo
            or any(e.get("repo", scope.repo) != scope.repo for e in evidence)):
        return False
    if scope.area == "job_fit":
        index = scope.requirement
        return (type(index) is int and 0 <= index < len(requirements)
                and types.get("job_description") == registry.make_jd_evidence(requirements[index].quote))
    if scope.area == "ownership":
        return "commit" in types and observation.contribution in ("personal", "disclaimed")
    return scope.area in _SKILL_AREAS and scope.requirement is None


def _skill(scope_turns, registry):
    """Use the strongest supported demonstration. Conflicting evidence stays open."""
    if not scope_turns or any(a.outcome == "incorrect" for a in scope_turns):
        return {"level": None, "evidence": _citations(scope_turns, registry)}
    supported = [a for a in scope_turns if a.level and a.contribution != "disclaimed"]
    if not supported:
        return {"level": None, "evidence": []}
    strongest = max(supported, key=lambda a: a.level)
    return {"level": strongest.level, "evidence": _citations([strongest], registry)}


def _verdict(decisions):
    values = set(decisions)
    return next(iter(values)) if len(values) == 1 else "Inconclusive"


def build_final_report(projects, jd_reqs, observations, registry, runtime):
    """Only validated, per-turn observations participate. No generated verdict or prose."""
    linked = {p.name: p.repo for p in projects if p.repo}
    by_area = defaultdict(list)
    by_requirement = defaultdict(list)
    by_project = defaultdict(list)
    attempted = set()
    signals = []
    seen = set()
    for a in observations:
        if not isinstance(a, Assessment) or a.scope.registry is not registry:
            continue
        t = a.scope
        if t.turn in seen:
            raise ValueError("duplicate interview turn")
        seen.add(t.turn)
        key = f"R{t.requirement + 1}" if t.requirement is not None else t.area
        if a.outcome in ("unknown", "incorrect", "empty"):
            attempted.add(key)
        if not _belongs(a, registry, linked, jd_reqs):
            continue
        by_area[t.area].append(a)
        if t.area == "job_fit":
            by_requirement[t.requirement].append(a)
        if t.area == "ownership":
            by_project[t.project].append(a)
        signals.append({
            "name": f"Turn {t.turn} / {t.repo} / {key}",
            "raw_value": f"{a.outcome}, {a.demonstration}, {a.contribution}",
            "threshold": "what=1, how=2, why=3, adapt=4; unsupported or disputed=null",
            "verdict": f"Supported demonstration: {a.level or 'none'}; see turn {t.turn} citations.",
            "source": "Competition pp. 2-4. Require a scoped answer and source, plus history for ownership or the exact JD for fit.",
        })

    heuristics = []
    project_results = []
    for p in projects:
        if p.forensics:
            heuristics.extend(p.forensics.heuristics)
        heuristics.append({
            "name": f"JD relevance / {p.name}",
            "raw_value": p.relevance_score,
            "threshold": "2 distinct terms, or 1 for a linked requirement with at most 2 terms",
            "verdict": p.relevance_text,
            "source": "Preparation retrieval only: prefer corroborating terms. Unlinked resume-only overlap "
                      "receives half weight to prioritize inspectable projects; never used to grade answers.",
        })
        for claim in p.claims:
            heuristics.append({
                "name": f"Claim screening / {p.name} / {len(heuristics) + 1}",
                "raw_value": claim["claim"],
                "threshold": "Claim-type proof required: source behavior for features/algorithms; test result for test counts; logs for execution; no repository-only proof for ownership/performance",
                "verdict": claim["status"],
                "source": "Deterministic category and scope checks gate semantic model judgments. Token overlap retrieves spans only; missing evidence remains unverifiable.",
            })
        owners = by_project[p.name]
        decisions = [{"personal": "Author", "disclaimed": "Not Author"}.get(a.contribution, "Inconclusive")
                     for a in owners]
        project_results.append({
            "name": p.name, "repo": p.repo, "verdict": _verdict(decisions),
            "evidence": _citations(owners, registry),
        })
    for idx, reason in enumerate(getattr(registry, "incomplete_reasons", []), 1):
        heuristics.append({
            "name": f"Analysis workload limit / {idx}",
            "raw_value": reason,
            "threshold": "See deterministic limits: 4000 files, 1 MiB/blob, 24 MiB/repository, 1 MiB/log, 10000 commits, 20 s/Git command",
            "verdict": "Analysis incomplete for the listed input; do not infer absence from skipped data.",
            "source": "Repository and log workload safeguards; exact limit is reported so missing evidence is not interpreted as negative evidence.",
        })
    overall = _verdict(p["verdict"] for p in project_results)
    skills = {area: _skill(by_area[area], registry) for area in _SKILL_AREAS}
    if any(p["verdict"] == "Not Author" for p in project_results):
        skills["ownership"] = {"level": None, "evidence": []}
    fit = []
    for i, req in enumerate(jd_reqs):
        item = _skill(by_requirement[i], registry)
        item["requirement"] = req.text
        if not item["evidence"]:
            ref = registry.make_jd_evidence(req.quote)
            item["evidence"] = [ref] if ref else []
        fit.append(item)

    unscored = [k for k, v in skills.items() if v["level"] is None]
    unscored += [f"R{i}" for i, v in enumerate(fit, 1) if v["level"] is None]
    below = [key for key in unscored if key in attempted and not (
        by_area[key] if key in _SKILL_AREAS else by_requirement[int(key[1:]) - 1]
    )]
    unresolved = [k for k in unscored if k not in below]
    summary = [f"Overall authorship: {overall} across {len(projects)} project(s)."]
    if below:
        summary.append("Asked without a demonstrated level: " + ", ".join(below) + ".")
    if unresolved:
        summary.append("Insufficient coverage or conflicting evidence: " + ", ".join(unresolved) + ".")
    if any(a.outcome == "blocked" for a in observations):
        summary.append("Untrusted instructions excluded from scoring.")
    summary.append(runtime)
    return {
        "verdict": overall,
        "evidence": _citations(by_area["ownership"], registry),
        "summary": " ".join(summary),
        "projects": project_results,
        "skills": skills,
        "job_fit": fit,
        "heuristics": heuristics + signals,
    }
