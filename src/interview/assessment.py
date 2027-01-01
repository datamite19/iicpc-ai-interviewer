"""Turn-local semantic observations and the checks required before using them."""

from dataclasses import dataclass
import re
from typing import Optional, Tuple

from src.evidence.registry import EvidenceRegistry, normalize_whitespace
from src.llm.evidence_binder import EvidenceBinder, executable_line, names_file, terms
from src.security.sanitizer import inspect_untrusted_text


@dataclass(frozen=True)
class TurnScope:
    registry: EvidenceRegistry
    turn: int
    question: str
    answer: str
    project: str
    repo: Optional[str]
    area: str
    requirement: Optional[int]
    allowed: Tuple[str, ...]


@dataclass(frozen=True)
class Assessment:
    scope: TurnScope
    outcome: str
    explanation: str
    evidence: tuple
    demonstration: str = "none"
    contribution: str = "unspecified"
    follow_up: Optional[str] = None

    @property
    def signal(self):
        return {"correct": "verified", "incorrect": "contradicted"}.get(self.outcome, "unclear")

    @property
    def level(self):
        # Official rubric, p.2. Partial credit is for the supported part only.
        if self.outcome not in ("correct", "partial"):
            return None
        return {"behavior": 1, "mechanism": 2, "tradeoff": 3, "adaptation": 4}.get(self.demonstration)


def abstains(text):
    """An explicit non-answer is different from an answer we cannot evaluate."""
    return bool(re.fullmatch(
        r"(?:i (?:do not|don['?]?t|dont) (?:know|remember|recall)|no idea|not sure|i(?: am|['?]m) not sure|idk)[.?! ]*",
        text.strip(), re.I,
    ))


def _quoted_span(registry, code, quote):
    """Narrow the citation to the unique complete lines containing the literal quote."""
    lines = registry.read_blob(code["repo"], code["path"]).split("\n")
    start = code["start_line"]
    snippet = "\n".join(lines[start - 1:code["end_line"]])
    if (not quote.strip() or snippet.count(quote) != 1
            or not any(executable_line(line) for line in quote.splitlines())):
        raise ValueError("missing or ambiguous source quote")
    first = start + snippet[:snippet.index(quote)].count("\n")
    if not any(executable_line(line) for line in lines[first - 1:first + quote.count("\n")]):
        raise ValueError("quotation resolves only to comments or imports")
    return dict(code, start_line=first, end_line=first + quote.count("\n"))


def validate_observation(scope: TurnScope, output: dict, binder: EvidenceBinder, project, requirement):
    """Check attribution and traceability. Semantic entailment remains a model judgment."""
    registry = scope.registry
    if (registry is not binder.registry or output["turn"] != scope.turn or output["area"] != scope.area
            or project.name != scope.project or not scope.repo or project.repo != scope.repo):
        raise ValueError("wrong observation scope")
    if output["injection_detected"] or any(inspect_untrusted_text(s).flagged for s in (
        scope.question, scope.answer, output["assessment"], output["follow_up"] or ""
    )):
        raise ValueError("untrusted instructions")
    outcome = output["outcome"]
    demo = output["demonstration"]
    contribution = output["contribution"]
    if (demo != "none") != (outcome in ("correct", "partial")):
        raise ValueError("inconsistent demonstration")
    if (outcome in ("insufficient", "unknown") or abstains(scope.answer)
            or not scope.question or not scope.answer.strip()):
        raise ValueError("no assessable evidence")
    if output["follow_up"] is not None and not output["follow_up"].strip():
        raise ValueError("empty follow-up")
    if outcome == "partial" and demo == "adaptation":
        raise ValueError("incomplete extension")
    if demo == "adaptation" and not re.search(
        r"\b(if|suppose|adapt\w*|extend\w*|constraint\w*|would|instead|new|scale\w*)\b", scope.question, re.I
    ):
        raise ValueError("no new constraint asked")
    if demo == "tradeoff" and scope.area == "understanding" and not re.search(
        r"\b(why|trade.?off|alternative|instead)\b", scope.question, re.I
    ):
        raise ValueError("trade-off outside probe")
    reasons = output["reasoning_quotes"]
    if demo in ("tradeoff", "adaptation"):
        if (len(reasons) != 2 or any(not terms(q) or q not in scope.answer for q in reasons)
                or any(normalize_whitespace(q).lower() in normalize_whitespace(r).lower()
                       for q, r in (reasons, reasons[::-1]))):
            raise ValueError("missing distinct decision and consequence")
    elif reasons:
        raise ValueError("unexpected reasoning citations")
    quoted = output["answer_quote"]
    if not quoted.strip() or quoted not in scope.answer or abstains(quoted):
        raise ValueError("answer excerpt does not resolve")
    refs = binder.resolve_scoped(output["evidence_ids"], scope.allowed)
    by_type = {ev["type"]: ev for ev in refs}
    if len(by_type) != len(refs) or not {"code", "answer"} <= by_type.keys():
        raise ValueError("need a unique code and answer citation")
    if any(ev.get("repo", scope.repo) != scope.repo for ev in refs):
        raise ValueError("wrong repository")
    if by_type["answer"]["turn"] != scope.turn:
        raise ValueError("wrong turn")
    answer = registry.make_answer_evidence(scope.turn, quoted)
    if reasons:
        starts = [scope.answer.index(q) for q in [quoted, *reasons]]
        ends = [scope.answer.index(q) + len(q) for q in [quoted, *reasons]]
        answer = registry.make_answer_evidence(scope.turn, scope.answer[min(starts):max(ends)])
    if answer is None:
        raise ValueError("missing exact answer")
    code = _quoted_span(registry, by_type["code"], output["code_quote"])
    path = code["path"]
    if not any(u.path == path and u.category in ("source", "test") for u in project.code_units):
        raise ValueError("outside implementation")
    paths = [u.path for u in project.code_units if names_file(scope.question, u.path)]
    if paths and path not in paths:
        raise ValueError("different question target")
    # Require a shared implementation anchor. This rejects unrelated snippets,
    # but neither keyword matches nor a valid address prove technical correctness.
    anchors = set().union(*(terms(line) for line in output["code_quote"].splitlines()
                            if executable_line(line)))
    question_terms = terms(scope.question) - terms(project.name + " " + scope.repo)
    if not terms(quoted) - terms(scope.question):
        raise ValueError("echo of the probe")
    if not anchors.intersection(terms(quoted)):
        raise ValueError("answer has no common implementation anchor")
    if not paths and not question_terms.intersection(anchors | terms(quoted)):
        raise ValueError("no question anchor")

    evidence = [answer, code]
    if scope.area == "job_fit":
        if requirement is None or scope.requirement is None:
            raise ValueError("missing target requirement")
        jd = registry.make_jd_evidence(requirement.quote)
        if not jd or by_type.get("job_description") != jd:
            raise ValueError("unrelated requirement")
        if not terms(requirement.text).intersection(terms(quoted) | anchors):
            raise ValueError("no requirement anchor")
        evidence.append(jd)
    elif "job_description" in by_type or scope.requirement is not None:
        raise ValueError("unexpected job reference")

    if scope.area == "ownership":
        commit = by_type.get("commit")
        if not commit or not project.forensics or contribution == "unspecified":
            raise ValueError("technical knowledge alone cannot establish ownership")
        history = next((c for c in project.forensics.commit_messages
                        if c["sha"] == commit["commit"] and path in c["paths"]), None)
        if not history:
            raise ValueError("commit does not concern cited file")
        if contribution == "personal":
            if (not history["matched_identity"] or outcome != "correct"
                    or not re.search(r"\bI\s+(?:wrote|implemented|changed|fixed|built|added|designed|debugged)\b", quoted, re.I)
                    or re.search(r"\b(?:never|did(?: not|n't)|didn?t|didnt|someone else)\b", scope.answer, re.I)):
                raise ValueError("unsupported personal contribution")
        elif (outcome != "correct" or project.forensics.candidate_commit_count
              or not project.forensics.total_commits
              or not re.match(r"^I (did not|didn't|never)", scope.answer.strip(), re.I)
              or not re.fullmatch(
                  r"I (?:did not|didn't|never) (?:write|author|build|implement) "
                  r"(?:any of |any part of )?(?:this|the) (?:project|repository|repo)",
                  scope.answer.strip().split(".")[0].strip(), re.I
              )):
            raise ValueError("no corroborated project-wide disclaimer")
        evidence.append(commit)
    elif contribution != "unspecified" or "commit" in by_type:
        raise ValueError("ownership outside scope")

    if any(not registry.verify(e) for e in evidence):
        raise ValueError("invalid evidence")
    explanation = " ".join(output["assessment"].split())
    if not explanation:
        raise ValueError("empty assessment")
    follow_up = " ".join((output["follow_up"] or "").split()) or None
    return Assessment(scope, outcome, explanation, tuple(evidence), demo, contribution, follow_up)
