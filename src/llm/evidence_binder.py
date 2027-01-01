"""Indexed evidence binder preventing fabricated citations from LLM outputs."""

from dataclasses import dataclass
import re
from time import monotonic
from heapq import nsmallest
from typing import Dict, List, Optional, Sequence

from src.evidence.registry import EvidenceRegistry, normalize_whitespace
from src.security.sanitizer import wrap_untrusted_data, inspect_untrusted_text


_REPO_TYPES = frozenset({"code", "commit", "build"})


# Only retrieval/scope anchors. These never assign a rubric level.
_GENERIC = set("what where when why whose how with then this that would which have from should could does "
               "about explain your their into please tell through describe code project works work using "
               "file main implementation implemented function design handle change choose chosen compared "
               "wrote wrote module part candidate return const class import true false".split())


def terms(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()
    return set(re.findall(r"[^\W\d_]\w*", text.replace("_", " "))) - _GENERIC - set("a an i to it on in if as by of or do is for and let var def not you".split())


def names_file(text, path):
    return any(re.search(r"(?<![\w./-])" + re.escape(name.lower()) + r"(?![\w/-])", text.lower())
               for name in (path, path.rsplit("/", 1)[-1]))


def executable_line(line):
    return bool(line.strip() and not line.strip().startswith(
        ("//", "#", "/*", "*", "import ", "from ", "package ", "using ", "<!--")
    ) and terms(line))


@dataclass(frozen=True)
class IndexedEvidence:
    """One verified harness evidence object bound to a stable prompt ID (E1, E2, ...)."""

    eid: str
    evidence: Dict[str, object]
    summary: str
    untrusted: bool = False


class EvidenceBinder:
    """Maps short prompt-safe IDs (`E1`, `E2`, ...) to verified EvidenceRegistry objects.

    The LLM only selects from existing IDs. Every resolved citation is looked up
    by ID and re-verified against `EvidenceRegistry`, making hallucinated paths,
    line numbers, commit hashes, or quotes structurally impossible.
    """

    def __init__(self, registry: EvidenceRegistry) -> None:
        self.registry = registry
        # Repository state is immutable across the ten turns. Build this lazily
        # once per file, without retaining a second full source snapshot.
        self._source_index = {}
        self._items: Dict[str, IndexedEvidence] = {}
        self._order: List[str] = []
        self._key_to_id: Dict[tuple, str] = {}

    def add(
        self,
        evidence: Optional[Dict[str, object]],
        summary: str,
        untrusted: bool = True,
    ) -> Optional[str]:
        if evidence is None or not self.registry.verify(evidence):
            return None
        key = tuple(sorted(evidence.items()))
        if key in self._key_to_id:
            return self._key_to_id[key]
        eid = f"E{len(self._order) + 1}"
        clean_summary = normalize_whitespace(summary)[:480]
        self._items[eid] = IndexedEvidence(
            eid=eid,
            evidence=dict(evidence),
            summary=clean_summary,
            untrusted=untrusted,
        )
        self._order.append(eid)
        self._key_to_id[key] = eid
        return eid

    def get(self, eid: str) -> Optional[IndexedEvidence]:
        return self._items.get(eid)

    def all_ids(self) -> List[str]:
        return list(self._order)

    def ids_of_types(self, types: Sequence[str], subset: Optional[Sequence[str]] = None) -> List[str]:
        allowed = set(types)
        candidates = subset if subset is not None else self._order
        return [
            eid for eid in candidates
            if eid in self._items and str(self._items[eid].evidence.get("type")) in allowed
        ]

    def resolve_scoped(self, ids: Sequence[str], allowed: Sequence[str]) -> List[Dict[str, object]]:
        """All or nothing. Never repair a fabricated citation by keeping its neighbours."""
        if len(set(ids)) != len(ids) or not set(ids).issubset(allowed):
            raise ValueError("duplicate or out-of-scope evidence")
        resolved = self.resolve(ids)
        if len(resolved) != len(ids):
            raise ValueError("unresolvable evidence")
        return resolved

    def answer_sources(self, project, question: str, answer: str, requirement, area: str, deadline: float) -> List[str]:
        """Retrieve small actual source windows. Lexical overlap retrieves, never scores."""
        repo = project.repo
        if not repo:
            return []
        sources = [u for u in project.code_units if u.category in ("source", "test") and u.line_count]
        explicit = [u for u in sources if names_file(question, u.path)]
        query = terms(question) - terms(project.name + " " + repo)
        response = terms(answer) - terms(project.name + " " + repo)
        if requirement:
            query.update(terms(requirement.text))
        windows = []
        for unit in explicit or sources:
            if monotonic() >= deadline:
                raise TimeoutError("retrieval deadline exceeded")
            if inspect_untrusted_text(unit.path).flagged:
                continue
            key = repo, unit.path
            if key not in self._source_index:
                index_by_term = {}
                lines = self.registry.read_blob(repo, unit.path).split("\n")
                for index, line in enumerate(lines[:unit.line_count]):
                    if monotonic() >= deadline:
                        raise TimeoutError("source retrieval exceeded turn budget")
                    if executable_line(line):
                        for token in terms(line):
                            index_by_term.setdefault(token, []).append(index)
                self._source_index[key] = index_by_term
            # Retain only offsets matching this turn. Answer terms cannot
            # independently redirect the probe to a different repository.
            offsets = {}
            for token in sorted(query | response):
                if monotonic() >= deadline:
                    raise TimeoutError("retrieval deadline exceeded")
                for index in self._source_index[key].get(token, ()):
                    hits = offsets.setdefault(index, [0, 0])
                    hits[0] += token in query
                    hits[1] += token in response
            for index, hits in offsets.items():
                windows.append((hits, unit.path, index))
        selected = []
        # Re-rank a bounded candidate set by distinct question and answer
        # concepts covered by each exposed five-line window. This helps expose
        # a complete mechanism span rather than a locally popular setup line.
        # It remains lexical retrieval only and never establishes entailment.
        ranked_windows = []
        candidates = nsmallest(40, windows, key=lambda w: (-sum(w[0]), -w[0][0], w[1], w[2]))
        for _hits, path, index in candidates:
            lines = self.registry.read_blob(repo, path).split("\n")
            lo, hi = max(0, index - 2), min(len(lines), index + 3)
            while hi - lo > 1 and len("\n".join(lines[lo:hi])) > 400:
                if index - lo >= hi - index - 1:
                    lo += 1
                else:
                    hi -= 1
            snippet = "\n".join(lines[lo:hi])
            if len(snippet) > 400 or inspect_untrusted_text(snippet).flagged:
                continue
            span_terms = set().union(*(terms(line) for line in lines[lo:hi] if executable_line(line)))
            query_coverage = len(query & span_terms)
            answer_coverage = len(response & span_terms)
            ranked_windows.append((
                -(query_coverage + answer_coverage),
                -min(query_coverage, answer_coverage),
                -query_coverage,
                -answer_coverage,
                path,
                index,
                lo,
                hi,
                snippet,
            ))

        # At most four five-line windows fit the evidence budget.
        for _, _, _, _, path, index, lo, hi, snippet in sorted(ranked_windows):
            if any(path == f and start <= index + 1 <= end for f, start, end in selected):
                continue
            selected.append((path, lo + 1, hi))
            if len(selected) == 4:
                break
        ids = []
        for path, start, end in selected:
            ev = self.registry.make_code_evidence(repo, path, start, end)
            snippet = "\n".join(self.registry.read_blob(repo, path).split("\n")[start - 1:end])
            eid = self.add(ev, snippet)
            if eid:
                ids.append(eid)
                if area == "ownership" and project.forensics:
                    for commit in project.forensics.commit_messages:
                        if monotonic() >= deadline:
                            raise TimeoutError("commit retrieval deadline exceeded")
                        if path in commit["paths"] and (commit["matched_identity"] or not project.forensics.candidate_commit_count):
                            cid = self.add(self.registry.make_commit_evidence(repo, commit["sha"]),
                                           f"Identity match={commit['matched_identity']}; touched {path}")
                            if cid and cid not in ids:
                                ids.append(cid)
                            break
        return ids

    def resolve(self, eids: Sequence[str]) -> List[Dict[str, object]]:
        raw: List[Dict[str, object]] = []
        for eid in eids:
            item = self._items.get(eid)
            if item is not None:
                raw.append(dict(item.evidence))
        return self.registry.filter_valid(raw)

    def has_repository_evidence(self, eids: Sequence[str]) -> bool:
        return any(
            eid in self._items and str(self._items[eid].evidence.get("type")) in _REPO_TYPES
            for eid in eids
        )

    def has_conversation_evidence(self, eids: Sequence[str]) -> bool:
        return any(
            eid in self._items and self._items[eid].evidence.get("type") == "answer"
            for eid in eids
        )

    def format_for_prompt(
        self,
        ids: Optional[Sequence[str]] = None,
        max_items: int = 24,
        max_chars_per_item: int = 240,
    ) -> str:
        chosen = list(ids) if ids is not None else list(self._order)
        lines: List[str] = []
        for eid in chosen[:max_items]:
            item = self._items.get(eid)
            if item is None:
                continue
            ev = item.evidence
            kind = str(ev.get("type", "unknown"))
            meta_parts = [kind]
            if "repo" in ev:
                meta_parts.append(str(ev["repo"]))
            if "path" in ev:
                meta_parts.append(f"{ev['path']}:{ev.get('start_line')}-{ev.get('end_line')}")
            elif "commit" in ev:
                meta_parts.append(str(ev["commit"])[:10])
            elif "turn" in ev:
                meta_parts.append(f"turn {ev['turn']}")
            header = f"{item.eid} [{', '.join(meta_parts)}]"
            snippet = item.summary[:max_chars_per_item]
            if kind == "code":
                lines_in_file = self.registry.read_blob(ev["repo"], ev["path"]).split("\n")
                snippet = "\n".join(lines_in_file[ev["start_line"] - 1:ev["end_line"]])[:max_chars_per_item]
            if inspect_untrusted_text(header + " " + snippet).flagged:
                continue
            lines.append(f"{eid}:\n{wrap_untrusted_data(kind, header + chr(10) + snippet)}")
        return "\n".join(lines)
