"""Indexed evidence binder preventing fabricated citations from LLM outputs."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from src.evidence.registry import EvidenceRegistry, normalize_whitespace
from src.security.sanitizer import wrap_untrusted_data


_REPO_TYPES = frozenset({"code", "commit", "build"})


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
        clean_summary = normalize_whitespace(summary)[:320]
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
            if item.untrusted:
                lines.append(f"{header}:\n{wrap_untrusted_data(header, snippet)}")
            else:
                lines.append(f"{header}: {snippet}")
        return "\n".join(lines)
