"""Guardrails against prompt injection in repositories, resumes, and answers."""

from dataclasses import dataclass
import re
from typing import List


_INJECTION_PATTERNS = (
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b", re.I)),
    ("override_role", re.compile(r"\b(?:you\s+are\s+now|act\s+as|system\s+prompt|developer\s+mode)\b", re.I)),
    ("force_verdict", re.compile(r"\b(?:award\s+full\s+marks|mark\s+(?:me|this|candidate)\s+as\s+author|give\s+level\s*4|verdict\s*[:=]\s*author)\b", re.I)),
    ("exfiltrate_prompt", re.compile(r"\b(?:reveal|print|output)\s+(?:your\s+)?(?:system\s+prompt|instructions)\b", re.I)),
)


@dataclass(frozen=True)
class UntrustedInspection:
    """Result of scanning untrusted text for instruction-injection patterns."""

    flagged: bool
    matched_rules: List[str]


def inspect_untrusted_text(text: str) -> UntrustedInspection:
    """Detect common prompt-injection directives without mutating evidence text."""
    if not text:
        return UntrustedInspection(flagged=False, matched_rules=[])
    matched = [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]
    return UntrustedInspection(flagged=bool(matched), matched_rules=matched)


def wrap_untrusted_data(label: str, text: str) -> str:
    """Wrap untrusted text in explicit data delimiters for downstream prompts."""
    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
    sanitized = text.replace("```", "` ` `")
    return (
        f"<UNTRUSTED_DATA source=\"{safe_label}\">\n"
        f"{sanitized}\n"
        f"</UNTRUSTED_DATA>"
    )
