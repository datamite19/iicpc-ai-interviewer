"""Verified evidence construction and validation matching harness rules."""

from .registry import (
    EvidenceRegistry,
    git_run,
    git_text,
    normalize_whitespace,
    read_utf8_text,
)

__all__ = [
    "EvidenceRegistry",
    "git_run",
    "git_text",
    "normalize_whitespace",
    "read_utf8_text",
]
