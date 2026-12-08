"""Prompt-injection detection and untrusted-data framing."""

from .sanitizer import UntrustedInspection, inspect_untrusted_text, wrap_untrusted_data

__all__ = ["UntrustedInspection", "inspect_untrusted_text", "wrap_untrusted_data"]
