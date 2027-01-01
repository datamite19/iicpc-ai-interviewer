
"""Strict JSON response parsing and schema validation for local LLM outputs.

The parser deliberately rejects malformed output instead of attempting
to repair or guess the model's intended response.
"""

import json
from typing import Dict, List

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


class LLMResponseError(ValueError):
    """Raised when an LLM response is malformed or violates its schema."""


def _reject_constant(value: str) -> None:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(f"Invalid JSON constant: {value}")


def _reject_duplicate_keys(pairs: list) -> dict:
    """Reject duplicate keys rather than silently overwriting values."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value

    return result


def parse_llm_json(
    raw_text: str,
    schema: Dict[str, object],
) -> Dict[str, object]:
    """Parse an LLM response and validate it against a JSON Schema.

    Args:
        raw_text: Raw text returned by the local model.
        schema: JSON Schema describing the expected response.

    Returns:
        A validated dictionary.

    Raises:
        LLMResponseError: If parsing or validation fails.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseError("LLM response is empty.")

    if not isinstance(schema, dict) or not schema:
        raise LLMResponseError("A non-empty JSON Schema is required.")

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise LLMResponseError(
            f"Invalid JSON Schema: {exc.message}"
        ) from exc

    try:
        payload = json.loads(
            raw_text.strip(),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise LLMResponseError(
            f"Invalid JSON response: {exc}"
        ) from exc

    return validate_response(payload, schema)


def validate_response(payload, schema):
    """Check decoded client responses too, including duplicate logical IDs."""
    if not isinstance(payload, dict):
        raise LLMResponseError(
            "Expected a JSON object as the top-level response."
        )

    validator = Draft202012Validator(schema)
    errors: List[str] = []

    for error in validator.iter_errors(payload):
        location = ".".join(str(part) for part in error.absolute_path)
        location = location or "<root>"
        errors.append(f"{location}: {error.message}")

    if errors:
        errors.sort()
        raise LLMResponseError(
            "Response failed schema validation: " + "; ".join(errors)
        )

    for field, key in (("claims", "id"), ("projects", "name"), ("job_fit", "id")):
        entries = payload.get(field)
        if isinstance(entries, list):
            keys = [item[key] for item in entries if isinstance(item, dict) and key in item]
            if any(not isinstance(k, str) or not k.strip() for k in keys):
                raise LLMResponseError(f"Invalid {field} identifier")
            if len(set(keys)) != len(keys):
                raise LLMResponseError(f"Duplicate {field} identifier")
    return payload
