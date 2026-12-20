
import pytest

from src.llm.response_parser import (
    LLMResponseError,
    parse_llm_json,
)


SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "area": {
            "type": "string",
            "enum": ["ownership", "understanding", "design_reasoning"],
        },
    },
    "required": ["question", "area"],
    "additionalProperties": False,
}


def test_valid_response():
    raw = '{"question": "Explain your implementation.", "area": "understanding"}'

    result = parse_llm_json(raw, SCHEMA)

    assert result["question"] == "Explain your implementation."
    assert result["area"] == "understanding"


def test_invalid_json():
    with pytest.raises(LLMResponseError):
        parse_llm_json('{"question": ', SCHEMA)


def test_missing_required_field():
    raw = '{"question": "Explain your implementation."}'

    with pytest.raises(LLMResponseError):
        parse_llm_json(raw, SCHEMA)


def test_invalid_question_type():
    raw = '{"question": 123, "area": "understanding"}'

    with pytest.raises(LLMResponseError):
        parse_llm_json(raw, SCHEMA)


def test_extra_fields_rejected():
    raw = (
        '{"question": "Explain your code.", '
        '"area": "understanding", "score": 100}'
    )

    with pytest.raises(LLMResponseError):
        parse_llm_json(raw, SCHEMA)


def test_duplicate_json_keys_rejected():
    raw = (
        '{"question": "First", '
        '"question": "Second", '
        '"area": "understanding"}'
    )

    with pytest.raises(LLMResponseError):
        parse_llm_json(raw, SCHEMA)


def test_markdown_wrapped_json_rejected():
    raw = '```json\n{"question": "Test", "area": "understanding"}\n```'

    with pytest.raises(LLMResponseError):
        parse_llm_json(raw, SCHEMA)


def test_invalid_schema_rejected():
    invalid_schema = {"type": "not-a-valid-json-type"}

    with pytest.raises(LLMResponseError):
        parse_llm_json('{"question": "Test"}', invalid_schema)
