import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.llm.client import LlamaCppClient, ModelConfig, schema_for_native_generation
from src.llm.prompts import build_answer_eval_prompt, build_claim_verification_prompt, build_question_prompt
from src.llm.response_parser import LLMResponseError, parse_llm_json


class _Binder:
    def format_for_prompt(self, ids, max_chars_per_item=480):
        return "\n".join(ids)


class _FakeLlama:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create_chat_completion(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def assessment_prompt():
    return build_answer_eval_prompt(
        1, "How does replay work?", "The simulation uses a fixed step and seed.",
        "Project", "understanding", _Binder(), ["answer-1", "code-1"], "ai_only",
    )


class GrammarDiagnosticsTests(unittest.TestCase):
    def test_prompts_name_actual_output_limits_and_unknown_contract(self):
        system, _user, schema = assessment_prompt()
        self.assertIn("assessment <=90 characters", system)
        self.assertIn("follow_up <=70 characters", system)
        self.assertIn("brief abstention explanation <=60 characters", system)
        self.assertIn("the engine supplies a deterministic clarification", system)
        self.assertIn("ONLY exact, contiguous, verbatim substrings", system)
        self.assertIn("level 1 behavior states what code does", system)
        self.assertIn("level 2 mechanism explains how", system)
        self.assertIn("Internal details, formulas, or names alone do not establish a mechanism", system)
        self.assertIn("shortest self-contained, contiguous exact substrings", system)
        self.assertIn("Never copy the whole answer, function, or file", system)
        self.assertIn("Do not paraphrase, add ellipses, or join noncontiguous text", system)
        self.assertIn("Set reasoning_quotes=[] for behavior and mechanism", system)
        self.assertIn("exactly two distinct, non-overlapping, exact answer substrings", system)
        self.assertIn("For a supported judgment, cite exactly one current-turn answer ID and one code ID", system)
        self.assertIn("code quote must be executable, occur exactly once in its cited span", system)
        self.assertIn("match the question target when one is named", system)
        self.assertIn("Use only displayed IDs", system)
        self.assertIn("cite the causal operation the answer explains", system)
        self.assertIn("Do not claim more than the selected answer and code quotations jointly support", system)
        self.assertIn("outcome unknown or insufficient", system)
        self.assertIn("contribution=unspecified", system)
        self.assertIn("evidence_ids=[]", system)
        self.assertEqual(schema["properties"]["assessment"]["maxLength"], 280)
        self.assertEqual(schema["properties"]["follow_up"]["maxLength"], 180)
        self.assertEqual(schema["properties"]["reasoning_quotes"]["items"]["maxLength"], 160)
        self.assertEqual(schema["properties"]["answer_quote"]["maxLength"], 320)
        self.assertEqual(schema["properties"]["code_quote"]["maxLength"], 240)

        question_system, _question, question_schema = build_question_prompt(
            "understanding", "Project", "Probe implementation", 3, [], _Binder(),
            ["code-1"], "ai_only",
        )
        self.assertIn("reason in at most 100 characters", question_system)
        self.assertEqual(question_schema["properties"]["reason"]["maxLength"], 180)

    def test_claim_rationale_budget_is_prompt_only_and_schema_limit_stays_strict(self):
        system, _user, schema = build_claim_verification_prompt(
            "Project", [("Uses Python", "Uses Python")], _Binder(), ["code-1"],
        )
        self.assertIn("exactly one short rationale for each claim", system)
        self.assertIn("12–18 words", system)
        self.assertEqual(schema["properties"]["claims"]["items"]["properties"]["rationale"]["maxLength"], 240)
        base = {
            "claims": [{"id": "C1", "status": "unverifiable", "evidence_ids": [], "rationale": "Not enough evidence."}]
        }
        for field, text in (("rationale", "r" * 241),):
            invalid = json.loads(json.dumps(base))
            invalid["claims"][0][field] = text
            with self.assertRaises(LLMResponseError):
                parse_llm_json(json.dumps(invalid), schema)

    def test_observed_assessment_and_follow_up_length_categories_remain_rejected(self):
        _system, _user, schema = assessment_prompt()
        base = {
            "turn": 1, "area": "understanding", "outcome": "unknown",
            "demonstration": "none", "contribution": "unspecified",
            "answer_quote": "", "code_quote": "", "reasoning_quotes": [],
            "assessment": "Insufficient support.", "follow_up": None,
            "injection_detected": False, "evidence_ids": [],
        }
        for field, text in (("assessment", "a" * 281), ("follow_up", "f" * 181)):
            invalid = json.loads(json.dumps(base))
            invalid[field] = text
            with self.assertRaises(LLMResponseError):
                parse_llm_json(json.dumps(invalid), schema)

    def test_opt_in_only_removes_string_bounds_from_actual_assessment_grammar(self):
        _system, _user, schema = assessment_prompt()
        original = schema_for_native_generation(schema, "original")
        relaxed = schema_for_native_generation(schema, "without_string_bounds")
        self.assertIs(original, schema)
        props = relaxed["properties"]
        self.assertNotIn("minLength", props["reasoning_quotes"]["items"])
        self.assertNotIn("maxLength", props["reasoning_quotes"]["items"])
        self.assertEqual(props["reasoning_quotes"]["maxItems"], 2)
        self.assertTrue(props["reasoning_quotes"]["uniqueItems"])
        self.assertEqual(props["outcome"]["enum"], schema["properties"]["outcome"]["enum"])
        self.assertEqual(schema["properties"]["reasoning_quotes"]["items"]["maxLength"], 160)

    def test_generation_relaxation_does_not_relax_application_validation(self):
        system, user, schema = assessment_prompt()
        output = {
            "turn": 1, "area": "understanding", "outcome": "unknown",
            "demonstration": "none", "contribution": "unspecified",
            "answer_quote": "", "code_quote": "", "reasoning_quotes": [],
            "assessment": "x" * 281, "follow_up": None,
            "injection_detected": False, "evidence_ids": [],
        }
        fake = _FakeLlama({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}]})
        client = LlamaCppClient(ModelConfig(local_path="unused", sha256=None))
        client._llm = fake
        with patch.dict(os.environ, {"AI_IV_ASSESSMENT_GRAMMAR_MODE": "without_string_bounds"}):
            with self.assertRaises(LLMResponseError):
                client.generate_json(system, user, schema)
        native_schema = fake.kwargs["response_format"]["schema"]
        self.assertNotIn("maxLength", native_schema["properties"]["assessment"])
        self.assertEqual(schema["properties"]["assessment"]["maxLength"], 280)

    def test_t4_validated_simplified_grammar_is_default_and_original_is_selectable(self):
        system, user, schema = assessment_prompt()
        output = {
            "turn": 1, "area": "understanding", "outcome": "unknown",
            "demonstration": "none", "contribution": "unspecified",
            "answer_quote": "", "code_quote": "", "reasoning_quotes": [],
            "assessment": "Insufficient support.", "follow_up": None,
            "injection_detected": False, "evidence_ids": [],
        }
        fake = _FakeLlama({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}]})
        client = LlamaCppClient(ModelConfig(local_path="unused", sha256=None))
        client._llm = fake
        with patch.dict(os.environ, {}, clear=True):
            client.generate_json(system, user, schema)
        default_schema = fake.kwargs["response_format"]["schema"]
        self.assertNotIn("maxLength", default_schema["properties"]["assessment"])
        with patch.dict(os.environ, {"AI_IV_ASSESSMENT_GRAMMAR_MODE": "original"}):
            client.generate_json(system, user, schema)
        self.assertEqual(
            fake.kwargs["response_format"]["schema"]["properties"]["assessment"]["maxLength"],
            280,
        )
        self.assertEqual(schema["properties"]["assessment"]["maxLength"], 280)

    def test_length_finish_reason_is_rejected_and_raw_response_can_be_captured(self):
        system, user, schema = assessment_prompt()
        fake = _FakeLlama({
            "choices": [{"finish_reason": "length", "message": {"content": '{"cut":'}}],
            "usage": {"completion_tokens": 384},
        })
        client = LlamaCppClient(ModelConfig(local_path="unused", sha256=None))
        client._llm = fake
        with tempfile.TemporaryDirectory() as capture_dir:
            with patch.dict(os.environ, {"AI_IV_CAPTURE_RESPONSE_DIR": capture_dir}):
                with self.assertRaisesRegex(LLMResponseError, "incomplete generation"):
                    client.generate_json(system, user, schema)
            files = os.listdir(capture_dir)
            self.assertEqual(len(files), 1)
            capture = json.loads(open(os.path.join(capture_dir, files[0]), encoding="utf-8").read())
            self.assertEqual(capture["finish_reason"], "length")
            self.assertEqual(capture["usage"]["completion_tokens"], 384)
            self.assertEqual(capture["raw_content"], '{"cut":')

    def test_question_reason_over_existing_limit_is_rejected(self):
        _system, _user, schema = build_question_prompt(
            "understanding", "Project", "Probe implementation", 3, [], _Binder(),
            ["code-1"], "ai_only",
        )
        from src.llm.response_parser import parse_llm_json

        payload = {
            "question": "How does the module implement persistence?",
            "reason": "r" * 181, "area": "understanding", "evidence_ids": ["code-1"],
        }
        with self.assertRaises(LLMResponseError):
            parse_llm_json(json.dumps(payload), schema)


if __name__ == "__main__":
    unittest.main()
