"""Deterministic llama.cpp GGUF client adapter with strict JSON schema parsing."""

from dataclasses import dataclass
import copy
import hashlib
import json
import os
import re
import sys
import threading
from queue import Empty, Queue
from threading import Thread, current_thread
from time import monotonic, perf_counter
from typing import Dict, Optional

from src.llm.response_parser import LLMResponseError, parse_llm_json, validate_response


def _is_interview_assessment_schema(schema: Dict[str, object]) -> bool:
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return isinstance(properties, dict) and {
        "reasoning_quotes", "assessment", "follow_up", "demonstration"
    }.issubset(properties)


def schema_for_native_generation(
    schema: Dict[str, object], mode: str = "without_string_bounds"
) -> Dict[str, object]:
    """Omit assessment string bounds only in native generation grammar.

    The successful reduced T4 diagnostic uses this mode by default. Set mode
    to ``original`` for an A/B baseline. The original schema is always used by
    ``parse_llm_json`` after generation, so length and uniqueness constraints
    remain mandatory at the application boundary.
    """

    if mode == "original" or not _is_interview_assessment_schema(schema):
        if mode not in {"original", "without_string_bounds"}:
            raise ValueError(f"Unsupported assessment grammar mode: {mode}")
        return schema
    if mode != "without_string_bounds":
        raise ValueError(f"Unsupported assessment grammar mode: {mode}")

    def strip_bounds(value):
        if isinstance(value, dict):
            return {
                key: strip_bounds(item)
                for key, item in value.items()
                if key not in {"minLength", "maxLength"}
            }
        if isinstance(value, list):
            return [strip_bounds(item) for item in value]
        return copy.deepcopy(value)

    return strip_bounds(schema)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a pinned local GGUF model."""

    model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
    filename: str = "qwen2.5-coder-7b-instruct-q5_k_m.gguf"
    local_path: Optional[str] = None
    revision: str = "13fb94bfda8c8cf22497dc57b78f391a9acb426a"
    sha256: Optional[str] = "586844eac4d6d6321689f0192c8aa8e69cd8625974a5cc2d925b1a03366e4d16"
    quantization: str = "Q5_K_M"
    n_ctx: int = 4096
    n_gpu_layers: int = -1
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 1
    seed: int = 42


class LocalLLMClient:
    """Interface for deterministic local JSON generation."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        self.config = config

    def is_available(self) -> bool:
        return False

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Dict[str, object],
    ) -> Dict[str, object]:
        raise NotImplementedError("Local LLM runtime is not configured.")


class InterviewRuntime:
    """One client per interview. A timed-out native call must never race a retry."""

    def __init__(self, client):
        self.client = client
        self.available = False
        self.error = "model not configured" if client is None else ""
        self.failures = []
        self.normalizations = []
        self.deadline = 0.0

    def begin(self, seconds=20):
        # Reserve the last tenth for validation, fallback and transport.
        self.deadline = monotonic() + seconds * 0.9

    def _bounded(self, operation):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        reply = Queue(maxsize=1)
        def run():
            started = perf_counter()
            self.client._trace(
                f"stage=bounded_worker_start name={current_thread().name} "
                f"thread_id={threading.get_ident()} remaining={remaining:.4f}s"
            ) if isinstance(self.client, LlamaCppClient) else None
            try:
                value = operation()
                if isinstance(self.client, LlamaCppClient):
                    self.client._trace(
                        f"stage=bounded_worker_complete thread_id={threading.get_ident()} "
                        f"elapsed={perf_counter() - started:.4f}s"
                    )
                reply.put((True, value))
            except Exception as exc:
                if isinstance(self.client, LlamaCppClient):
                    self.client._trace(
                        f"stage=bounded_worker_exception thread_id={threading.get_ident()} "
                        f"elapsed={perf_counter() - started:.4f}s "
                        f"error={type(exc).__name__} detail={str(exc)[:500]!r}"
                    )
                reply.put((False, exc))

        worker = Thread(target=run, daemon=True, name="ai-iv-native-call")
        worker.start()
        try:
            ok, value = reply.get(timeout=remaining)
        except Empty:
            # Native work may still be running. Quarantine this client.
            self.available = False
            self.error = "inference deadline exceeded"
            if isinstance(self.client, LlamaCppClient):
                self.client._trace(
                    f"stage=bounded_worker_timeout thread_id={worker.ident} "
                    f"alive={worker.is_alive()} elapsed_budget={remaining:.4f}s"
                )
            raise TimeoutError(self.error) from None
        if not ok:
            raise value
        return value

    def prepare(self):
        if self.client is None or self.error:
            return
        try:
            self.available = bool(self._bounded(self.client.is_available))
            if not self.available:
                self.error = getattr(self.client, "load_error", None) or "client unavailable"
        except Exception as exc:
            self.error = self.error or f"model initialization failed ({type(exc).__name__})"

    def generate(self, system, user, schema):
        if not self.available:
            raise LLMResponseError("offline model unavailable")
        output = self._bounded(lambda: self.client.generate_json(system, user, schema))
        # A scripted client must satisfy the same contract as the native adapter.
        return validate_response(output, schema)

    def failed(self, phase, exc):
        self.failures.append(f"{phase}: {type(exc).__name__}")
        if isinstance(self.client, LlamaCppClient):
            self.client._trace(
                f"stage=interview_validation_failure phase={phase} "
                f"error={type(exc).__name__} detail={str(exc)[:800]!r}"
            )

    def diagnostic(self):
        if not self.available:
            return f"Deterministic fallback ({self.error or 'unavailable'})."
        name = type(self.client).__name__
        failures = ", ".join(dict.fromkeys(self.failures))
        return f"Local evaluator {name} available." + (f" Fallbacks: {failures}." if failures else "")


class LlamaCppClient(LocalLLMClient):
    """Lazy-loading llama-cpp-python client enforcing greedy deterministic JSON output.

    Dependencies (`llama_cpp`) are imported only when loading
    a model so deterministic CPU/CI runs remain lightweight and dependency-free.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config=config)
        self._llm = None
        self._load_error: Optional[str] = None
        self._prompt_capture_index = 0
        self._response_capture_index = 0

    @staticmethod
    def _trace(message: str) -> None:
        if os.environ.get("AI_IV_RUNTIME_TRACE") == "1":
            print(
                f"[AI_IV_RUNTIME] thread={current_thread().name}:{threading.get_ident()} {message}",
                file=sys.stderr,
                flush=True,
            )

    def _capture_prompt(self, system: str, user: str, strict_schema: Dict[str, object],
                        generation_schema: Dict[str, object], mode: str) -> Optional[str]:
        capture_dir = os.environ.get("AI_IV_CAPTURE_PROMPT_DIR")
        if not capture_dir:
            return None
        os.makedirs(capture_dir, exist_ok=True)
        self._prompt_capture_index += 1
        path = os.path.join(capture_dir, f"prompt-{os.getpid()}-{self._prompt_capture_index:03d}.json")
        payload = {
            "model": self.config.model_id if self.config else None,
            "model_file": self.config.filename if self.config else None,
            "context_tokens": self.config.n_ctx if self.config else None,
            "max_output_tokens": self.config.max_tokens if self.config else None,
            "grammar_mode": mode,
            "system_prompt": system,
            "user_prompt": user,
            "generation_schema": generation_schema,
            "strict_validation_schema": strict_schema,
        }
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        return path

    def _capture_response(self, raw: object, finish_reason: object, usage: object,
                          elapsed_seconds: float) -> Optional[str]:
        capture_dir = os.environ.get("AI_IV_CAPTURE_RESPONSE_DIR")
        if not capture_dir:
            return None
        os.makedirs(capture_dir, exist_ok=True)
        self._response_capture_index += 1
        path = os.path.join(capture_dir, f"response-{os.getpid()}-{self._response_capture_index:03d}.json")
        payload = {
            "finish_reason": finish_reason,
            "usage": usage,
            "elapsed_seconds": round(elapsed_seconds, 6),
            "raw_content": raw,
        }
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        return path

    @classmethod
    def from_env(cls) -> Optional["LlamaCppClient"]:
        """Construct a client from env vars only when explicitly enabled."""
        model_path = os.environ.get("AI_IV_MODEL_PATH")
        repo_id = os.environ.get("AI_IV_MODEL_REPO_ID")
        filename = os.environ.get("AI_IV_MODEL_FILENAME")
        if not model_path and not (repo_id and filename):
            return None
        try:
            configured_sha = os.environ.get("AI_IV_MODEL_SHA256") or (
                "586844eac4d6d6321689f0192c8aa8e69cd8625974a5cc2d925b1a03366e4d16"
            )
            if not re.fullmatch(r"[0-9a-fA-F]{64}", configured_sha):
                raise ValueError("invalid model SHA-256 configuration")
            cfg = ModelConfig(
                model_id=repo_id or "local-gguf",
                filename=filename or os.path.basename(model_path or ""),
                local_path=model_path,
                revision=os.environ.get(
                    "AI_IV_MODEL_REVISION", "13fb94bfda8c8cf22497dc57b78f391a9acb426a"
                ),
                sha256=configured_sha,
                n_ctx=int(os.environ.get("AI_IV_N_CTX", "4096")),
                n_gpu_layers=int(os.environ.get("AI_IV_N_GPU_LAYERS", "-1")),
                max_tokens=int(os.environ.get("AI_IV_MAX_TOKENS", "512")),
                seed=int(os.environ.get("AI_IV_SEED", "42")),
            )
            if cfg.max_tokens <= 0 or cfg.n_ctx <= cfg.max_tokens:
                raise ValueError("invalid context or generation budget")
        except ValueError:
            client = cls(ModelConfig())
            client._load_error = "invalid numeric model configuration"
            return client
        return cls(cfg)

    def _ensure_loaded(self) -> bool:
        if self._llm is not None:
            return True
        if self._load_error is not None:
            return False
        assert self.config is not None
        try:
            model_path = self.config.local_path
            if not model_path:
                self._load_error = "offline runtime requires a pre-staged AI_IV_MODEL_PATH"
                return False
            if not os.path.isfile(model_path):
                self._load_error = "local model file missing"
                return False
            expected = self.config.sha256
            if expected:
                self._trace("stage=model_hash_start")
                digest = hashlib.sha256()
                with open(model_path, "rb") as model_file:
                    for block in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest().lower() != expected.lower():
                    self._load_error = "local model SHA-256 mismatch"
                    return False
                self._trace("stage=model_hash_complete")
            self._trace("stage=llama_cpp_import_start")
            from llama_cpp import Llama

            self._trace(
                f"stage=model_load_start n_ctx={self.config.n_ctx} "
                f"n_gpu_layers={self.config.n_gpu_layers}"
            )
            self._llm = Llama(
                model_path=model_path,
                n_ctx=self.config.n_ctx,
                n_gpu_layers=self.config.n_gpu_layers,
                seed=self.config.seed,
                verbose=False,
            )
            self._trace("stage=model_load_complete")
            return True
        except Exception as exc:
            self._load_error = f"model load failed ({type(exc).__name__})"
            self._trace(f"stage=model_load_failed error={type(exc).__name__}")
            return False

    def is_available(self) -> bool:
        return self._ensure_loaded()

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Dict[str, object],
    ) -> Dict[str, object]:
        if not self._ensure_loaded():
            raise LLMResponseError(f"LLM unavailable: {self._load_error or 'not loaded'}")
        assert self.config is not None
        assert self._llm is not None
        is_assessment = _is_interview_assessment_schema(schema)
        grammar_mode = (
            os.environ.get("AI_IV_ASSESSMENT_GRAMMAR_MODE", "without_string_bounds")
            if is_assessment else "original"
        )
        generation_schema = schema_for_native_generation(schema, grammar_mode)
        capture_path = self._capture_prompt(
            system_prompt, user_prompt, schema, generation_schema, grammar_mode
        )
        max_tokens = min(self.config.max_tokens, 384)
        self._trace(
            "stage=chat_completion_start "
            f"assessment={is_assessment} grammar_mode={grammar_mode} "
            f"system_chars={len(system_prompt)} user_chars={len(user_prompt)} "
            f"strict_schema_chars={len(json.dumps(schema, ensure_ascii=False))} "
            f"generation_schema_chars={len(json.dumps(generation_schema, ensure_ascii=False))} "
            f"n_ctx={self.config.n_ctx} max_tokens={max_tokens} "
            f"prompt_capture={capture_path or 'disabled'}"
        )
        call_started = perf_counter()
        try:
            res = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                seed=self.config.seed,
                # One bounded observation per call; the final report requires no generation.
                max_tokens=max_tokens,
                response_format={"type": "json_object", "schema": generation_schema},
            )
        except BaseException as exc:
            self._trace(
                f"stage=chat_completion_exception elapsed={perf_counter() - call_started:.4f}s "
                f"error={type(exc).__name__}"
            )
            raise
        finish_reason = res["choices"][0].get("finish_reason")
        self._trace(
            f"stage=chat_completion_complete elapsed={perf_counter() - call_started:.4f}s "
            f"finish_reason={finish_reason}"
        )
        if finish_reason == "length":
            self._capture_response(
                res.get("choices", [{}])[0].get("message", {}).get("content"),
                finish_reason, res.get("usage"), perf_counter() - call_started,
            )
            raise LLMResponseError("incomplete generation")
        raw_content = res["choices"][0]["message"]["content"]
        response_capture = self._capture_response(
            raw_content, finish_reason, res.get("usage"), perf_counter() - call_started,
        )
        try:
            return parse_llm_json(raw_content, schema)
        except LLMResponseError as exc:
            self._trace(
                f"stage=response_rejected error={str(exc)[:500]!r} "
                f"response_capture={response_capture or 'disabled'}"
            )
            raise
