"""Deterministic llama.cpp GGUF client adapter with strict JSON schema parsing."""

from contextlib import redirect_stdout
from dataclasses import dataclass
import os
import sys
from typing import Dict, Optional

from src.llm.response_parser import LLMResponseError, parse_llm_json


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a pinned local GGUF model."""

    model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
    filename: str = "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    local_path: Optional[str] = None
    quantization: str = "Q4_K_M"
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


class LlamaCppClient(LocalLLMClient):
    """Lazy-loading llama-cpp-python client enforcing greedy deterministic JSON output.

    Dependencies (`llama_cpp`, `huggingface_hub`) are imported only when loading
    a model so deterministic CPU/CI runs remain lightweight and dependency-free.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config=config)
        self._llm = None
        self._load_error: Optional[str] = None

    @classmethod
    def from_env(cls) -> Optional["LlamaCppClient"]:
        """Construct a client from env vars only when explicitly enabled."""
        model_path = os.environ.get("AI_IV_MODEL_PATH")
        repo_id = os.environ.get("AI_IV_MODEL_REPO_ID")
        filename = os.environ.get("AI_IV_MODEL_FILENAME")
        if not model_path and not (repo_id and filename):
            return None
        cfg = ModelConfig(
            model_id=repo_id or "local-gguf",
            filename=filename or os.path.basename(model_path or ""),
            local_path=model_path,
            n_ctx=int(os.environ.get("AI_IV_N_CTX", "4096")),
            n_gpu_layers=int(os.environ.get("AI_IV_N_GPU_LAYERS", "-1")),
            max_tokens=int(os.environ.get("AI_IV_MAX_TOKENS", "512")),
            seed=int(os.environ.get("AI_IV_SEED", "42")),
        )
        return cls(cfg)

    def _ensure_loaded(self) -> bool:
        if self._llm is not None:
            return True
        if self._load_error is not None:
            return False
        assert self.config is not None
        try:
            with redirect_stdout(sys.stderr):
                from llama_cpp import Llama

                model_path = self.config.local_path
                if not model_path:
                    from huggingface_hub import hf_hub_download

                    model_path = hf_hub_download(
                        repo_id=self.config.model_id,
                        filename=self.config.filename,
                    )
                elif not os.path.isfile(model_path):
                    self._load_error = f"Model file not found: {model_path}"
                    return False

                self._llm = Llama(
                    model_path=model_path,
                    n_ctx=self.config.n_ctx,
                    n_gpu_layers=self.config.n_gpu_layers,
                    seed=self.config.seed,
                    verbose=False,
                )
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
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
        with redirect_stdout(sys.stderr):
            res = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                seed=self.config.seed,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object", "schema": schema},
            )
        raw_content = res["choices"][0]["message"]["content"]
        return parse_llm_json(raw_content, schema)
