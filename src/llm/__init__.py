"""Local LLM inference interface (reserved pending T4 model benchmarking)."""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a pinned local GGUF model."""

    model_id: str
    quantization: str = "Q4_K_M"
    n_ctx: int = 4096
    temperature: float = 0.0
    seed: int = 42


class LocalLLMClient:
    """Abstract interface for deterministic local inference (Milestone 4)."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        self.config = config

    def is_available(self) -> bool:
        return False

    def generate_json(self, system_prompt: str, user_prompt: str, schema: Dict[str, object]) -> Dict[str, object]:
        raise NotImplementedError("Local LLM runtime will be connected after T4 benchmarking.")
