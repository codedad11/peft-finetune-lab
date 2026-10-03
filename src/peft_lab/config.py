"""Configuration for LoRA adapters and training."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class LoraConfig(BaseModel):
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = ["q_proj", "v_proj"]
    bias: str = "none"


class TrainingArgs(BaseModel):
    learning_rate: float = 2e-4
    batch_size: int = 4
    num_epochs: int = 3
    max_steps: Optional[int] = None
    output_dir: str = "./adapters"


class Adapter:
    """Represents a trained LoRA adapter (metadata + weights stub)."""

    def __init__(self, name: str, config: LoraConfig, path: str):
        self.name = name
        self.config = config
        self.path = path
        self.trained = False

    def mark_trained(self) -> None:
        self.trained = True
