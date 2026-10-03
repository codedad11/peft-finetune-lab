"""Fine-Tuning / PEFT Lab.

Offline-first scaffold: LoRA adapter configuration, JSONL dataset loading,
training-loop stub, and adapter export. Swap in real torch/peft backends
for live fine-tuning.
"""

from .config import LoraConfig, TrainingArgs
from .dataset import JsonlDataset, load_dataset
from .trainer import Trainer, Adapter

__all__ = ["LoraConfig", "TrainingArgs", "JsonlDataset", "load_dataset", "Trainer", "Adapter"]
__version__ = "0.1.0"
