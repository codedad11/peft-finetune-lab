"""Training loop stub: simulates LoRA fine-tuning and exports an adapter."""

from __future__ import annotations

import json
from pathlib import Path

from .config import Adapter, LoraConfig, TrainingArgs
from .dataset import JsonlDataset


class Trainer:
    def __init__(self, config: LoraConfig, args: TrainingArgs):
        self.config = config
        self.args = args
        self.global_step = 0
        self.epoch = 0

    def train(self, dataset: JsonlDataset, adapter_name: str = "lora-adapter") -> Adapter:
        """Simulate training: iterate epochs/steps, then export adapter."""
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        steps_per_epoch = max(len(dataset) // self.args.batch_size, 1)

        for epoch in range(self.args.num_epochs):
            self.epoch = epoch + 1
            for _step in range(steps_per_epoch):
                self.global_step += 1
                if self.args.max_steps and self.global_step >= self.args.max_steps:
                    break

        adapter = Adapter(name=adapter_name, config=self.config, path=str(output_dir / adapter_name))
        adapter.mark_trained()

        meta = {
            "name": adapter.name,
            "config": self.config.model_dump(),
            "trained": adapter.trained,
            "final_step": self.global_step,
            "final_epoch": self.epoch,
        }
        (output_dir / f"{adapter_name}.json").write_text(json.dumps(meta, indent=2))

        return adapter
