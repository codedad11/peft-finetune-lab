"""Tests for peft-finetune-lab (offline, no torch)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from peft_lab import Adapter, JsonlDataset, LoraConfig, Trainer, TrainingArgs, load_dataset


def make_jsonl(tmp: Path, n: int = 8) -> str:
    path = tmp / "data.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "id": str(i),
                        "instruction": f"Task {i}",
                        "input": f"input {i}",
                        "output": f"output {i}",
                    }
                )
                + "\n"
            )
    return str(path)


def test_trainer_runs_and_exports_adapter():
    with tempfile.TemporaryDirectory() as tmp:
        ds = load_dataset(make_jsonl(Path(tmp), n=8))
        assert len(ds) == 8

        config = LoraConfig(r=8, lora_alpha=16)
        args = TrainingArgs(learning_rate=2e-4, batch_size=2, num_epochs=2, output_dir=tmp)
        trainer = Trainer(config, args)

        adapter = trainer.train(ds, adapter_name="my-lora")
        assert adapter.trained is True
        assert trainer.global_step == 8
        assert trainer.epoch == 2

        meta_path = Path(tmp) / "my-lora.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text())
        assert meta["trained"] is True
        assert meta["final_step"] == 8
