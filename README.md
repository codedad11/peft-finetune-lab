# peft-finetune-lab

Fine-tuning / PEFT lab: LoRA adapter configuration, JSONL dataset loading, training-loop stub, and adapter export.

> Pilot project — offline-first stub (no torch/GPU). Real fine-tuning backends can be swapped in later.

## Concepts

- `LoraConfig`: rank, alpha, dropout, target modules for LoRA adapters.
- `TrainingArgs`: learning rate, batch size, epochs, output directory.
- `JsonlDataset`: loads instruction/input/output examples from JSONL.
- `Trainer`: runs the training loop stub and exports adapter metadata.

## Install

```bash
pip install -e .
```

## Quick start

```python
from peft_lab import JsonlDataset, LoraConfig, Trainer, TrainingArgs, load_dataset

ds = load_dataset("data.jsonl")
config = LoraConfig(r=8, lora_alpha=16)
args = TrainingArgs(learning_rate=2e-4, batch_size=4, num_epochs=3)
trainer = Trainer(config, args)
adapter = trainer.train(ds, adapter_name="my-lora")
print(adapter.path)  # ./adapters/my-lora
```

## Data format (JSONL)

```jsonl
{"id": "1", "instruction": "Summarize this", "input": "Long article...", "output": "Short summary."}
{"id": "2", "instruction": "Translate", "input": "Hello", "output": "Bonjour"}
```

## Run tests

```bash
pip install pytest
pytest
```

## Roadmap

- Real torch/peft backend (PEFT, bitsandbytes, TRL)
- Model loading from Hugging Face Hub
- Checkpointing and resume
- W&B / TensorBoard logging
- Adapter merging and export to GGUF
