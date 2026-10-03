"""JSONL dataset loading for fine-tuning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass
class Example:
    id: str
    instruction: str
    input: str
    output: str


class JsonlDataset:
    """In-memory dataset loaded from a JSONL file."""

    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)


def load_dataset(path: str) -> JsonlDataset:
    """Load examples from a JSONL file."""
    examples: list[Example] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(
                Example(
                    id=obj.get("id", ""),
                    instruction=obj["instruction"],
                    input=obj.get("input", ""),
                    output=obj["output"],
                )
            )
    return JsonlDataset(examples)
