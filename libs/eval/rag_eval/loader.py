"""Loads the golden QA set used for both the eval harness and contract-style
retrieval sanity checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict


class GoldenQA(TypedDict):
    id: str
    question: str
    ground_truth: str
    query_class: str


def load_golden_qa(path: str | Path) -> list[GoldenQA]:
    path = Path(path)
    items: list[GoldenQA] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items
