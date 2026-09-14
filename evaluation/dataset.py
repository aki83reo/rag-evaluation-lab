# evaluation/dataset.py
# Load the golden questions used to score retrieval.

import json
from pathlib import Path

from config import settings


def load_golden_dataset(path: str | None = None) -> list[dict]:
    dataset_path = Path(path or settings.GOLDEN_DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")

    records = json.loads(dataset_path.read_text(encoding="utf-8").strip())
    if not isinstance(records, list):
        raise ValueError("Golden dataset must be a JSON list.")
    for record in records:
        if "question" not in record or "expected_evidence" not in record:
            raise ValueError(
                "Each golden record needs question and expected_evidence."
            )
    return records
