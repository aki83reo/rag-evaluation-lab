# evaluation/retrieval_metrics.py
# Retrieval is scored against a list of expected_evidence spans.
# A chunk is relevant if it contains at least one of those spans.
# Recall counts how many distinct evidence spans appear in the top-k.
# golden_answer is unused here; it is for faithfulness/correctness later.


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def as_evidence_list(evidence) -> list[str]:
    if evidence is None:
        return []
    if isinstance(evidence, str):
        return [evidence] if evidence.strip() else []
    return [item for item in evidence if item and str(item).strip()]


def contains_evidence(text: str, evidence) -> bool:
    return any(
        _normalize(item) in _normalize(text)
        for item in as_evidence_list(evidence)
    )


def found_evidences(texts: list[str], evidence) -> list[str]:
    found = []
    for item in as_evidence_list(evidence):
        if any(_normalize(item) in _normalize(text) for text in texts):
            found.append(item)
    return found


def precision_at_k(retrieved_texts: list[str], evidence, k: int) -> float:
    top = retrieved_texts[:k]
    hits = sum(1 for text in top if contains_evidence(text, evidence))
    return hits / k


def recall_at_k(retrieved_texts: list[str], evidence, k: int) -> float:
    items = as_evidence_list(evidence)
    if not items:
        return 0.0
    top = retrieved_texts[:k]
    return len(found_evidences(top, items)) / len(items)


def reciprocal_rank(retrieved_texts: list[str], evidence) -> float:
    for rank, text in enumerate(retrieved_texts, start=1):
        if contains_evidence(text, evidence):
            return 1.0 / rank
    return 0.0
