# ingestion/chunker.py
# Owns chunking strategies. main.py only calls chunk_text().
# V1: fixed-size character windows with overlap (chunker=simple).
# V2: one chunk per numbered policy section (chunker=section).

import re
from typing import List, Dict

SECTION_HEADING_RE = re.compile(r"^(\d+)\.\s+(.+)$", re.MULTILINE)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    strategy: str = "fixed",
) -> List[Dict]:
    if strategy == "fixed":
        return _chunk_fixed_size(text, chunk_size, overlap)
    if strategy == "section":
        return _chunk_by_section(text)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")


def _chunk_fixed_size(
    text: str,
    chunk_size: int,
    overlap: int,
) -> List[Dict]:
    chunks = []
    start = 0
    chunk_id = 1

    while start < len(text):
        end = start + chunk_size
        piece = text[start:end]
        chunks.append({
            "chunker": "simple",
            "chunk_id": f"chunk_{chunk_id:03d}",
            "text": piece,
            "start_char": start,
            "end_char": min(end, len(text)),
        })
        chunk_id += 1
        start = end - overlap

    return chunks


def _chunk_by_section(text: str) -> List[Dict]:
    # Each "1. Title" ... "2. Title" block becomes one logical chunk.
    headings = list(SECTION_HEADING_RE.finditer(text))
    chunks = []

    for index, match in enumerate(headings):
        start = match.start()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        section_number = int(match.group(1))
        title = match.group(2).strip()
        piece = text[start:end].strip()
        chunks.append({
            "chunker": "section",
            "chunk_id": f"section_{section_number:02d}",
            "section": f"{section_number}. {title}",
            "text": piece,
            "start_char": start,
            "end_char": end,
        })

    return chunks
