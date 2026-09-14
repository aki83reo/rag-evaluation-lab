# RAG Evaluation Lab

Learning project for measuring RAG by swapping one component at a time: chunking, retrieval, reranking, then generation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put your OpenAI key in `.env`. Do not commit `.env`.

## Run

```bash
python main.py
```

This evaluates five retrieval pipelines on the same golden dataset, then generates answers with the same LLM and scores correctness and faithfulness.

| Version | Pipeline |
|---|---|
| V1 | Fixed-size chunks + vector retrieval |
| V2 | Section chunks + vector retrieval |
| BM25 | Section chunks + BM25 |
| V3 | Section chunks + Vector + BM25 + RRF |
| V4 | V3 + cross-encoder reranker |
