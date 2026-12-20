# RAG Evaluation Lab

A learning project for measuring Retrieval-Augmented Generation **one component at a time**.

The same security-policy document and golden question set are run through five retrieval pipelines. Generation always uses the same LLM, prompt, temperature, and max tokens. The only variable is how context is retrieved.

The main result from this round:

**Better retrieval does not automatically produce better answers.**

![RAG evaluation: better retrieval is not automatically better answers](docs/rag-evaluation-results.png)

The left chart is retrieval quality. The right chart is generation quality. Hybrid + cross-encoder (V4) is the strongest retriever. Fixed-size chunks + vector search (V1) still produced the most correct answers.

---

## What was evaluated

Every version follows the same path:

```text
Question
  → Retriever (this is the only thing that changes)
  → Top-K chunks
  → Shared generator prompt + LLM
  → Generated answer
  → Retrieval metrics + generation metrics
```

| Version | Chunking | Retrieval |
|---|---|---|
| **V1** | Fixed-size windows (500 chars, 50 overlap) | Dense vector (MiniLM + FAISS) |
| **V2** | One chunk per numbered policy section | Dense vector (MiniLM + FAISS) |
| **BM25** | Section chunks | Lexical BM25 |
| **V3** | Section chunks | Vector + BM25 fused with Reciprocal Rank Fusion |
| **V4** | Section chunks | V3, then a cross-encoder reranker |

Shared settings:

| Setting | Value |
|---|---|
| Document | `data/documents/security_policy.txt` |
| Golden set | 24 questions in `data/golden/golden_dataset.json` |
| Top-K returned to the LLM | 4 |
| Hybrid candidate pool | 8 from vector + 8 from BM25 |
| RRF `k` | 60 |
| Embedding model | `all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generator / judge LLM | `gpt-4o-mini` |
| Temperature | 0 |
| Max tokens | 256 |

---

## Golden dataset

Each record looks like:

```json
{
  "question": "How long must security logs be retained?",
  "golden_answer": "180 days.",
  "expected_evidence": [
    "Security logs must be retained for 180 days."
  ]
}
```

| Field | Used for |
|---|---|
| `expected_evidence` | Retrieval only: Precision@K, Recall@K, MRR |
| `golden_answer` | Generation correctness |
| Retrieved chunk text | Generation faithfulness |

`golden_answer` is never used to score retrieval.

---

## Metrics

### Retrieval

A retrieved chunk is **relevant** if its text contains at least one `expected_evidence` span.

| Metric | Meaning |
|---|---|
| **Precision@K** | Of the top K chunks, how many contain any expected evidence |
| **Recall@K** | Of all expected evidence spans, how many appear somewhere in the top K |
| **MRR** | `1 / rank` of the first relevant chunk. 1.00 means the first result is always relevant |

Reported at K = 1, 2, 3, 4.

### Generation

The generator is grounded. It may only use retrieved context. If the context does not support an answer, it must say:

```text
I don't know based on the provided context.
```

An isolated LLM judge scores two independent properties:

| Metric | Compares | Question it answers |
|---|---|---|
| **Correctness** | generated answer vs `golden_answer` | Did the model convey the same facts? Wording can differ. |
| **Faithfulness** | generated answer vs **retrieved context only** | Are the claims supported by what was retrieved? |

These can disagree. Example:

| | Value |
|---|---|
| Golden answer | 180 days |
| Retrieved context | Security logs must be retained for 90 days. |
| Generated answer | 90 days |
| Correctness | false |
| Faithfulness | true |

The model followed the supplied context, but the context did not contain the right policy fact.

---

## Results

24-question golden set. Same LLM, prompt, and generation settings for every version.

### Retrieval

| Metric | V1 Fixed + Vector | V2 Section + Vector | BM25 | V3 Hybrid RRF | V4 Hybrid + CE |
|---|---:|---:|---:|---:|---:|
| **P@1** | 0.96 | 0.96 | 0.83 | 0.96 | **1.00** |
| **P@2** | 0.60 | 0.58 | 0.56 | 0.62 | **0.67** |
| **P@3** | **0.49** | 0.44 | 0.42 | 0.44 | 0.44 |
| **P@4** | **0.36** | 0.35 | 0.33 | 0.33 | 0.35 |
| **R@1** | 0.77 | 0.76 | 0.68 | 0.76 | **0.78** |
| **R@2** | 0.88 | 0.84 | 0.84 | 0.87 | **0.92** |
| **R@3** | **1.00** | 0.92 | 0.88 | 0.90 | 0.92 |
| **R@4** | **1.00** | 0.94 | 0.91 | 0.90 | 0.94 |
| **MRR** | 0.97 | 0.98 | 0.91 | 0.98 | **1.00** |

### Generation

| Metric | V1 Fixed + Vector | V2 Section + Vector | BM25 | V3 Hybrid RRF | V4 Hybrid + CE |
|---|---:|---:|---:|---:|---:|
| **Correctness** | **1.00** | 0.88 | 0.79 | 0.83 | 0.88 |
| **Faithfulness** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Faithfulness is saturated for every version because the generator is forbidden from using outside knowledge and is allowed to abstain.

---

## Which one is better?

There is no single winner. Retrieval ranking and answer correctness peak on different pipelines.

### Best retriever: V4 (Hybrid + cross-encoder)

V4 is the strongest ranking stack on this dataset:

- MRR **1.00** — the first chunk is always relevant
- P@1 **1.00**
- R@2 **0.92** — the highest recall at the cutoff that actually matters for a 4-chunk context window

What each retrieval step added:

1. **BM25 alone is the weakest retriever.** It misses semantically similar wording (MRR 0.91, P@1 0.83).
2. **Dense vector search is already strong.** V2 section + vector is close to hybrid on MRR (0.98).
3. **Hybrid RRF helps a little** by combining lexical hits with semantic hits (better P@2 than vector alone).
4. **The cross-encoder is the retrieval win.** It re-scores the hybrid candidate list as `(question, chunk)` pairs and produces the best top-of-rank list.

V1 also looks strong on R@3 and R@4 (**1.00**). That is mostly a chunking artifact: 500-character windows often span more than one policy section, so more evidence is packed into fewer chunks. That inflates recall. It does not mean V1 ranks individual sections more cleanly than V4.

### Best generator context: V1 (fixed-size chunks + vector)

V1 is the only pipeline that scored **1.00 correctness**.

V2, V3, and V4 all use section chunks. Those chunks are cleaner for retrieval metrics, but each chunk is narrower. A multi-fact question can drop correctness if one needed section is missing from the top 4, even when ranking is otherwise excellent.

V1's larger overlapping windows often put several adjacent rules in the same context, so the LLM has more of the golden facts available.

### Weakest overall: BM25

BM25 had the lowest retrieval MRR (**0.91**) and the lowest generation correctness (**0.79**). Lexical overlap is not enough for this policy corpus when questions are paraphrased.

### Practical takeaway

| If you optimize for… | Prefer |
|---|---|
| Putting the right section first | **V4 Hybrid + CE** |
| Getting every fact into the prompt on a small policy doc | **V1 fixed windows** (or larger section-aware chunks) |
| Cheap lexical baseline | BM25, but do not stop there |
| Grounded answers that do not hallucinate | The strict generator prompt — faithfulness was 1.00 on every version |

The next useful experiment is not another retriever. It is chunking: keep V4 ranking, but give the reranker richer section (or parent-document) text so retrieval quality and answer completeness move together.

---

## How a run works

`main.py` owns orchestration only. Chunking, retrieval, generation, and scoring stay in their modules.

```text
main.py
  → load security_policy.txt
  → chunk two ways: fixed (V1) and section (V2–V4)
  → build two FAISS indexes
  → evaluate each retriever:
        Precision / Recall / MRR against expected_evidence
        generate answers
        judge correctness vs golden_answer
        judge faithfulness vs retrieved context
  → print per-version tables and a final comparison
```

Project layout:

```text
config/           experiment knobs from .env
data/documents/   source policy
data/golden/      24 evaluation questions
ingestion/        fixed and section chunkers
embeddings/       MiniLM embedding service
vectorstore/      FAISS wrapper
retrieval/        vector, BM25, hybrid RRF, cross-encoder
generation/       shared grounded LLM prompt
evaluation/       retrieval metrics, LLM judge, tables
docs/             result charts
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put your OpenAI key in `.env`. Do not commit `.env`. `.gitignore` already excludes it.

```bash
python main.py
```

The full evaluation retrieves locally, then makes one generation call and one judge call per question per version (24 questions × 5 versions × 2 LLM calls).


## Work with me

Building an AI agent with MCP tools? I offer 1:1 AI security reviews and Agentic AI mentoring on weekends (IST):

**[Book a session on Topmate](https://topmate.io/ashis_deb)** — agent threat modelling, MCP tool permissions, prompt-injection defence, and GenAI/AI-security interview prep.
