# evaluation/evaluator.py
# Run every golden question through retrieval and print a metric table.
# Precision / Recall / MRR use expected_evidence found in chunk text.
# golden_answer is stored for later faithfulness and correctness.

from config import settings
from evaluation.dataset import load_golden_dataset
from evaluation.retrieval_metrics import (
    as_evidence_list,
    contains_evidence,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from generation.generator import Generator, build_context
from evaluation.generation_metrics import (
    GenerationJudge,
    score_correctness,
    score_faithfulness,
)
from retrieval.vector_retriever import retrieve


def _chunks_from_results(results: list[dict]) -> list[dict]:
    # Vector search returns {rank, score, chunk}. BM25 returns a flat chunk dict.
    if not results:
        return []
    if "chunk" in results[0] and isinstance(results[0]["chunk"], dict):
        return [result["chunk"] for result in results]
    return results


def evaluate_retrieval(
    embedding_service=None,
    vector_store=None,
    records: list[dict] | None = None,
    top_k: int | None = None,
    chunk_strategy: str = "fixed",
    eval_ks: tuple[int, ...] | None = None,
    retrieve_fn=None,
    chunks: list[dict] | None = None,
    retriever_name: str = "vector",
) -> dict:
    records = records if records is not None else load_golden_dataset()
    eval_ks = eval_ks or settings.EVAL_KS
    search_k = max(top_k or settings.TOP_K, max(eval_ks))
    indexed_chunks = chunks if chunks is not None else list(vector_store.chunks)
    if retrieve_fn is None:
        retrieve_fn = lambda question, k: retrieve(
            question,
            embedding_service,
            vector_store,
            top_k=k,
        )
    rows = []

    for record in records:
        results = retrieve_fn(record["question"], search_k)
        retrieved_chunks = _chunks_from_results(results)
        retrieved_ids = [chunk["chunk_id"] for chunk in retrieved_chunks]
        retrieved_texts = [chunk["text"] for chunk in retrieved_chunks]
        evidence = as_evidence_list(record.get("expected_evidence"))

        row = {
            "question": record["question"],
            "golden_answer": record.get("golden_answer", ""),
            "evidence": evidence,
            "retrieved": retrieved_ids,
            "evidence_chunk_ids": [
                chunk["chunk_id"]
                for chunk in indexed_chunks
                if contains_evidence(chunk["text"], evidence)
            ],
            "mrr": reciprocal_rank(retrieved_texts, evidence),
        }
        for k in eval_ks:
            row[f"precision@{k}"] = precision_at_k(retrieved_texts, evidence, k)
            row[f"recall@{k}"] = recall_at_k(retrieved_texts, evidence, k)
        rows.append(row)

    count = len(rows) or 1
    averages = {"mrr": sum(row["mrr"] for row in rows) / count}
    for k in eval_ks:
        averages[f"precision@{k}"] = sum(row[f"precision@{k}"] for row in rows) / count
        averages[f"recall@{k}"] = sum(row[f"recall@{k}"] for row in rows) / count

    return {
        "rows": rows,
        "averages": averages,
        "chunks": indexed_chunks,
        "strategy": chunk_strategy,
        "retriever_name": retriever_name,
        "eval_ks": eval_ks,
    }


def print_evaluation_table(report: dict) -> None:
    rows = report["rows"]
    averages = report["averages"]
    eval_ks = report.get("eval_ks") or settings.EVAL_KS

    metric_headers = "".join(
        f"{'P@' + str(k):>5} {'R@' + str(k):>5} " for k in eval_ks
    )
    header = (
        f"{'Question':<40} "
        f"{'Ev#':>3} "
        f"{'Evidence@':<16} "
        f"{'Top-1':<12} "
        f"{metric_headers}"
        f"{'RR':>5}"
    )
    if report.get("retriever_name") == "v4-hybrid-ce":
        version = "V4 hybrid RRF + cross-encoder"
    elif report.get("retriever_name") == "hybrid+CE":
        version = "V4 hybrid RRF + cross-encoder"
    elif report.get("retriever_name") in {"v3-hybrid", "hybrid"}:
        version = "V3 hybrid RRF (vector + BM25)"
    elif report.get("retriever_name") == "bm25":
        version = "BM25 + section chunks"
    elif report.get("retriever_name") == "v2-section-vector":
        version = "V2 section + vector"
    elif report.get("retriever_name") == "v1-fixed-vector":
        version = "V1 fixed + vector"
    elif report.get("strategy") == "section":
        version = "V2 vector + section chunks"
    else:
        version = "V1 fixed"
    print()
    print(f"RETRIEVAL EVALUATION  ({version})")
    print("Recall = evidence spans found in top-k / all expected evidence spans.")
    print("Precision = retrieved chunks that contain any evidence / k.")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for row in rows:
        retrieved = row["retrieved"]
        top1 = retrieved[0] if retrieved else "-"
        evidence_at = ",".join(row["evidence_chunk_ids"]) or "-"
        metrics = "".join(
            f"{row[f'precision@{k}']:>5.2f} {row[f'recall@{k}']:>5.2f} "
            for k in eval_ks
        )
        print(
            f"{_short(row['question'], 40):<40} "
            f"{len(row['evidence']):>3} "
            f"{_short(evidence_at, 16):<16} "
            f"{top1:<12} "
            f"{metrics}"
            f"{row['mrr']:>5.2f}"
        )

    avg_metrics = "".join(
        f"{averages[f'precision@{k}']:>5.2f} {averages[f'recall@{k}']:>5.2f} "
        for k in eval_ks
    )
    print("-" * len(header))
    print(
        f"{'AVERAGE':<40} "
        f"{'':>3} "
        f"{'':<16} "
        f"{'':<12} "
        f"{avg_metrics}"
        f"{averages['mrr']:>5.2f}"
    )
    print("=" * len(header))
    if report.get("print_matrix", True):
        print_chunk_matrix(report)


def print_chunk_matrix(report: dict) -> None:
    chunks = report.get("chunks") or []
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if not chunk_ids:
        return

    print()
    print("CHUNKS IN THE INDEX")
    print("-" * 72)
    for chunk in chunks:
        preview = " ".join(chunk["text"].split())
        print(f"{chunk['chunk_id']}  [{chunk['start_char']}:{chunk['end_char']}]")
        print(f"  {_short(preview, 70)}")
        print()

    col_w = 12
    q_w = 34
    header = f"{'Question':<{q_w}} " + "".join(
        f"{chunk_id:<{col_w}}" for chunk_id in chunk_ids
    )
    print("QUESTION × CHUNK MATRIX")
    print("  E = chunk contains at least one expected_evidence span")
    print("  1/2/3/4 = retrieved rank   . = not retrieved")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for row in report["rows"]:
        cells = []
        for chunk_id in chunk_ids:
            marks = []
            if chunk_id in row["evidence_chunk_ids"]:
                marks.append("E")
            if chunk_id in row["retrieved"]:
                marks.append(str(row["retrieved"].index(chunk_id) + 1))
            cells.append("+".join(marks) if marks else ".")
        print(
            f"{_short(row['question'], q_w):<{q_w}} "
            + "".join(f"{cell:<{col_w}}" for cell in cells)
        )
    print("=" * len(header))


def evaluate_generation(
    retrieve_fn,
    chunks: list[dict],
    generator: Generator,
    judge: GenerationJudge,
    records: list[dict] | None = None,
    top_k: int | None = None,
    retriever_name: str = "",
    chunk_strategy: str = "section",
) -> dict:
    records = records if records is not None else load_golden_dataset()
    search_k = top_k or settings.TOP_K
    rows = []
    print(
        f"Generating and judging {len(records)} questions for {retriever_name}...",
        flush=True,
    )

    for record in records:
        results = retrieve_fn(record["question"], search_k)
        retrieved_chunks = _chunks_from_results(results)
        context = build_context(retrieved_chunks)
        generated = generator.generate(record["question"], retrieved_chunks)
        judged = judge.evaluate(
            question=record["question"],
            generated_answer=generated,
            golden_answer=record.get("golden_answer", ""),
            context=context,
        )
        rows.append({
            "question": record["question"],
            "golden_answer": record.get("golden_answer", ""),
            "generated_answer": generated,
            "retrieved_ids": [chunk.get("chunk_id", "") for chunk in retrieved_chunks],
            "correct": judged["correct"],
            "faithful": judged["faithful"],
            "score_correctness": score_correctness(judged),
            "score_faithfulness": score_faithfulness(judged),
            "rationale_correctness": judged["rationale_correctness"],
            "rationale_faithfulness": judged["rationale_faithfulness"],
        })

    count = len(rows) or 1
    averages = {
        "correctness": sum(row["score_correctness"] for row in rows) / count,
        "faithfulness": sum(row["score_faithfulness"] for row in rows) / count,
    }
    return {
        "rows": rows,
        "averages": averages,
        "chunks": chunks,
        "retriever_name": retriever_name,
        "strategy": chunk_strategy,
    }


def print_generation_table(report: dict) -> None:
    rows = report["rows"]
    averages = report["averages"]
    name = report.get("retriever_name", "")
    print()
    print(f"GENERATION EVALUATION  ({name})")
    print("Correctness = generated vs golden_answer. Faithfulness = generated vs retrieved context.")
    header = (
        f"{'Question':<40} "
        f"{'Corr':>5} "
        f"{'Faith':>6} "
        f"{'Generated answer'}"
    )
    print("=" * 110)
    print(header)
    print("-" * 110)
    for row in rows:
        print(
            f"{_short(row['question'], 40):<40} "
            f"{row['score_correctness']:>5.0f} "
            f"{row['score_faithfulness']:>6.0f} "
            f"{_short(row['generated_answer'].replace(chr(10), ' '), 58)}"
        )
    print("-" * 110)
    print(
        f"{'AVERAGE':<40} "
        f"{averages['correctness']:>5.2f} "
        f"{averages['faithfulness']:>6.2f}"
    )
    print("=" * 110)


def print_generation_comparison(reports: dict[str, dict]) -> None:
    names = list(reports.keys())
    col_w = 18
    print()
    print("GENERATION COMPARISON")
    print("Same dataset, LLM, prompt, temperature, and max tokens. Only retrieval changes.")
    print("=" * (14 + col_w * len(names)))
    print(f"{'Metric':<14}" + "".join(f"{name:>{col_w}}" for name in names))
    print("-" * (14 + col_w * len(names)))
    for key, label in (
        ("correctness", "Correctness"),
        ("faithfulness", "Faithfulness"),
    ):
        cells = "".join(
            f"{reports[name]['averages'][key]:>{col_w}.2f}" for name in names
        )
        print(f"{label:<14}{cells}")
    print("=" * (14 + col_w * len(names)))


def print_retriever_comparison(reports: dict[str, dict]) -> None:
    names = list(reports.keys())
    eval_ks = next(iter(reports.values())).get("eval_ks") or settings.EVAL_KS
    col_w = 18

    print()
    print("RETRIEVAL COMPARISON")
    print("Same golden dataset. Only the retrieval pipeline changes.")
    print("=" * (14 + col_w * len(names)))
    print(f"{'Metric':<14}" + "".join(f"{name:>{col_w}}" for name in names))
    print("-" * (14 + col_w * len(names)))

    labels = [("mrr", "MRR")]
    for k in eval_ks:
        labels.append((f"recall@{k}", f"R@{k}"))
        labels.append((f"precision@{k}", f"P@{k}"))

    for key, label in labels:
        cells = "".join(
            f"{reports[name]['averages'][key]:>{col_w}.2f}" for name in names
        )
        print(f"{label:<14}{cells}")
    print("=" * (14 + col_w * len(names)))


def print_version_comparison(
    report_v1: dict,
    report_v2: dict,
    focus_question: str,
) -> None:
    v1 = report_v1["averages"]
    v2 = report_v2["averages"]
    eval_ks = report_v1.get("eval_ks") or settings.EVAL_KS

    print()
    print("V1 FIXED  vs  V2 SECTION")
    print("Scored by expected_evidence lists.")
    print("=" * 56)
    print(f"{'Metric':<10} {'V1 fixed':>12} {'V2 section':>12} {'Delta':>10}")
    print("-" * 56)
    labels = [("mrr", "MRR")]
    for k in eval_ks:
        labels.append((f"recall@{k}", f"R@{k}"))
        labels.append((f"precision@{k}", f"P@{k}"))
    for key, label in labels:
        delta = v2[key] - v1[key]
        print(f"{label:<10} {v1[key]:>12.2f} {v2[key]:>12.2f} {delta:>+10.2f}")
    print("=" * 56)

    print()
    print(f"FOCUS QUESTION: {focus_question}")
    row_v1 = _row_for_question(report_v1, focus_question)
    row_v2 = _row_for_question(report_v2, focus_question)
    print(f"  Evidence spans ({len(row_v1['evidence'])}):")
    for item in row_v1["evidence"]:
        print(f"    - {item}")
    print(
        f"  V1 first evidence rank: {_evidence_rank(row_v1)}  "
        f"(in {','.join(row_v1['evidence_chunk_ids']) or 'none'})  "
        f"R@4={row_v1.get('recall@4', 0):.2f}"
    )
    print(
        f"  V2 first evidence rank: {_evidence_rank(row_v2)}  "
        f"(in {','.join(row_v2['evidence_chunk_ids']) or 'none'})  "
        f"R@4={row_v2.get('recall@4', 0):.2f}"
    )


def _row_for_question(report: dict, question: str) -> dict:
    for row in report["rows"]:
        if row["question"] == question:
            return row
    raise KeyError(f"Question not found in report: {question}")


def _evidence_rank(row: dict) -> int | str:
    for rank, chunk_id in enumerate(row["retrieved"], start=1):
        if chunk_id in row["evidence_chunk_ids"]:
            return rank
    return "not in top-k"


def _short(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: width - 3] + "..."
