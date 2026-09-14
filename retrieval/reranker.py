# retrieval/reranker.py
# Cross-encoder reranker. Scores (query, chunk) pairs jointly.
# Use after hybrid RRF so we only rerank a small candidate list.

from sentence_transformers import CrossEncoder

from config import settings


class CrossEncoderReranker:
    def __init__(self, model_name=None):
        model_name = model_name or settings.RERANKER_MODEL
        if not model_name:
            raise RuntimeError("RERANKER_MODEL is missing from .env")
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, top_k=4):
        if not candidates:
            return []

        pairs = [(query, candidate["text"]) for candidate in candidates]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        results = []
        for rank, (candidate, score) in enumerate(ranked[:top_k], start=1):
            item = dict(candidate)
            item["rank"] = rank
            item["rerank_score"] = float(score)
            item["score"] = float(score)
            results.append(item)
        return results


class RerankedHybridRetriever:
    # Hybrid produces a wider fused list; the cross-encoder reorders it.
    def __init__(self, hybrid_retriever, reranker, candidate_k=8):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(self, query, top_k=4, candidate_k=None):
        pool_k = candidate_k or self.candidate_k
        candidates = self.hybrid_retriever.retrieve(
            query,
            top_k=pool_k,
            candidate_k=pool_k,
        )
        return self.reranker.rerank(query, candidates, top_k=top_k)
