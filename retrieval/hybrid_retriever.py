# retrieval/hybrid_retriever.py
# Reciprocal Rank Fusion of vector ranks and BM25 ranks.
# Do not add raw scores: they live on different scales.
# score(chunk) = sum 1 / (rrf_k + rank_in_list)

class HybridRetriever:
    def __init__(
        self,
        vector_retriever,
        bm25_retriever,
        rrf_k=60
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query, top_k=4, candidate_k=8):
        # Pull a wider candidate pool from each retriever, then fuse.
        vector_results = self.vector_retriever.retrieve(
            query,
            top_k=candidate_k
        )

        bm25_results = self.bm25_retriever.retrieve(
            query,
            top_k=candidate_k
        )

        fused = {}

        for rank, result in enumerate(vector_results, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0
                }
            fused[chunk_id]["rrf_score"] += (
                1 / (self.rrf_k + rank)
            )

        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0
                }
            fused[chunk_id]["rrf_score"] += (
                1 / (self.rrf_k + rank)
            )

        ranked = sorted(
            fused.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        final = []
        for rank, item in enumerate(ranked[:top_k], start=1):
            item = dict(item)
            item["rank"] = rank
            item["score"] = item["rrf_score"]
            final.append(item)
        return final
