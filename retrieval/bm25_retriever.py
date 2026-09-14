# retrieval/bm25_retriever.py
# Lexical BM25 retrieval. Scores chunks by query-term overlap.
# Common words are down-weighted; longer chunks are not automatically preferred.
# This file does not use embeddings or FAISS.

import re

from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks

        self.tokenized_corpus = [
            self._tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def retrieve(self, query, top_k=3):
        tokenized_query = self._tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []

        for rank, idx in enumerate(ranked_indices, start=1):
            chunk = self.chunks[idx]

            results.append({
                **chunk,
                "score": float(scores[idx]),
                "rank": rank
            })

        return results
