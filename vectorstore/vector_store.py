# vectorstore/vector_store.py
# Stores chunk embeddings in FAISS and can search them.
# This file does not create embeddings. It only indexes and looks up vectors.

import faiss
import numpy as np


class VectorStore:
    def __init__(self):
        # index: the FAISS object that holds vectors.
        # chunks: the original chunk dicts, in the same order as the vectors.
        # FAISS only stores numbers, so we keep text/metadata ourselves.
        self.index = None
        self.chunks = []

    def build(self, embeddings, chunks):
        # FAISS wants a 2D float32 array: one row per chunk.
        embeddings = np.array(embeddings).astype("float32")

        # shape is (num_chunks, vector_size). MiniLM uses 384.
        dimension = embeddings.shape[1]

        # IndexFlatIP = exact inner product, no approximation.
        # With normalized embeddings, a higher score means more similar.
        self.index = faiss.IndexFlatIP(dimension)

        # add() writes every row into the index. Row 0 matches chunks[0].
        self.index.add(embeddings)

        # Keep the chunk dicts so search() can return text, not just IDs.
        self.chunks = chunks

    def search(self, query_embedding, top_k=3):
        # FAISS search expects a 2D array, even for one query: shape (1, dim).
        query_embedding = np.array(
            [query_embedding]
        ).astype("float32")

        # scores: similarity values. indices: row numbers in self.chunks.
        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        # indices[0] is the ranked list for our single query.
        for rank, idx in enumerate(indices[0]):
            # FAISS returns -1 when top_k is larger than the index.
            if idx < 0:
                continue
            results.append({
                "rank": rank + 1,
                "score": float(scores[0][rank]),
                "chunk": self.chunks[idx]
            })

        return results
