# retrieval/vector_retriever.py
# Semantic retrieval. HybridRetriever expects the same retrieve() shape as BM25:
# a flat chunk dict plus rank and score.


def embed_chunks(embedding_service, chunks):
    # Pull only the text out of each chunk dict, then embed.
    # Result order matches the chunk list so FAISS row i = chunks[i].
    texts = [
        chunk["text"]
        for chunk in chunks
    ]
    return embedding_service.embed_documents(texts)


def build_vector_store(vector_store, embeddings, chunks):
    vector_store.build(embeddings, chunks)
    return vector_store


def retrieve(question, embedding_service, vector_store, top_k=3):
    query_embedding = embedding_service.embed_query(question)
    return vector_store.search(query_embedding, top_k=top_k)


class VectorRetriever:
    def __init__(self, embedding_service, vector_store):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(self, query, top_k=3):
        hits = retrieve(query, self.embedding_service, self.vector_store, top_k)
        results = []
        for item in hits:
            chunk = item["chunk"]
            results.append({
                **chunk,
                "score": item["score"],
                "rank": item["rank"],
            })
        return results
