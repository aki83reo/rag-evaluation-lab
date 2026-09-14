# embeddings/embedding_service.py
# Turns text into vectors. Does not search or store anything.
# The model name comes from EMBEDDING_MODEL in .env, not from this file.

from sentence_transformers import SentenceTransformer

from config import settings


class EmbeddingService:
    def __init__(self, model_name=None):
        # Prefer an explicit argument, otherwise read config (.env).
        model_name = model_name or settings.EMBEDDING_MODEL
        if not model_name:
            raise RuntimeError("EMBEDDING_MODEL is missing from .env")

        # First run downloads weights from Hugging Face; later runs reuse them.
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        # texts: list of chunk strings, in the same order as the chunk list.
        # convert_to_numpy=True returns a numpy matrix, not torch tensors.
        # normalize_embeddings=True makes each vector length 1, so inner
        # product in FAISS equals cosine similarity.
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def embed_query(self, query):
        # Must use the same model as embed_documents.
        # encode() always wants a list, so we wrap the query and take [0].
        return self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]
