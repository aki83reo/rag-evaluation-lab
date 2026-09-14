# main.py
# Central orchestrator. Runs retrieval + generation eval for every version.
# The only variable is the retriever. LLM, prompt, and settings stay fixed.

from config import settings
from embeddings.embedding_service import EmbeddingService
from evaluation.dataset import load_golden_dataset
from evaluation.evaluator import (
    evaluate_generation,
    evaluate_retrieval,
    print_evaluation_table,
    print_generation_comparison,
    print_generation_table,
    print_retriever_comparison,
)
from evaluation.generation_metrics import GenerationJudge
from generation.generator import Generator
from ingestion.chunker import chunk_text
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker, RerankedHybridRetriever
from retrieval.vector_retriever import VectorRetriever, embed_chunks, build_vector_store
from utils import load_security_policy
from vectorstore.vector_store import VectorStore


class SecureRAGEval:
    """Owns the pipeline order. It does not implement chunking or retrieval."""

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.reranker = CrossEncoderReranker()
        self.generator = Generator()
        self.judge = GenerationJudge()

    def load_documents(self) -> str:
        return load_security_policy()

    def _retrieve_fn(self, retriever, name):
        def retrieve_fn(question, top_k):
            if name in {"v3-hybrid", "v4-hybrid-ce"}:
                return retriever.retrieve(
                    question,
                    top_k=top_k,
                    candidate_k=settings.CANDIDATE_K,
                )
            return retriever.retrieve(question, top_k=top_k)

        return retrieve_fn

    def run(self, question: str | None = None) -> None:
        document = self.load_documents()
        records = load_golden_dataset()

        fixed_chunks = chunk_text(
            document,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
            strategy="fixed",
        )
        section_chunks = chunk_text(
            document,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
            strategy="section",
        )

        fixed_store = VectorStore()
        build_vector_store(
            fixed_store,
            embed_chunks(self.embedding_service, fixed_chunks),
            fixed_chunks,
        )
        section_store = VectorStore()
        build_vector_store(
            section_store,
            embed_chunks(self.embedding_service, section_chunks),
            section_chunks,
        )

        v1 = VectorRetriever(self.embedding_service, fixed_store)
        v2 = VectorRetriever(self.embedding_service, section_store)
        bm25 = BM25Retriever(section_chunks)
        hybrid = HybridRetriever(v2, bm25, rrf_k=settings.RRF_K)
        v4 = RerankedHybridRetriever(
            hybrid,
            self.reranker,
            candidate_k=settings.CANDIDATE_K,
        )

        pipelines = (
            ("v1-fixed-vector", v1, fixed_chunks, "fixed"),
            ("v2-section-vector", v2, section_chunks, "section"),
            ("bm25", bm25, section_chunks, "section"),
            ("v3-hybrid", hybrid, section_chunks, "section"),
            ("v4-hybrid-ce", v4, section_chunks, "section"),
        )

        if question:
            sample = v4.retrieve(
                question,
                top_k=settings.TOP_K,
                candidate_k=settings.CANDIDATE_K,
            )
            print("SAMPLE  V4 generation")
            print("QUESTION")
            print(question)
            print()
            print("RETRIEVED")
            for item in sample:
                print(f"{item['rank']} {item['chunk_id']}")
            print()
            print("GENERATED ANSWER")
            print(self.generator.generate(question, sample))

        retrieval_reports = {}
        generation_reports = {}
        for name, retriever, chunks, strategy in pipelines:
            retrieve_fn = self._retrieve_fn(retriever, name)
            retrieval_reports[name] = evaluate_retrieval(
                retrieve_fn=retrieve_fn,
                chunks=chunks,
                chunk_strategy=strategy,
                retriever_name=name,
                top_k=settings.TOP_K,
                records=records,
            )
            retrieval_reports[name]["print_matrix"] = False
            print_evaluation_table(retrieval_reports[name])
            generation_reports[name] = evaluate_generation(
                retrieve_fn=retrieve_fn,
                chunks=chunks,
                generator=self.generator,
                judge=self.judge,
                records=records,
                top_k=settings.TOP_K,
                retriever_name=name,
                chunk_strategy=strategy,
            )
            print_generation_table(generation_reports[name])

        print_retriever_comparison(retrieval_reports)
        print_generation_comparison(generation_reports)


if __name__ == "__main__":
    question = "How frequently must API keys be rotated?"
    SecureRAGEval().run(question)
