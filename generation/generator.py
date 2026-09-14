# generation/generator.py
# Builds a prompt from retrieved chunks and calls the LLM.
# Does not retrieve. All versions must use this same generator.

from openai import OpenAI

from config import settings

ANSWER_PROMPT = """Answer the question using only the provided context.

If the answer is not supported by the context, respond:
"I don't know based on the provided context."

Do not use outside knowledge.

Context:
{context}

Question:
{question}

Answer:"""


def _chunk_text(chunk: dict) -> str:
    if "text" in chunk:
        return chunk["text"]
    nested = chunk.get("chunk")
    if isinstance(nested, dict):
        return nested.get("text", "")
    return ""


def build_context(retrieved_chunks: list[dict]) -> str:
    blocks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        chunk_id = chunk.get("chunk_id") or chunk.get("chunk", {}).get("chunk_id", "")
        text = _chunk_text(chunk).strip()
        label = f"[{index}] {chunk_id}".strip()
        blocks.append(f"{label}\n{text}")
    return "\n\n".join(blocks) if blocks else "(no context retrieved)"


class Generator:
    def __init__(self):
        if not settings.LLM_API_KEY:
            raise RuntimeError("LLM_API_KEY is missing from .env")
        self.client = OpenAI(api_key=settings.LLM_API_KEY)
        self.model = settings.LLM_MODEL

    def generate(self, question: str, retrieved_chunks: list[dict]) -> str:
        context = build_context(retrieved_chunks)
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
            messages=[
                {
                    "role": "user",
                    "content": ANSWER_PROMPT.format(
                        context=context,
                        question=question,
                    ),
                }
            ],
        )
        return (response.choices[0].message.content or "").strip()
