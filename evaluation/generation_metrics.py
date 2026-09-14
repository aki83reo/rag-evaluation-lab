# evaluation/generation_metrics.py
# Isolated LLM judge for generation quality.
# Correctness compares generated_answer to golden_answer.
# Faithfulness compares generated_answer to retrieved context only.
# This module can later be swapped for RAGAS / LangSmith judges.

import json
import re

from openai import OpenAI

from config import settings

JUDGE_PROMPT = """You are an evaluation judge. Score two independent properties.

Correctness: does the generated answer convey the same facts as the golden answer?
Ignore wording differences. If the generated answer is "I don't know based on the provided context", correctness is false unless the golden answer is also unknown.

Faithfulness: are the claims in the generated answer supported by the retrieved context?
Do NOT use the golden answer for faithfulness.
"I don't know based on the provided context" is faithful when the context does not support a specific answer.
A wrong number that appears in the context is faithful but not correct.

Return JSON only, no markdown:
{{
  "correct": true,
  "faithful": true,
  "score_correctness": 1,
  "score_faithfulness": 1,
  "rationale_correctness": "short reason",
  "rationale_faithfulness": "short reason"
}}
Use 1 for true and 0 for false in the score fields.

Question:
{question}

Golden answer:
{golden_answer}

Retrieved context:
{context}

Generated answer:
{generated_answer}
"""


class GenerationJudge:
    def __init__(self):
        if not settings.LLM_API_KEY:
            raise RuntimeError("LLM_API_KEY is missing from .env")
        self.client = OpenAI(api_key=settings.LLM_API_KEY)
        self.model = settings.LLM_JUDGE_MODEL or settings.LLM_MODEL

    def evaluate(
        self,
        question: str,
        generated_answer: str,
        golden_answer: str,
        context: str,
    ) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=300,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(
                        question=question,
                        golden_answer=golden_answer,
                        context=context,
                        generated_answer=generated_answer,
                    ),
                }
            ],
        )
        raw = (response.choices[0].message.content or "").strip()
        parsed = _parse_json(raw)
        if not parsed:
            return {
                "correct": False,
                "faithful": False,
                "score_correctness": 0,
                "score_faithfulness": 0,
                "rationale_correctness": "Judge output was not valid JSON.",
                "rationale_faithfulness": "Judge output was not valid JSON.",
            }
        correct = _as_bool(parsed.get("correct"))
        faithful = _as_bool(parsed.get("faithful"))
        return {
            "correct": correct,
            "faithful": faithful,
            "score_correctness": _as_score(parsed.get("score_correctness"), correct),
            "score_faithfulness": _as_score(parsed.get("score_faithfulness"), faithful),
            "rationale_correctness": str(parsed.get("rationale_correctness", "")),
            "rationale_faithfulness": str(parsed.get("rationale_faithfulness", "")),
        }


def score_correctness(judge_result: dict) -> float:
    return float(judge_result.get("score_correctness", int(judge_result.get("correct", False))))


def score_faithfulness(judge_result: dict) -> float:
    return float(judge_result.get("score_faithfulness", int(judge_result.get("faithful", False))))


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def _as_score(value, fallback: bool) -> int:
    if value is None:
        return int(fallback)
    if isinstance(value, bool):
        return int(value)
    try:
        return 1 if float(value) >= 0.5 else 0
    except (TypeError, ValueError):
        return int(fallback)


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
