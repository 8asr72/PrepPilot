"""RAGAS evaluation integration (faithfulness & answer relevancy) with offline fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

from preppilot.retrieval.bm25_store import tokenize_technical

logger = logging.getLogger(__name__)


def _local_faithfulness_and_relevance(
    *,
    question: str,
    answer: str,
    contexts: list[str],
) -> dict[str, Any]:
    """Deterministic groundedness & answer-relevance estimate when RAGAS/LLM is unavailable."""
    if not answer.strip() or not contexts:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "backend": "local_proxy",
            "note": "Empty answer or context.",
        }

    ctx_text = " ".join(contexts)
    ctx_tokens = set(tokenize_technical(ctx_text))
    q_tokens = set(tokenize_technical(question))

    # Strip boilerplate offline mode header if present before scoring
    cleaned_answer = re.sub(
        r"\*\*Offline Extractive Mode\*\*.*?\n\n", "", answer, flags=re.DOTALL
    )
    cleaned_answer = re.sub(r"\[Source\s+\d+[^\]]*\]", "", cleaned_answer)

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned_answer)
        if len(s.strip()) >= 15
    ]
    if not sentences:
        sentences = [cleaned_answer]

    supported_scores: list[float] = []
    for sent in sentences:
        s_toks = set(tokenize_technical(sent))
        if not s_toks:
            continue
        supported_scores.append(len(s_toks & ctx_tokens) / len(s_toks))

    faithfulness = (
        sum(supported_scores) / len(supported_scores) if supported_scores else 0.0
    )

    ans_tokens = set(tokenize_technical(cleaned_answer))
    # Answer relevance combines question-term coverage with concise signal ratio
    q_cov = len(q_tokens & ans_tokens) / max(1, len(q_tokens))
    # Slight boost when answer is grounded and non-empty
    relevancy = min(1.0, 0.75 * q_cov + 0.25 * min(1.0, faithfulness))

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(relevancy, 4),
        "backend": "local_proxy",
        "note": (
            "Heuristic groundedness/relevance proxy. Install `requirements-eval.txt` "
            "and set `GROQ_API_KEY` for LLM-judged RAGAS scores."
        ),
    }


def evaluate_faithfulness_and_relevance(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    groq_api_key: str = "",
    groq_model: str = "openai/gpt-oss-120b",
    use_ragas: bool = False,
) -> dict[str, Any]:
    """Compute RAGAS faithfulness and answer_relevancy (or transparent local proxy)."""
    if use_ragas and groq_api_key:
        try:
            from datasets import Dataset
            from langchain_groq import ChatGroq
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import answer_relevancy, faithfulness

            ds = Dataset.from_dict(
                {
                    "question": [question],
                    "answer": [answer],
                    "contexts": [contexts],
                }
            )
            llm = ChatGroq(api_key=groq_api_key, model=groq_model, temperature=0.0)
            result = ragas_evaluate(
                ds,
                metrics=[faithfulness, answer_relevancy],
                llm=llm,
            )
            scores = result.to_pandas().iloc[0].to_dict()
            return {
                "faithfulness": round(float(scores.get("faithfulness", 0.0)), 4),
                "answer_relevancy": round(float(scores.get("answer_relevancy", 0.0)), 4),
                "backend": "ragas",
                "note": f"Computed with RAGAS using {groq_model}.",
            }
        except Exception as exc:
            logger.warning("RAGAS evaluation unavailable, using local proxy: %s", exc)
            proxy = _local_faithfulness_and_relevance(
                question=question, answer=answer, contexts=contexts
            )
            proxy["note"] = f"RAGAS fallback ({exc}). " + proxy["note"]
            return proxy

    return _local_faithfulness_and_relevance(
        question=question, answer=answer, contexts=contexts
    )
