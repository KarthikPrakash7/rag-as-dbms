"""ragas evaluation, judged entirely by the local Ollama model + local
embedding-service -- no paid API keys anywhere in the eval path."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    plan_kind: str
    query_class: str
    latency_ms: float
    recall_proxy: float
    compute_cost: float


@dataclass
class RagasScores:
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_recall: float | None = None
    error: str | None = None


def run_ragas(
    samples: list[EvalSample],
    ollama_url: str,
    ollama_model: str,
    embedding_service_url: str,
) -> dict[str, RagasScores]:
    """Returns {sample_question: RagasScores}. Best-effort: a ragas/LLM
    failure for one sample never aborts the whole eval run."""
    try:
        from langchain_ollama import ChatOllama
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import AnswerRelevancy, ContextRecall, Faithfulness

        from rag_eval.embeddings import EmbeddingServiceEmbeddings
    except ImportError as exc:  # pragma: no cover - environment-dependent
        return {s.question: RagasScores(error=f"ragas unavailable: {exc}") for s in samples}

    llm = LangchainLLMWrapper(ChatOllama(base_url=ollama_url, model=ollama_model, temperature=0))
    embeddings = LangchainEmbeddingsWrapper(EmbeddingServiceEmbeddings(embedding_service_url))

    ragas_samples = [
        SingleTurnSample(
            user_input=s.question,
            response=s.answer,
            retrieved_contexts=s.contexts,
            reference=s.ground_truth,
        )
        for s in samples
    ]
    dataset = EvaluationDataset(samples=ragas_samples)

    try:
        result = evaluate(
            dataset=dataset,
            metrics=[Faithfulness(), AnswerRelevancy(), ContextRecall()],
            llm=llm,
            embeddings=embeddings,
        )
    except Exception as exc:  # noqa: BLE001
        return {s.question: RagasScores(error=str(exc)) for s in samples}

    df = result.to_pandas()
    scores: dict[str, RagasScores] = {}
    for i, sample in enumerate(samples):
        row = df.iloc[i]
        scores[sample.question] = RagasScores(
            faithfulness=_safe_float(row.get("faithfulness")),
            answer_relevancy=_safe_float(row.get("answer_relevancy")),
            context_recall=_safe_float(row.get("context_recall")),
        )
    return scores


def _safe_float(value) -> float | None:
    try:
        if value is None:
            return None
        f = float(value)
        return f if f == f else None  # filters NaN
    except (TypeError, ValueError):
        return None
