"""Runs the golden QA set against the gateway under each candidate retrieval
strategy (via force_plan) and prints/pushes a latency/recall/cost comparison
table. This is the "make eval" of the project: `python scripts/run_eval.py`.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import httpx
from rag_eval.loader import load_golden_qa
from rag_eval.pushgateway import push_eval_results
from rag_eval.ragas_harness import EvalSample, run_ragas
from tabulate import tabulate

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "dev-local-key")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL_FAST", "phi3.5")
EMBEDDING_SERVICE_URL = os.environ.get("EMBEDDING_SERVICE_URL", "http://localhost:8001")
PUSHGATEWAY_URL = os.environ.get("PROMETHEUS_PUSHGATEWAY_URL")

STRATEGIES = [
    "dense_only",
    "hybrid_dense_bm25",
    "multi_query_decomposition_fusion",
    "decomposition_hybrid_rerank",
]

GOLDEN_QA_PATH = Path(__file__).resolve().parent.parent / "data" / "golden_qa" / "golden_qa.jsonl"


def run_query(http: httpx.Client, question: str, force_plan: str) -> dict:
    resp = http.post(
        f"{GATEWAY_URL}/query",
        json={"query": question, "explain": True, "force_plan": force_plan},
        headers={"X-API-Key": API_KEY},
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="*", default=STRATEGIES)
    parser.add_argument("--skip-ragas", action="store_true", help="skip LLM-judged ragas scoring")
    parser.add_argument("--push", action="store_true", help="push results to Pushgateway")
    args = parser.parse_args()

    golden = load_golden_qa(GOLDEN_QA_PATH)
    print(f"Loaded {len(golden)} golden QA items\n")

    all_rows: list[dict] = []
    samples_by_strategy: dict[str, list[EvalSample]] = defaultdict(list)

    with httpx.Client() as http:
        for strategy in args.strategies:
            print(f"=== strategy: {strategy} ===")
            for item in golden:
                try:
                    result = run_query(http, item["question"], strategy)
                except httpx.HTTPError as exc:
                    print(f"  ! {item['id']} failed: {exc}")
                    continue

                explain = result.get("explain") or {}
                plan = explain.get("plan") or {}
                estimate = plan.get("estimate") or {}
                contexts = [c["text"] for c in explain.get("reranked", explain.get("retrieved", []))]

                samples_by_strategy[strategy].append(
                    EvalSample(
                        question=item["question"],
                        answer=result["answer"],
                        contexts=contexts,
                        ground_truth=item["ground_truth"],
                        plan_kind=strategy,
                        query_class=item["query_class"],
                        latency_ms=explain.get("total_duration_ms") or 0.0,
                        recall_proxy=estimate.get("expected_recall_proxy", 0.0),
                        compute_cost=estimate.get("compute_cost", 0.0),
                    )
                )
                print(f"  {item['id']}: {explain.get('total_duration_ms', 0):.0f}ms")

    ragas_scores: dict[str, dict] = {}
    if not args.skip_ragas:
        print("\nRunning ragas (local Ollama-judged)...")
        for strategy, samples in samples_by_strategy.items():
            scores = run_ragas(samples, OLLAMA_URL, OLLAMA_MODEL, EMBEDDING_SERVICE_URL)
            ragas_scores[strategy] = scores

    table_rows = []
    for strategy, samples in samples_by_strategy.items():
        if not samples:
            continue
        by_class: dict[str, list[EvalSample]] = defaultdict(list)
        for s in samples:
            by_class[s.query_class].append(s)

        for query_class, class_samples in by_class.items():
            n = len(class_samples)
            avg_latency = sum(s.latency_ms for s in class_samples) / n
            avg_recall_proxy = sum(s.recall_proxy for s in class_samples) / n
            avg_cost = sum(s.compute_cost for s in class_samples) / n

            faith, rel, ctx_recall = [], [], []
            for s in class_samples:
                score = ragas_scores.get(strategy, {}).get(s.question)
                if score and score.error is None:
                    if score.faithfulness is not None:
                        faith.append(score.faithfulness)
                    if score.answer_relevancy is not None:
                        rel.append(score.answer_relevancy)
                    if score.context_recall is not None:
                        ctx_recall.append(score.context_recall)

            row = {
                "plan_kind": strategy,
                "query_class": query_class,
                "n": n,
                "latency_ms": round(avg_latency, 1),
                "recall_proxy": round(avg_recall_proxy, 3),
                "compute_cost": round(avg_cost, 2),
                "faithfulness": round(sum(faith) / len(faith), 3) if faith else None,
                "answer_relevancy": round(sum(rel) / len(rel), 3) if rel else None,
                "context_recall": round(sum(ctx_recall) / len(ctx_recall), 3) if ctx_recall else None,
            }
            table_rows.append(row)
            all_rows.append(row)

    print("\n" + tabulate(table_rows, headers="keys", tablefmt="github"))

    if args.push and PUSHGATEWAY_URL:
        push_eval_results(PUSHGATEWAY_URL, all_rows)
        print(f"\nPushed {len(all_rows)} rows to {PUSHGATEWAY_URL}")


if __name__ == "__main__":
    main()
