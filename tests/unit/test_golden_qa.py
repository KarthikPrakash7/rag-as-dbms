from pathlib import Path

from rag_eval.loader import load_golden_qa

GOLDEN_QA_PATH = Path(__file__).resolve().parents[2] / "data" / "golden_qa" / "golden_qa.jsonl"


def test_golden_qa_loads_and_has_required_fields():
    items = load_golden_qa(GOLDEN_QA_PATH)
    assert items, "golden QA set should not be empty"
    required = {"id", "question", "ground_truth", "query_class"}
    ids = set()
    for item in items:
        assert required <= set(item)
        assert item["id"] not in ids
        ids.add(item["id"])
        assert item["query_class"] in {"factual", "temporal", "comparative", "multi_hop"}
