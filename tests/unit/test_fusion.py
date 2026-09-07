from rag_common.fusion import reciprocal_rank_fusion
from rag_common.schemas import RetrievedChunk


def _chunk(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text=f"text-{chunk_id}", score=score, source="src")


def test_single_list_preserves_order():
    ranked = [_chunk("a", 0.9), _chunk("b", 0.5), _chunk("c", 0.1)]
    fused = reciprocal_rank_fusion([ranked])
    assert [c.chunk_id for c in fused] == ["a", "b", "c"]


def test_chunk_ranked_first_in_both_lists_wins_fusion():
    list1 = [_chunk("b", 0.9), _chunk("a", 0.8), _chunk("c", 0.7)]
    list2 = [_chunk("b", 0.95), _chunk("d", 0.6), _chunk("e", 0.4)]
    fused = reciprocal_rank_fusion([list1, list2])
    ids = [c.chunk_id for c in fused]
    # "b" leads both lists -> its RRF score (2 x 1/(k+1)) beats any chunk
    # appearing in only one list, however high that chunk's raw score was.
    assert ids[0] == "b"


def test_dedupes_by_chunk_id():
    list1 = [_chunk("a", 0.9)]
    list2 = [_chunk("a", 0.5)]
    fused = reciprocal_rank_fusion([list1, list2])
    assert len(fused) == 1
    assert fused[0].chunk_id == "a"


def test_top_k_truncates():
    ranked = [_chunk(str(i), 1.0 - i * 0.01) for i in range(20)]
    fused = reciprocal_rank_fusion([ranked], top_k=5)
    assert len(fused) == 5


def test_fused_score_is_rrf_not_original_score():
    ranked = [_chunk("a", 100.0)]  # absurd raw score
    fused = reciprocal_rank_fusion([ranked], k=60)
    assert fused[0].score == 1 / 61
    assert fused[0].operator == "rrf_fusion"


def test_empty_input_returns_empty():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[]]) == []
