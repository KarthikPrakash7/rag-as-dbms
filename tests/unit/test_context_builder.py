from gateway_app.context_builder.builder import build_context, dedupe_chunks
from rag_common.schemas import RetrievedChunk


def _chunk(chunk_id: str, text: str, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text=text, score=score, source=f"src/{chunk_id}")


def test_dedupe_keeps_first_occurrence():
    chunks = [_chunk("a", "first"), _chunk("a", "duplicate"), _chunk("b", "second")]
    deduped = dedupe_chunks(chunks)
    assert [c.chunk_id for c in deduped] == ["a", "b"]
    assert deduped[0].text == "first"


def test_context_includes_all_chunks_under_budget():
    chunks = [_chunk("a", "short text one"), _chunk("b", "short text two")]
    context, citations, included = build_context(chunks, token_budget=1000)
    assert len(included) == 2
    assert len(citations) == 2
    assert citations[0].marker == "[1]"
    assert citations[1].marker == "[2]"
    assert "[1]" in context and "[2]" in context


def test_truncates_lowest_ranked_first_when_over_budget():
    big_text = "word " * 500  # ~2500 chars -> ~625 tokens at 4 chars/token
    chunks = [_chunk("a", big_text), _chunk("b", big_text), _chunk("c", big_text)]
    context, citations, included = build_context(chunks, token_budget=700)
    # only ~1 chunk fits comfortably; the tail (lowest-ranked) is dropped first
    assert len(included) < 3
    assert included[0].chunk_id == "a"


def test_always_includes_at_least_one_chunk_even_over_budget():
    huge_text = "word " * 10_000
    chunks = [_chunk("a", huge_text)]
    context, citations, included = build_context(chunks, token_budget=10)
    assert len(included) == 1


def test_citation_source_matches_chunk_source():
    chunks = [_chunk("a", "text")]
    _, citations, _ = build_context(chunks, token_budget=1000)
    assert citations[0].source == "src/a"
    assert citations[0].chunk_id == "a"


def test_empty_chunks_returns_empty_context():
    context, citations, included = build_context([], token_budget=1000)
    assert context == ""
    assert citations == []
    assert included == []
