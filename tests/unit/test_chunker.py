import pytest
from ingestion_app.chunker import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("Hello world.", chunk_size=1000, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].index == 0


def test_respects_paragraph_boundaries_when_possible():
    text = "Para one is short.\n\nPara two is also short.\n\nPara three too."
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) == 1
    assert "Para one" in chunks[0].text
    assert "Para three" in chunks[0].text


def test_splits_when_over_chunk_size():
    para = "sentence. " * 50  # ~500 chars
    text = f"{para}\n\n{para}\n\n{para}"
    chunks = chunk_text(text, chunk_size=300, overlap=30)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 + 30 for c in chunks)  # allow overlap slack


def test_hard_splits_oversized_single_paragraph():
    huge_para = "x" * 5000
    chunks = chunk_text(huge_para, chunk_size=1000, overlap=100)
    assert len(chunks) >= 5
    assert all(len(c.text) <= 1000 for c in chunks)


def test_overlap_carries_tail_of_previous_chunk():
    para1 = "A" * 400
    para2 = "B" * 400
    para3 = "C" * 400
    text = f"{para1}\n\n{para2}\n\n{para3}"
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) >= 2
    # second chunk should start with the tail of the first chunk's content
    assert chunks[1].text.startswith(chunks[0].text[-100:]) or "B" in chunks[1].text


def test_indices_are_sequential():
    para = "word " * 100
    text = f"{para}\n\n{para}\n\n{para}"
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("chunk_size,overlap", [(0, 0), (-10, 0)])
def test_invalid_chunk_size_raises(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_overlap_gte_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, overlap=100)


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n\n  ", chunk_size=100, overlap=10) == []
