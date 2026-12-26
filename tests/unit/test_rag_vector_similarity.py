"""Vector recall is scored with cosine similarity, not Chroma's raw L2 distance."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.aggregator.core.rag_manager import RAGManager
from backend.api.routes.download import _sanitize_pdf_html


@pytest.mark.asyncio
async def test_vector_search_returns_cosine_similarity(monkeypatch):
    manager = RAGManager()
    chunks = [
        SimpleNamespace(chunk_id="same", embedding=[2.0, 0.0]),
        SimpleNamespace(chunk_id="right_angle", embedding=[0.0, 1.0]),
    ]
    manager.chunks_by_size[512] = chunks
    monkeypatch.setattr(manager, "_embed", AsyncMock(return_value=([[1.0, 0.0], [1.0, 0.0]], None)))
    monkeypatch.setattr(manager, "_run_chroma_call", AsyncMock(
        return_value={"ids": [["same", "right_angle"]], "distances": [[1.0, 2.0]]}
    ))
    results = await manager._vector_search(["a", "b"], 512)
    assert [(chunk.chunk_id, round(score, 6)) for chunk, score in results] == [
        ("same", 1.0), ("right_angle", 0.0),
    ]


def test_pdf_keeps_code_block_line_structure():
    html = '<pre class="latex-code-block"><code>a := 1\nb := 2</code></pre>'
    assert _sanitize_pdf_html(html) == html
