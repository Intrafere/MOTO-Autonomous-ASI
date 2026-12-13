"""Autonomous RAG manager: brainstorm re-indexing, run-scoped proof filtering, and cross-topic search."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

# The package re-exports the singleton under the module's name, so import the module itself.
module = importlib.import_module("backend.autonomous.core.autonomous_rag_manager")
AutonomousRAGManager = module.AutonomousRAGManager


class _FakeRag:
    def __init__(self) -> None:
        self.added: list[tuple[str, str]] = []
        self.removed: list[str] = []
        self.retrieves: list[dict] = []
        self.text = "retrieved excerpts"

    async def add_text(self, content, source_name, chunk_sizes=None, is_permanent=False):
        self.added.append((source_name, content))

    async def remove_document(self, source_name):
        self.removed.append(source_name)

    async def retrieve(self, **kwargs):
        self.retrieves.append(kwargs)
        return SimpleNamespace(text=self.text, evidence=[1], coverage=1.0)


class _FakeBrainstorms:
    def __init__(self, contents: dict) -> None:
        self.contents = contents
        self.calls: list[tuple[str, dict]] = []

    async def get_model_context_content(self, topic_id, **kwargs):
        self.calls.append((topic_id, kwargs))
        return self.contents.get(topic_id, "")


@pytest.fixture
def fakes(monkeypatch):
    rag = _FakeRag()
    brainstorms = _FakeBrainstorms({"t1": "idea one " * 50, "t2": "idea two " * 50, "empty": ""})
    monkeypatch.setattr(module, "rag_manager", rag)
    monkeypatch.setattr(module, "brainstorm_memory", brainstorms)
    return SimpleNamespace(rag=rag, brainstorms=brainstorms, manager=AutonomousRAGManager())


@pytest.mark.asyncio
async def test_same_content_is_indexed_once(fakes) -> None:
    await fakes.manager._ensure_brainstorm_indexed("t1", "content A")
    await fakes.manager._ensure_brainstorm_indexed("t1", "content A")
    assert fakes.rag.added == [("brainstorm_t1", "content A")]
    assert fakes.rag.removed == []


@pytest.mark.asyncio
async def test_changed_content_replaces_the_old_chunks(fakes) -> None:
    await fakes.manager._ensure_brainstorm_indexed("t1", "content A")
    await fakes.manager._ensure_brainstorm_indexed("t1", "content B")
    assert fakes.rag.removed == ["brainstorm_t1"]
    assert fakes.rag.added == [("brainstorm_t1", "content A"), ("brainstorm_t1", "content B")]
    # Unchanged again: no further work.
    await fakes.manager._ensure_brainstorm_indexed("t1", "content B")
    assert len(fakes.rag.added) == 2 and fakes.rag.removed == ["brainstorm_t1"]


@pytest.mark.asyncio
async def test_a_failed_index_is_retried_next_time(fakes) -> None:
    async def broken(*_args, **_kwargs):
        raise RuntimeError("chroma down")

    fakes.rag.add_text = broken
    await fakes.manager._ensure_brainstorm_indexed("t1", "content A")
    assert "t1" not in fakes.manager._brainstorms_indexed


@pytest.mark.asyncio
async def test_brainstorm_context_passes_the_requesting_run(fakes) -> None:
    from backend.autonomous.memory.proof_database import proof_database

    text, used_rag = await fakes.manager.get_brainstorm_context("t1", 100000, requesting_run_id="run-7")
    assert used_rag is False and text.startswith("idea one")
    topic_id, kwargs = fakes.brainstorms.calls[-1]
    assert topic_id == "t1"
    assert kwargs == {"proof_database": proof_database, "requesting_run_id": "run-7"}

    await fakes.manager.get_brainstorm_context("t1", 100000)
    assert fakes.brainstorms.calls[-1] == ("t1", {})


@pytest.mark.asyncio
async def test_brainstorm_context_too_large_uses_retrieval_from_current_content(fakes) -> None:
    text, used_rag = await fakes.manager.get_brainstorm_context(
        "t1", 10, query="q", include_sources=["brainstorm_t1"], requesting_run_id="run-7"
    )
    assert used_rag is True and text == "retrieved excerpts"
    assert fakes.rag.added == [("brainstorm_t1", fakes.brainstorms.contents["t1"])]
    assert fakes.rag.retrieves[-1]["include_sources"] == ["brainstorm_t1"]


@pytest.mark.asyncio
async def test_search_brainstorms_indexes_each_topic_once_and_retrieves_per_query(fakes) -> None:
    results = await fakes.manager.search_brainstorms(
        ["t1", "empty", "t2"], ["query a", "query b", "  "], 500, requesting_run_id="run-7"
    )
    assert results == {"query a": "retrieved excerpts", "query b": "retrieved excerpts"}
    temporary = ["director_search_brainstorm_t1", "director_search_brainstorm_t2"]
    # One temporary index per topic, whatever the number of queries.
    assert [source for source, _ in fakes.rag.added] == temporary
    assert [call["query"] for call in fakes.rag.retrieves] == ["query a", "query b"]
    for call in fakes.rag.retrieves:
        assert call["include_sources"] == temporary
        assert call["max_tokens"] == 500
    # Every temporary source is removed again, and the permanent index bookkeeping is untouched.
    assert sorted(fakes.rag.removed) == temporary
    assert fakes.manager._brainstorms_indexed == {}
    assert all(kwargs.get("requesting_run_id") == "run-7" for _, kwargs in fakes.brainstorms.calls)


@pytest.mark.asyncio
async def test_search_brainstorms_uses_the_validator_chunk_size_only(fakes, monkeypatch) -> None:
    seen: list[dict] = []

    async def recording(content, source_name, chunk_sizes=None, is_permanent=False):
        seen.append({"source": source_name, "chunk_sizes": chunk_sizes, "is_permanent": is_permanent})

    fakes.rag.add_text = recording
    await fakes.manager.search_brainstorms(["t1"], ["q"], 500)
    assert seen == [
        {
            "source": "director_search_brainstorm_t1",
            "chunk_sizes": [module.rag_config.validator_chunk_size],
            "is_permanent": False,
        }
    ]
    assert fakes.rag.retrieves[0]["chunk_size"] == module.rag_config.validator_chunk_size


@pytest.mark.asyncio
async def test_search_brainstorms_does_not_disturb_the_permanent_brainstorm_index(fakes) -> None:
    await fakes.manager._ensure_brainstorm_indexed("t1", "content A")
    before = dict(fakes.manager._brainstorms_indexed)
    await fakes.manager.search_brainstorms(["t1"], ["q"], 500)
    assert fakes.manager._brainstorms_indexed == before
    assert "brainstorm_t1" not in fakes.rag.removed
    assert fakes.rag.removed == ["director_search_brainstorm_t1"]


@pytest.mark.asyncio
async def test_search_brainstorms_removes_temporary_sources_when_retrieval_fails(fakes) -> None:
    async def broken_retrieve(**_kwargs):
        raise RuntimeError("retrieval down")

    fakes.rag.retrieve = broken_retrieve
    with pytest.raises(RuntimeError):
        await fakes.manager.search_brainstorms(["t1", "t2"], ["q"], 500)
    assert sorted(fakes.rag.removed) == [
        "director_search_brainstorm_t1",
        "director_search_brainstorm_t2",
    ]


@pytest.mark.asyncio
async def test_search_brainstorms_returns_nothing_without_a_usable_request(fakes) -> None:
    assert await fakes.manager.search_brainstorms([], ["q"], 500) == {}
    assert await fakes.manager.search_brainstorms(["t1"], [], 500) == {}
    assert await fakes.manager.search_brainstorms(["t1"], ["  "], 500) == {}
    assert await fakes.manager.search_brainstorms(["t1"], ["q"], 0) == {}
    assert await fakes.manager.search_brainstorms(["empty"], ["q"], 500) == {}
    assert fakes.rag.retrieves == []
    assert fakes.rag.added == []


@pytest.mark.asyncio
async def test_search_brainstorms_skips_topics_that_could_not_be_indexed(fakes) -> None:
    original_add = fakes.rag.add_text

    async def flaky(content, source_name, chunk_sizes=None, is_permanent=False):
        if source_name.endswith("_t1"):
            raise RuntimeError("chroma down")
        await original_add(content, source_name, chunk_sizes=chunk_sizes, is_permanent=is_permanent)

    fakes.rag.add_text = flaky
    results = await fakes.manager.search_brainstorms(["t1", "t2"], ["q"], 500)
    assert results == {"q": "retrieved excerpts"}
    assert fakes.rag.retrieves[0]["include_sources"] == ["director_search_brainstorm_t2"]
    # The failed topic's temporary source is still cleaned up.
    assert sorted(fakes.rag.removed) == [
        "director_search_brainstorm_t1",
        "director_search_brainstorm_t2",
    ]


@pytest.mark.asyncio
async def test_search_brainstorms_with_no_indexable_topic_returns_nothing(fakes) -> None:
    async def broken(*_args, **_kwargs):
        raise RuntimeError("chroma down")

    fakes.rag.add_text = broken
    assert await fakes.manager.search_brainstorms(["t1", "t2"], ["q"], 500) == {}
    assert fakes.rag.retrieves == []
    assert sorted(fakes.rag.removed) == [
        "director_search_brainstorm_t1",
        "director_search_brainstorm_t2",
    ]
