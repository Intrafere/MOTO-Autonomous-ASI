"""24/7 Director: earlier episodes' sessions stay readable, browsable, and listed in the Stage tabs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from backend.autonomous.agents import director_agent as agent_module
from backend.autonomous.agents.director_agent import DirectorBrowseRequest
from backend.autonomous.core.autonomous_director import AutonomousDirector
from backend.autonomous.memory import director_episode_archive
from backend.autonomous.memory.session_manager import session_manager
from backend.shared.config import system_config


def _write_session(root, session_id: str) -> None:
    """One retired session folder holding a brainstorm topic and a verified proof."""
    session = root / session_id
    (session / "brainstorms").mkdir(parents=True)
    (session / "proofs").mkdir()
    (session / "brainstorms" / "brainstorm_topic_001_metadata.json").write_text(json.dumps({
        "topic_id": "topic_001",
        "topic_prompt": "Bound the top-prime residues",
        "status": "complete",
        "submission_count": 2,
        "created_at": "2026-12-11T10:00:00",
        "last_activity": "2026-12-11T11:00:00",
        "papers_generated": [],
    }), encoding="utf-8")
    (session / "brainstorms" / "brainstorm_topic_001.txt").write_text(
        "SUBMISSION #1\nResidue idea A\n", encoding="utf-8"
    )
    (session / "proofs" / "proofs_index.json").write_text(json.dumps({"proofs": [{
        "proof_id": "proof_001", "theorem_name": "two_scale", "theorem_statement": "a <= b",
        "novelty_tier": "novel", "created_at": "2026-12-11T10:30:00",
    }]}), encoding="utf-8")
    (session / "proofs" / "proof_proof_001.json").write_text(json.dumps({
        "proof_id": "proof_001", "theorem_name": "two_scale", "theorem_statement": "a <= b",
        "lean_code": "theorem two_scale : a <= b := by omega", "novelty_tier": "novel",
    }), encoding="utf-8")


@pytest.fixture
def roots(tmp_path, monkeypatch):
    sessions = tmp_path / "auto_sessions"
    sessions.mkdir()
    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    monkeypatch.setattr(system_config, "auto_sessions_base_dir", str(sessions))
    monkeypatch.setattr(session_manager, "_session_path", None)
    monkeypatch.setattr(session_manager, "_session_id", None)
    return sessions


@pytest.mark.asyncio
async def test_retiring_an_episode_records_its_session_and_lists_it_once_inactive(roots, monkeypatch) -> None:
    from backend.autonomous.memory.research_metadata import research_metadata

    async def no_clear():
        return None

    monkeypatch.setattr(research_metadata, "clear_workflow_state", no_clear)
    _write_session(roots, "goal_2026-12-11_15-00")
    director = AutonomousDirector()
    director._broadcast = lambda *_args, **_kwargs: _noop()
    director._spawn = lambda coro: coro.close()
    director.note_episode_started({"user_research_prompt": "Goal", "autonomous_director_enabled": True})

    # Episode 1 runs in the session above; the Director retires it for episode 2.
    monkeypatch.setattr(session_manager, "_session_path", roots / "goal_2026-12-11_15-00")
    monkeypatch.setattr(session_manager, "_session_id", "goal_2026-12-11_15-00")
    await director._begin_new_episode(sub_goal="Prove (R)", carry_forward="Known: reduction to (R).")
    sessions = director._ensure_loaded()["episode_sessions"]
    assert [(item["episode"], item["session_id"]) for item in sessions] == [(1, "goal_2026-12-11_15-00")]
    # While the retired session is still the active one it is the current tabs' content.
    assert director.earlier_episode_sessions() == []

    # Episode 2 starts in a new session: episode 1 is now an earlier episode.
    monkeypatch.setattr(session_manager, "_session_path", roots / "next")
    monkeypatch.setattr(session_manager, "_session_id", "next")
    earlier = director.earlier_episode_sessions()
    assert [item["session_id"] for item in earlier] == ["goal_2026-12-11_15-00"]

    listing = await director_episode_archive.episode_listing("goal_2026-12-11_15-00")
    assert [item["topic_id"] for item in listing["brainstorms"]] == ["topic_001"]
    assert [item["proof_id"] for item in listing["proofs"]] == ["proof_001"]
    assert listing["papers"] == []


async def _noop():
    return None


@pytest.mark.asyncio
async def test_archive_reads_only_real_sessions(roots) -> None:
    _write_session(roots, "s1")
    detail = await director_episode_archive.brainstorm_detail("s1", "topic_001")
    assert detail["content"].startswith("SUBMISSION #1") and detail["session_id"] == "s1"
    assert await director_episode_archive.brainstorm_detail("..", "topic_001") is None
    assert await director_episode_archive.brainstorm_detail("s1", "../x") is None
    assert await director_episode_archive.brainstorm_detail("missing", "topic_001") is None
    proof = await director_episode_archive.proof_detail("s1", "proof_001")
    assert proof["lean_code"].startswith("theorem two_scale")


def _patch_current_research(monkeypatch) -> None:
    async def nothing(*_args, **_kwargs):
        return []

    monkeypatch.setattr(agent_module.paper_library, "get_all_papers", nothing)
    monkeypatch.setattr(agent_module.brainstorm_memory, "get_all_brainstorms", nothing)
    monkeypatch.setattr(agent_module.proof_database, "get_all_proofs", nothing)


def _patch_archive(monkeypatch, *, paper_text: str, topic_text: str) -> None:
    async def papers(session_id):
        return [SimpleNamespace(paper_id="paper_001", title="Reduction to (R)", abstract="We reduce.",
                                total_word_count=900)]

    async def topics(session_id):
        return [SimpleNamespace(topic_id="topic_001", topic_prompt="Residues", status="complete",
                                submission_count=4, papers_generated=["paper_001"])]

    async def paper_content(session_id, paper_id):
        return paper_text

    async def brainstorm_content(session_id, topic_id, strip_proofs=True):
        return topic_text

    async def proof_detail(session_id, proof_id):
        return {"lean_code": "theorem t : True := trivial"} if session_id == "s1" else None

    monkeypatch.setattr(director_episode_archive, "list_papers", papers)
    monkeypatch.setattr(director_episode_archive, "list_brainstorms", topics)
    monkeypatch.setattr(director_episode_archive, "paper_content", paper_content)
    monkeypatch.setattr(director_episode_archive, "brainstorm_content", brainstorm_content)
    monkeypatch.setattr(director_episode_archive, "proof_detail", proof_detail)


@pytest.mark.asyncio
async def test_snapshot_includes_earlier_episodes_in_full_and_as_a_map(monkeypatch) -> None:
    _patch_current_research(monkeypatch)
    _patch_archive(monkeypatch, paper_text="Full reduction text.", topic_text="Idea about residues.")
    episodes = [{"episode": 1, "session_id": "s1"}]

    full = await agent_module.build_research_snapshot(
        budget_tokens=10000, allow_proofs=False, run_id="r2", current_topic_id=None, earlier_episodes=episodes
    )
    assert full.full
    assert "[P:ep1_paper_001] PAPER FROM EPISODE 1: Reduction to (R)\nFull reduction text." in full.text
    assert "[B:ep1_topic_001] BRAINSTORM TOPIC FROM EPISODE 1" in full.text
    assert full.counts == {"papers": 1, "topics": 1, "proofs": 0}

    _patch_archive(monkeypatch, paper_text="body " * 20000, topic_text="idea " * 20000)
    mapped = await agent_module.build_research_snapshot(
        budget_tokens=3000, allow_proofs=False, run_id="r2", current_topic_id=None, earlier_episodes=episodes
    )
    assert not mapped.full
    assert "[P:ep1_paper_001] (episode 1) Reduction to (R)" in mapped.text
    assert "[B:ep1_topic_001] (episode 1, complete, 4 accepted ideas" in mapped.text
    assert set(mapped.earlier_papers) == {"ep1_paper_001"} and set(mapped.earlier_topics) == {"ep1_topic_001"}


@pytest.mark.asyncio
async def test_the_director_opens_and_searches_earlier_episodes(monkeypatch) -> None:
    _patch_archive(monkeypatch, paper_text="Full reduction text.", topic_text="idea " * 30000)
    searched: list[tuple] = []

    async def search_texts(texts, queries, max_tokens):
        searched.append((sorted(texts), list(queries)))
        return {query: f"excerpt for {query}" for query in queries}

    monkeypatch.setattr(agent_module.autonomous_rag_manager, "search_texts", search_texts)
    route = agent_module.RoleRoute("autonomous_director", "m", 20000, 2000)
    agent = agent_module.DirectorAgent(route, route, route)
    snapshot = agent_module.ResearchSnapshot(
        text="map", full=False, paper_ids=[], topic_ids=[], proof_ids=[], counts={}, run_id="r2",
        earlier_proofs={"ep1_proof_001": {"proof_id": "ep1_proof_001", "source_proof_id": "proof_001",
                                          "session_id": "s1", "statement": "True", "episode": 1}},
        earlier_papers={"ep1_paper_001": {"episode": 1, "session_id": "s1", "item_id": "paper_001",
                                          "title": "Reduction", "abstract": "", "words": 3}},
        earlier_topics={"ep1_topic_001": {"episode": 1, "session_id": "s1", "item_id": "topic_001",
                                          "topic_prompt": "Residues", "status": "complete",
                                          "submission_count": 4, "papers": 1}},
    )
    blocks, opened = await agent._open_items(
        DirectorBrowseRequest(
            expand_items=["P:ep1_paper_001", "F:ep1_proof_001", "B:ep1_topic_001"],
            retrieval_queries=["what is (R)"],
            reasoning="r",
        ),
        snapshot,
        "goal",
        8000,
    )
    text = "\n".join(blocks)
    assert "[P:ep1_paper_001] FULL PAPER FROM EPISODE 1:\nFull reduction text." in text
    assert "Lean code:\ntheorem t : True := trivial" in text
    # The brainstorm is too large to open whole, so its own excerpts are shown instead.
    assert "[B:ep1_topic_001] EXCERPTS FROM EPISODE 1" in text
    assert "EXCERPTS FROM EARLIER EPISODES:\nexcerpt for what is (R)" in text
    assert opened == ["P:ep1_paper_001", "F:ep1_proof_001", "B:ep1_topic_001", "search:what is (R)"]
    assert (["brainstorm_ep1_topic_001"], ["goal"]) in searched
    assert (["brainstorm_ep1_topic_001", "paper_ep1_paper_001"], ["what is (R)"]) in searched


@pytest.mark.asyncio
async def test_episode_routes_list_earlier_sessions_and_refuse_others(roots, monkeypatch) -> None:
    from fastapi import HTTPException, Response

    from backend.api.routes import autonomous as routes

    _write_session(roots, "s1")
    monkeypatch.setattr(routes.autonomous_director, "earlier_episode_sessions", lambda: [
        {"episode": 1, "session_id": "s1", "sub_goal": "", "retired_at": "t"},
        {"episode": 2, "session_id": "gone", "sub_goal": "", "retired_at": "t"},
    ])
    payload = await routes.get_director_episodes(Response())
    assert [item["session_id"] for item in payload["episodes"]] == ["s1"]
    assert payload["episodes"][0]["brainstorms"][0]["topic_id"] == "topic_001"
    detail = await routes.get_director_episode_brainstorm("s1", "topic_001")
    assert detail["topic_prompt"] == "Bound the top-prime residues"
    with pytest.raises(HTTPException) as refused:
        await routes.get_director_episode_brainstorm("other", "topic_001")
    assert refused.value.status_code == 404
