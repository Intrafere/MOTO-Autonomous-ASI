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
    assert listing["papers"] == [] and listing["pruned_papers"] == []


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
    # Same shape as the brainstorm reader route, plus the session.
    assert detail == {"session_id": "s1", **(await routes.get_brainstorm("topic_001", session_id="s1"))}
    with pytest.raises(HTTPException) as refused:
        await routes.get_director_episode_brainstorm("other", "topic_001")
    assert refused.value.status_code == 404


SEPARATOR = "=" * 80
BRAINSTORM_TEXT = (
    "BRAINSTORM DATABASE\n" + SEPARATOR + "\nSUBMISSION #1 | Accepted: 2026-12-11 10:05\n"
    + SEPARATOR + "\nResidue idea A\n"
)


def _write_topic(session_root, topic_id: str, text: str = BRAINSTORM_TEXT) -> None:
    folder = session_root / "brainstorms"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"brainstorm_{topic_id}_metadata.json").write_text(json.dumps({
        "topic_id": topic_id,
        "topic_prompt": f"Prompt of {topic_id}",
        "status": "complete",
        "submission_count": 1,
        "created_at": "2026-12-11T10:00:00",
        "last_activity": "2026-12-11T11:00:00",
        "papers_generated": ["paper_001"],
    }), encoding="utf-8")
    (folder / f"brainstorm_{topic_id}.txt").write_text(text, encoding="utf-8")


@pytest.fixture
def two_sessions(roots, monkeypatch):
    """An active session and a retired one, both holding topic_001."""
    from backend.api.routes import autonomous as routes

    active, retired = roots / "active_s", roots / "retired_s"
    _write_topic(active, "topic_001", "ACTIVE TEXT\n")
    _write_topic(retired, "topic_001")
    (retired / "session_metadata.json").write_text(json.dumps({
        "brainstorms": [{"topic_id": "topic_001", "status": "complete"}], "papers": [],
    }), encoding="utf-8")
    monkeypatch.setattr(session_manager, "_session_path", active)
    monkeypatch.setattr(session_manager, "_session_id", "active_s")
    monkeypatch.setattr(routes.brainstorm_memory, "_base_dir", active / "brainstorms")
    changes: list[str] = []
    monkeypatch.setattr(routes.translation_service, "note_outputs_changed", changes.append)
    return SimpleNamespace(routes=routes, active=active, retired=retired, changes=changes)


@pytest.mark.asyncio
async def test_brainstorm_reader_reads_another_session_in_the_same_shape(two_sessions) -> None:
    from fastapi import HTTPException

    routes = two_sessions.routes
    current = await routes.get_brainstorm("topic_001")
    assert current["content"] == "ACTIVE TEXT\n"
    # The active session's own ID is the active store too.
    assert await routes.get_brainstorm("topic_001", session_id="active_s") == current

    retired = await routes.get_brainstorm("topic_001", session_id="retired_s")
    assert set(retired) == set(current)
    assert retired["content"] == BRAINSTORM_TEXT
    assert retired["submissions"] == [
        {"number": 1, "timestamp": "2026-12-11 10:05", "content": "Residue idea A"}
    ]
    assert retired["last_activity"] == "2026-12-11T11:00:00"
    assert retired["papers_generated"] == ["paper_001"]

    for bad in ("missing", "..", "a/b"):
        with pytest.raises(HTTPException) as refused:
            await routes.get_brainstorm("topic_001", session_id=bad)
        assert refused.value.status_code == 404
    with pytest.raises(HTTPException) as absent:
        await routes.get_brainstorm("topic_404", session_id="retired_s")
    assert absent.value.status_code == 404


@pytest.mark.asyncio
async def test_deleting_another_sessions_brainstorm_leaves_the_active_session_alone(two_sessions, monkeypatch) -> None:
    from fastapi import HTTPException

    from backend.autonomous.core.proof_verification_stage import ProofVerificationStage

    routes = two_sessions.routes

    async def forbidden(*_args, **_kwargs):
        raise AssertionError("the active session's metadata must not change")

    monkeypatch.setattr(routes.research_metadata, "delete_brainstorm", forbidden)
    monkeypatch.setattr(routes.research_metadata, "set_current_brainstorm", forbidden)
    monkeypatch.setattr(routes.autonomous_coordinator, "clear_deleted_brainstorm_reference", forbidden)

    # A proof check running on that brainstorm blocks the delete.
    token = await ProofVerificationStage.reserve_source("brainstorm", "retired_s:topic_001")
    try:
        with pytest.raises(HTTPException) as busy:
            await routes.delete_brainstorm("topic_001", confirm=True, session_id="retired_s")
        assert busy.value.status_code == 400
    finally:
        await ProofVerificationStage.release_source("brainstorm", "retired_s:topic_001", token)
    assert (two_sessions.retired / "brainstorms" / "brainstorm_topic_001.txt").exists()

    result = await routes.delete_brainstorm("topic_001", confirm=True, session_id="retired_s")
    assert result["success"] and result["session_id"] == "retired_s"
    assert result["associated_papers"] == ["paper_001"]
    assert not (two_sessions.retired / "brainstorms" / "brainstorm_topic_001.txt").exists()
    assert not (two_sessions.retired / "brainstorms" / "brainstorm_topic_001_metadata.json").exists()
    saved = json.loads((two_sessions.retired / "session_metadata.json").read_text(encoding="utf-8"))
    assert saved["brainstorms"] == []
    assert two_sessions.changes == ["autonomous_brainstorm_deleted"]
    # The active session's topic of the same ID is untouched.
    assert (await routes.get_brainstorm("topic_001"))["content"] == "ACTIVE TEXT\n"

    with pytest.raises(HTTPException) as gone:
        await routes.delete_brainstorm("topic_001", confirm=True, session_id="missing")
    assert gone.value.status_code == 404


def _pinned_run_manager(session_id: str, source_id: str):
    """A run manager holding one unfinished check bound to ``session_id``."""
    from backend.autonomous.core.proof_run_manager import ProofRunControl, ProofRunManager
    from backend.shared.models import ProofRunSnapshot

    manager = ProofRunManager()
    manager._runs["proof-run-pinned"] = ProofRunControl(
        snapshot=ProofRunSnapshot(
            proof_run_id="proof-run-pinned",
            run_mode="one_round",
            scope="autonomous",
            source_type="brainstorm",
            source_id=source_id,
            proof_store_id="store",
            run_id=session_id,
            lifecycle_generation=1,
            status="running",
        ),
        source_session_id=session_id,
    )
    return manager


@pytest.mark.asyncio
async def test_a_check_pinned_to_a_session_blocks_deleting_that_sessions_brainstorm(
    two_sessions, monkeypatch
) -> None:
    """A plain check queued while the session was active is reserved under the plain
    ID but stays bound to the session, so its brainstorm cannot be deleted under it."""
    from fastapi import HTTPException

    from backend.autonomous.core import proof_run_manager as manager_module

    routes = two_sessions.routes
    monkeypatch.setattr(
        manager_module, "proof_run_manager", _pinned_run_manager("retired_s", "topic_001")
    )
    with pytest.raises(HTTPException) as busy:
        await routes.delete_brainstorm("topic_001", confirm=True, session_id="retired_s")
    assert busy.value.status_code == 400
    assert (two_sessions.retired / "brainstorms" / "brainstorm_topic_001.txt").exists()

    # The same check names the composite source too.
    monkeypatch.setattr(
        manager_module,
        "proof_run_manager",
        _pinned_run_manager("retired_s", "retired_s:topic_001"),
    )
    with pytest.raises(HTTPException):
        await routes.delete_brainstorm("topic_001", confirm=True, session_id="retired_s")

    # A check bound to the retired session never blocks the active session's topic_001.
    async def no_change(*_args, **_kwargs):
        return None

    monkeypatch.setattr(routes.research_metadata, "delete_brainstorm", no_change)
    monkeypatch.setattr(routes.research_metadata, "get_stats", lambda: _stats())
    result = await routes.delete_brainstorm("topic_001", confirm=True)
    assert result["success"]
    assert not (two_sessions.active / "brainstorms" / "brainstorm_topic_001.txt").exists()
    assert (two_sessions.retired / "brainstorms" / "brainstorm_topic_001.txt").exists()


async def _stats():
    return {}


@pytest.mark.asyncio
async def test_current_session_brainstorm_delete_refuses_during_a_proof_check(
    two_sessions, monkeypatch
) -> None:
    from fastapi import HTTPException

    from backend.autonomous.core import proof_run_manager as manager_module
    from backend.autonomous.core.proof_verification_stage import ProofVerificationStage

    routes = two_sessions.routes
    active_file = two_sessions.active / "brainstorms" / "brainstorm_topic_001.txt"
    token = await ProofVerificationStage.reserve_source("brainstorm", "active_s:topic_001")
    try:
        with pytest.raises(HTTPException) as busy:
            await routes.delete_brainstorm("topic_001", confirm=True)
        assert busy.value.status_code == 400
    finally:
        await ProofVerificationStage.release_source("brainstorm", "active_s:topic_001", token)
    monkeypatch.setattr(
        manager_module, "proof_run_manager", _pinned_run_manager("active_s", "topic_001")
    )
    with pytest.raises(HTTPException):
        await routes.delete_brainstorm("topic_001", confirm=True)
    assert active_file.exists()

    # The running-coordinator guard for the active topic still applies first.
    monkeypatch.setattr(routes.autonomous_coordinator, "_current_topic_id", "topic_001")
    monkeypatch.setattr(type(routes.autonomous_coordinator), "is_active", property(lambda self: True))
    with pytest.raises(HTTPException) as running:
        await routes.delete_brainstorm("topic_001", confirm=True)
    assert "autonomous research is running" in running.value.detail
    assert active_file.exists()


@pytest.mark.asyncio
async def test_a_plain_check_pinned_to_an_earlier_episode_never_blocks_the_active_topic(
    two_sessions, monkeypatch
) -> None:
    """Topic IDs restart per session: an earlier episode's check holds the plain
    reservation ``topic_001`` that the active session's own topic_001 also has."""
    from backend.autonomous.core import proof_run_manager as manager_module
    from backend.autonomous.core.proof_verification_stage import ProofVerificationStage

    routes = two_sessions.routes
    monkeypatch.setattr(
        manager_module, "proof_run_manager", _pinned_run_manager("retired_s", "topic_001")
    )

    async def no_change(*_args, **_kwargs):
        return None

    monkeypatch.setattr(routes.research_metadata, "delete_brainstorm", no_change)
    monkeypatch.setattr(routes.research_metadata, "get_stats", lambda: _stats())
    token = await ProofVerificationStage.reserve_source("brainstorm", "topic_001")
    try:
        result = await routes.delete_brainstorm("topic_001", confirm=True)
    finally:
        await ProofVerificationStage.release_source("brainstorm", "topic_001", token)
    assert result["success"]
    assert not (two_sessions.active / "brainstorms" / "brainstorm_topic_001.txt").exists()
    assert (two_sessions.retired / "brainstorms" / "brainstorm_topic_001.txt").exists()


@pytest.mark.asyncio
async def test_episode_listing_uses_the_current_list_shapes(two_sessions, monkeypatch) -> None:
    from backend.autonomous.memory.paper_library import PaperLibrary

    routes = two_sessions.routes
    papers = two_sessions.retired / "papers"
    (papers / "pruned").mkdir(parents=True)
    paper = {
        "paper_id": "paper_001", "title": "Reduction", "abstract": "We reduce.", "status": "complete",
        "source_brainstorm_ids": ["topic_001"], "created_at": "2026-12-11T12:00:00", "word_count": 3,
    }
    (papers / "paper_paper_001_metadata.json").write_text(json.dumps(paper), encoding="utf-8")
    (papers / "paper_paper_001.txt").write_text("Abstract\nWe reduce.\n", encoding="utf-8")
    pruned = {**paper, "paper_id": "paper_002", "status": "pruned", "pruned_by": "user"}
    (papers / "pruned" / "pruned_paper_paper_002_metadata.json").write_text(json.dumps(pruned), encoding="utf-8")
    (papers / "pruned" / "pruned_paper_paper_002.txt").write_text("PRUNED\nbody\n", encoding="utf-8")

    async def complete(self, paper_id):
        return True

    monkeypatch.setattr(PaperLibrary, "_is_paper_complete", complete)
    listing = await director_episode_archive.episode_listing("retired_s")

    current_brainstorm_keys = set((await routes.get_all_brainstorms())["brainstorms"][0])
    assert set(listing["brainstorms"][0]) == current_brainstorm_keys

    [listed] = listing["papers"]
    current_paper_keys = {
        "paper_id", "title", "abstract", "word_count", "proof_count", "paper_word_count", "proof_word_count",
        "total_word_count", "paper_character_count", "proof_character_count", "total_character_count",
        "source_brainstorm_ids", "referenced_papers", "status", "created_at", "model_usage", "critique_avg",
    }
    assert current_paper_keys <= set(listed)
    assert (listed["session_id"], listed["history_id"]) == ("retired_s", "retired_s:paper_001")
    [pruned_entry] = listing["pruned_papers"]
    assert pruned_entry["paper_id"] == "paper_002" and pruned_entry["is_pruned"]
    assert pruned_entry["history_id"] == "retired_s:paper_002"

    assert await director_episode_archive.episode_listing("missing") == {
        "brainstorms": [], "papers": [], "pruned_papers": [], "proofs": [],
    }
