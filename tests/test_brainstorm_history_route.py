"""Stage 1 brainstorm history: every run's brainstorms, and legacy brainstorm reads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import autonomous as autonomous_route
from backend.autonomous.memory.session_manager import session_manager
from backend.shared.config import system_config


def _write_brainstorm(brainstorms_dir: Path, topic_id: str, created_at: str, text: str) -> None:
    brainstorms_dir.mkdir(parents=True, exist_ok=True)
    (brainstorms_dir / f"brainstorm_{topic_id}_metadata.json").write_text(json.dumps({
        "topic_id": topic_id,
        "topic_prompt": f"Topic {topic_id}",
        "status": "complete",
        "submission_count": 1,
        "created_at": created_at,
        "last_activity": created_at,
        "papers_generated": [],
    }), encoding="utf-8")
    (brainstorms_dir / f"brainstorm_{topic_id}.txt").write_text(text, encoding="utf-8")


def _write_session_prompt(session_dir: Path, prompt: str) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "session_metadata.json").write_text(
        json.dumps({"user_prompt": prompt}), encoding="utf-8"
    )


@pytest.fixture
def roots(tmp_path, monkeypatch):
    sessions = tmp_path / "auto_sessions"
    sessions.mkdir()
    legacy = tmp_path / "auto_brainstorms"
    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "auto_sessions_base_dir", str(sessions))
    monkeypatch.setattr(system_config, "auto_brainstorms_dir", str(legacy))
    monkeypatch.setattr(
        system_config, "auto_research_metadata_file", str(tmp_path / "auto_research_metadata.json")
    )
    monkeypatch.setattr(system_config, "auto_research_stats_file", str(tmp_path / "auto_research_stats.json"))
    monkeypatch.setattr(system_config, "auto_workflow_state_file", str(tmp_path / "auto_workflow_state.json"))
    monkeypatch.setattr(session_manager, "_session_path", None)
    monkeypatch.setattr(session_manager, "_session_id", None)
    return tmp_path, sessions, legacy


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(autonomous_route.router)
    with TestClient(app) as test_client:
        yield test_client


def _history(client) -> dict:
    response = client.get("/api/auto-research/brainstorm-history")
    assert response.status_code == 200
    return response.json()


def test_history_is_empty_without_brainstorms(roots, client) -> None:
    assert _history(client) == {"success": True, "brainstorms": [], "total_count": 0}


def test_history_lists_legacy_and_every_session_newest_first(roots, client) -> None:
    data_dir, sessions, legacy = roots
    (data_dir / "auto_research_metadata.json").write_text(
        json.dumps({"user_research_prompt": "Legacy question"}), encoding="utf-8"
    )
    _write_brainstorm(legacy, "topic_001", "2026-12-01T10:00:00", "SUBMISSION #1\nLegacy idea\n")
    _write_session_prompt(sessions / "alpha_2026-12-05_10-00", "Alpha question")
    _write_brainstorm(sessions / "alpha_2026-12-05_10-00" / "brainstorms", "topic_001",
                      "2026-12-05T10:00:00", "SUBMISSION #1\nAlpha idea\n")
    _write_brainstorm(sessions / "alpha_2026-12-05_10-00" / "brainstorms", "topic_002",
                      "2026-12-06T10:00:00", "SUBMISSION #1\nAlpha idea two\n")
    _write_session_prompt(sessions / "beta_2026-12-03_10-00", "Beta question")
    _write_brainstorm(sessions / "beta_2026-12-03_10-00" / "brainstorms", "topic_001",
                      "2026-12-03T10:00:00", "SUBMISSION #1\nBeta idea\n")
    (sessions / "no_brainstorms_2026-12-07_10-00").mkdir()

    data = _history(client)

    assert data["success"] is True and data["total_count"] == 4
    assert [item["history_id"] for item in data["brainstorms"]] == [
        "alpha_2026-12-05_10-00:topic_002",
        "alpha_2026-12-05_10-00:topic_001",
        "beta_2026-12-03_10-00:topic_001",
        "legacy:topic_001",
    ]
    by_id = {item["history_id"]: item for item in data["brainstorms"]}
    assert by_id["legacy:topic_001"]["session_id"] == "legacy"
    assert by_id["legacy:topic_001"]["user_prompt"] == "Legacy question"
    assert by_id["alpha_2026-12-05_10-00:topic_002"]["user_prompt"] == "Alpha question"
    assert by_id["beta_2026-12-03_10-00:topic_001"]["user_prompt"] == "Beta question"
    assert by_id["beta_2026-12-03_10-00:topic_001"]["topic_prompt"] == "Topic topic_001"
    assert by_id["beta_2026-12-03_10-00:topic_001"]["status"] == "complete"


def test_session_without_metadata_uses_readable_folder_prompt(roots, client) -> None:
    _, sessions, _ = roots
    _write_brainstorm(sessions / "solve_the_bridge_2026-12-05_10-00" / "brainstorms", "topic_001",
                      "2026-12-05T10:00:00", "SUBMISSION #1\nIdea\n")
    (item,) = _history(client)["brainstorms"]
    assert item["user_prompt"] == "Solve the bridge"


def test_legacy_brainstorm_reads_while_a_session_is_active(roots, client, monkeypatch) -> None:
    _, sessions, legacy = roots
    _write_brainstorm(legacy, "topic_001", "2026-12-01T10:00:00", "SUBMISSION #1\nLegacy idea\n")
    active = sessions / "active_2026-12-10_10-00"
    active.mkdir()
    monkeypatch.setattr(session_manager, "_session_path", active)
    monkeypatch.setattr(session_manager, "_session_id", active.name)

    response = client.get("/api/auto-research/brainstorm/topic_001", params={"session_id": "legacy"})

    assert response.status_code == 200
    body = response.json()
    assert body["topic_id"] == "topic_001"
    assert "Legacy idea" in body["content"]


def test_legacy_brainstorm_deletes_while_a_session_is_active(roots, client, monkeypatch) -> None:
    _, sessions, legacy = roots
    _write_brainstorm(legacy, "topic_001", "2026-12-01T10:00:00", "SUBMISSION #1\nLegacy idea\n")
    active = sessions / "active_2026-12-10_10-00"
    _write_brainstorm(active / "brainstorms", "topic_001", "2026-12-10T10:00:00", "SUBMISSION #1\nActive\n")
    monkeypatch.setattr(session_manager, "_session_path", active)
    monkeypatch.setattr(session_manager, "_session_id", active.name)

    response = client.delete(
        "/api/auto-research/brainstorm/topic_001",
        params={"session_id": "legacy", "confirm": "true"},
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "legacy"
    assert not (legacy / "brainstorm_topic_001_metadata.json").exists()
    assert (active / "brainstorms" / "brainstorm_topic_001_metadata.json").exists()


@pytest.mark.parametrize("session_id",["..", "missing_session", "a/b"])
def test_invalid_session_ids_are_rejected(roots, client, session_id) -> None:
    response = client.get("/api/auto-research/brainstorm/topic_001", params={"session_id": session_id})
    assert response.status_code == 404
    response = client.delete(
        "/api/auto-research/brainstorm/topic_001",
        params={"session_id": session_id, "confirm": "true"},
    )
    assert response.status_code == 404
