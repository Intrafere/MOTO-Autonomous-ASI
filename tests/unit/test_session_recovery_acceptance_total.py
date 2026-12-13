"""Session-file recovery resumes brainstorms from the accepted-event total.

Cleanup removals shrink ``submission_count``; the 30-acceptance cap and the
completion-review cadence count accepted events (``total_acceptances``).
"""
import json

import pytest

from backend.autonomous.memory.session_manager import SessionManager


def _write_session(session_dir, *, total_acceptances, submission_count):
    brainstorms = session_dir / "brainstorms"
    brainstorms.mkdir(parents=True)
    (session_dir / "session_stats.json").write_text(
        json.dumps({"current_brainstorm_id": "topic1"}), encoding="utf-8"
    )
    metadata = {
        "topic_id": "topic1",
        "topic_prompt": "Topic",
        "status": "in_progress",
        "submission_count": submission_count,
        "papers_generated": [],
    }
    if total_acceptances is not None:
        metadata["total_acceptances"] = total_acceptances
    (brainstorms / "brainstorm_topic1_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


@pytest.mark.asyncio
async def test_recovery_uses_accepted_total_not_retained_size(tmp_path):
    _write_session(tmp_path, total_acceptances=28, submission_count=24)

    state = await SessionManager()._recover_workflow_state_from_session_files(tmp_path)

    assert state["acceptance_count"] == 28
    assert state["last_completion_review_at"] == 20


@pytest.mark.asyncio
async def test_legacy_metadata_without_total_falls_back_to_retained_size(tmp_path):
    _write_session(tmp_path, total_acceptances=None, submission_count=13)

    state = await SessionManager()._recover_workflow_state_from_session_files(tmp_path)

    assert state["acceptance_count"] == 13
    assert state["last_completion_review_at"] == 10
