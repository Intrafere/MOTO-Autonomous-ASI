"""Opt-in Autonomous auto-resume: when it resumes, how it waits, and when it stays stopped."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.api import autonomous_auto_resume as auto_resume_module
from backend.api.autonomous_auto_resume import (
    AutonomousAutoResume,
    FIRST_RETRY_SECONDS,
    MAX_RETRY_SECONDS,
    STATE_IDLE,
    STATE_RESUME,
    STATE_RUNNING,
)
from backend.autonomous.memory.research_metadata import research_metadata
from backend.shared.cli_control import START_TEMPLATE_DIR_NAME
from backend.shared.config import system_config


class _Harness:
    def __init__(self, service: AutonomousAutoResume) -> None:
        self.service = service
        self.sleeps: list[float] = []
        self.starts: list[dict] = []
        self.events: list[tuple[str, dict]] = []
        self.start_errors: list[BaseException] = []
        self.now = 1000.0
        service._monotonic = lambda: self.now
        service._sleep = self._sleep
        service._start_from_template = self._start
        service._broadcast = self._broadcast

    async def _sleep(self, delay: float) -> None:
        self.sleeps.append(delay)

    async def _start(self, template: dict):
        if self.start_errors:
            raise self.start_errors.pop(0)
        self.starts.append(template)
        # The real Start route reports the committed run.
        self.service.note_started("autonomous")
        return {"success": True}

    async def _broadcast(self, event: str, data: dict) -> None:
        self.events.append((event, data))


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "autonomous_auto_resume_enabled", True)
    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    templates = tmp_path / START_TEMPLATE_DIR_NAME
    templates.mkdir()
    (templates / "autonomous.json").write_text(
        json.dumps({"request": {"user_research_prompt": "Prove it"}}), encoding="utf-8"
    )

    async def _workflow_state():
        return {}

    monkeypatch.setattr(research_metadata, "get_workflow_state", _workflow_state)
    monkeypatch.setattr(research_metadata, "has_interrupted_workflow", lambda: True)
    monkeypatch.setattr(auto_resume_module.sleep_inhibitor, "acquire", lambda owner: None)
    monkeypatch.setattr(auto_resume_module.sleep_inhibitor, "release", lambda owner: None)
    return _Harness(AutonomousAutoResume())


def _event(reason: str):
    return SimpleNamespace(reason=reason)


async def _settle(service: AutonomousAutoResume) -> None:
    task = service._task
    if task is not None:
        await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_recoverable_stop_resumes_after_a_wait(harness):
    service = harness.service
    service.note_started("autonomous")
    assert service.read_state()["state"] == STATE_RUNNING

    service.note_terminal(_event("internal_error"))
    assert service.read_state()["state"] == STATE_RESUME
    await _settle(service)

    assert harness.sleeps == [FIRST_RETRY_SECONDS]
    assert harness.starts == [{"user_research_prompt": "Prove it"}]
    assert service.read_state()["state"] == STATE_RUNNING
    assert [name for name, _ in harness.events] == [
        "autonomous_auto_resume_scheduled",
        "autonomous_auto_resume_started",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["context_overflow", "credit_exhaustion", "max_runtime_reached", ""])
async def test_other_endings_stay_stopped(harness, reason):
    service = harness.service
    service.note_started("autonomous")

    service.note_terminal(_event(reason) if reason else None)

    assert service._task is None
    assert service.read_state()["state"] == STATE_IDLE


@pytest.mark.asyncio
async def test_disabled_never_resumes(harness, monkeypatch):
    monkeypatch.setattr(system_config, "autonomous_auto_resume_enabled", False)
    service = harness.service

    service.note_terminal(_event("internal_error"))

    assert service._task is None
    assert service.read_state()["state"] == STATE_IDLE
    assert service.resume_at_boot() is None


@pytest.mark.asyncio
async def test_user_stop_and_other_workflow_cancel_a_pending_resume(harness):
    service = harness.service
    never = asyncio.Event()

    async def _block(delay):
        await never.wait()

    service._sleep = _block
    service.note_terminal(_event("proof_stage_error"))
    pending = service._task
    service.note_user_stopped()
    await asyncio.gather(pending, return_exceptions=True)
    assert pending.cancelled()
    assert service.read_state()["state"] == STATE_IDLE

    service.note_started("autonomous")
    service.note_terminal(_event("proof_stage_error"))
    pending = service._task
    service.note_workflow_committed("autonomous")
    assert not pending.done()
    service.note_workflow_committed("aggregator")
    await asyncio.gather(pending, return_exceptions=True)
    assert pending.cancelled()
    assert service.read_state()["state"] == STATE_IDLE
    assert harness.starts == []


@pytest.mark.asyncio
async def test_failed_starts_retry_with_growing_waits_and_no_cap(harness):
    service = harness.service
    harness.start_errors = [RuntimeError("embedding not ready")] * 8

    service.note_terminal(_event("local_model_unavailable"))
    await _settle(service)

    expected = [min(FIRST_RETRY_SECONDS * 2 ** n, MAX_RETRY_SECONDS) for n in range(9)]
    assert harness.sleeps == expected
    assert len(harness.starts) == 1
    failures = [data for name, data in harness.events if name == "autonomous_auto_resume_failed"]
    assert len(failures) == 8
    assert failures[0]["error_type"] == "RuntimeError"


@pytest.mark.asyncio
async def test_start_conflict_abandons_the_resume(harness):
    from fastapi import HTTPException

    service = harness.service
    harness.start_errors = [
        HTTPException(status_code=400, detail="Cannot start Autonomous Research while Aggregator is running. Stop Aggregator first.")
    ]

    service.note_terminal(_event("internal_error"))
    await _settle(service)

    assert harness.sleeps == [FIRST_RETRY_SECONDS]
    assert harness.starts == []
    assert service.read_state()["state"] == STATE_IDLE


@pytest.mark.asyncio
async def test_quick_repeat_stops_back_off_until_a_healthy_run(harness):
    service = harness.service
    for _ in range(3):
        service.note_terminal(_event("internal_error"))
        await _settle(service)
        harness.now += 60  # each resumed run fails again within a minute
    assert harness.sleeps == [FIRST_RETRY_SECONDS, 2 * FIRST_RETRY_SECONDS, 4 * FIRST_RETRY_SECONDS]

    harness.now += 2 * 3600  # this resumed run stayed up long enough
    service.note_terminal(_event("internal_error"))
    await _settle(service)
    assert harness.sleeps[-1] == FIRST_RETRY_SECONDS


@pytest.mark.asyncio
async def test_boot_resumes_after_crash_or_clean_shutdown(harness):
    service = harness.service
    service.note_started("autonomous")  # then the process dies

    fresh = AutonomousAutoResume()
    boot = _Harness(fresh)
    task = fresh.resume_at_boot()
    assert task is not None
    await _settle(fresh)
    assert boot.starts and fresh.read_state()["state"] == STATE_RUNNING

    fresh.note_backend_shutdown(autonomous_active=True)
    assert fresh.read_state() == {**fresh.read_state(), "state": STATE_RESUME, "reason": "backend_restart"}
    fresh.note_terminal(None)  # the run's own stop during shutdown changes nothing
    assert fresh.read_state()["state"] == STATE_RESUME


@pytest.mark.asyncio
async def test_boot_does_nothing_after_user_stop(harness):
    service = harness.service
    service.note_started("autonomous")
    service.note_user_stopped()

    assert AutonomousAutoResume().resume_at_boot() is None


@pytest.mark.asyncio
async def test_nothing_to_resume_or_no_settings_abandons(harness, monkeypatch, tmp_path):
    service = harness.service
    monkeypatch.setattr(research_metadata, "has_interrupted_workflow", lambda: False)
    service.note_terminal(_event("internal_error"))
    await _settle(service)
    assert harness.starts == []
    assert service.read_state()["reason"] == "nothing_to_resume"

    monkeypatch.setattr(research_metadata, "has_interrupted_workflow", lambda: True)
    (tmp_path / START_TEMPLATE_DIR_NAME / "autonomous.json").unlink()
    service.note_terminal(_event("internal_error"))
    await _settle(service)
    assert harness.starts == []
    assert service.read_state()["reason"] == "no_start_settings"


def test_lean_path_too_long_is_not_resumable(harness, monkeypatch):
    class _Client:
        def get_workspace_status(self):
            return {"state": "failed", "retry_available": False}

    import backend.shared.lean4_client as lean4_client

    monkeypatch.setattr(lean4_client, "get_lean4_client", lambda: _Client())
    assert not harness.service._is_auto_resumable("lean_workspace_repair_required")


@pytest.mark.asyncio
async def test_a_user_stop_wins_over_an_ending_reported_while_stopping(harness):
    service = harness.service
    service.note_started("autonomous")
    service.note_user_stopped()  # the Stop route records this before tearing down

    service.note_terminal(_event("internal_error"))  # raised during teardown

    assert service._task is None
    assert service.read_state()["state"] == STATE_IDLE
    service.note_started("autonomous")  # a later Start clears the user stop
    service.note_terminal(_event("internal_error"))
    assert service._task is not None
    service._cancel_pending()


@pytest.mark.asyncio
async def test_an_attempt_waiting_for_the_start_lock_sees_a_later_stop(harness):
    service = harness.service
    seen = []

    async def _start(template):
        service.note_user_stopped()  # Stop held the lock while this attempt waited
        seen.append(service.auto_start_cancelled())
        from fastapi import HTTPException

        raise HTTPException(status_code=auto_resume_module.AUTO_START_CANCELLED_STATUS, detail="cancelled")

    service._start_from_template = _start
    service.note_terminal(_event("internal_error"))
    await asyncio.gather(service._task, return_exceptions=True)

    assert seen == [True]
    assert harness.starts == []
    assert service.read_state()["state"] == STATE_IDLE
    assert not service.auto_start_cancelled()  # user requests never see the flag


@pytest.mark.asyncio
async def test_stop_route_cancels_a_due_resume_while_idle(harness, monkeypatch):
    from backend.api.routes import autonomous as route

    never = asyncio.Event()

    async def _block(delay):
        await never.wait()

    monkeypatch.setattr(route, "autonomous_auto_resume", harness.service)
    harness.service._sleep = _block
    harness.service.note_terminal(_event("internal_error"))
    pending = harness.service._task

    result = await route.stop_autonomous_research()

    assert result["success"] is True
    await asyncio.gather(pending, return_exceptions=True)
    assert pending.cancelled()
    assert harness.service.read_state()["state"] == STATE_IDLE


@pytest.mark.asyncio
async def test_each_scheduled_resume_has_its_own_activity_identity(harness):
    service = harness.service
    service.note_terminal(_event("internal_error"))
    await _settle(service)
    fresh = AutonomousAutoResume()
    boot = _Harness(fresh)
    fresh._write_state(STATE_RESUME, reason="internal_error")
    fresh.resume_at_boot()
    await _settle(fresh)
    ids = [data["event_id"] for name, data in harness.events + boot.events if name == "autonomous_auto_resume_scheduled"]
    assert len(ids) == 2 and len(set(ids)) == 2
