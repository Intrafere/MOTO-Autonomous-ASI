"""Save & Restart: restart plan, helper request, boot resume, and routes."""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import save_and_restart as restart_module
from backend.api.routes import system_restart
from backend.api.save_and_restart import (
    HELPER_REQUEST_SCHEMA,
    PLAN_SCHEMA,
    SaveAndRestart,
    SaveRestartUnavailable,
)
from backend.autonomous.core import autonomous_director as director_module
from backend.autonomous.core import proof_run_manager as manager_module
from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
from backend.autonomous.core.proof_run_manager import ProofRunManager, proof_run_manager
from backend.shared import workflow_start_guard as guard_module
from backend.shared.cli_control import START_TEMPLATE_DIR_NAME
from backend.shared.config import system_config
from backend.shared.models import ProofCheckRequest


class _FakeGuard:
    def __init__(self) -> None:
        self.active_owner = None
        self.reserved = 0

    @asynccontextmanager
    async def reserve(self):
        self.reserved += 1
        yield


class _Harness:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.service = SaveAndRestart()
        self.record = {
            "instance_id": str(system_config.instance_id),
            "backend_window_pid": os.getpid(),
            "frontend_window_pid": 4321,
        }
        self.spawned: list[Path] = []
        self.exits: list[bool] = []
        self.sleeps: list[float] = []
        self.spawn_error: Exception | None = None
        self.service._launcher_record_reader = lambda: self.record
        self.service._spawn_helper = self._spawn
        self.service._request_exit = lambda: self.exits.append(True)
        self.service._sleep = self._sleep

    def _spawn(self, path: Path) -> None:
        if self.spawn_error is not None:
            raise self.spawn_error
        self.spawned.append(path)

    async def _sleep(self, delay: float) -> None:
        self.sleeps.append(delay)

    @property
    def restart_dir(self) -> Path:
        return self.data_dir / restart_module.RESTART_DIR_NAME

    def write_template(self, mode: str, request: dict) -> None:
        directory = self.data_dir / START_TEMPLATE_DIR_NAME
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{mode}.json").write_text(json.dumps({"request": request}), encoding="utf-8")


@pytest.fixture
def guard(monkeypatch):
    fake = _FakeGuard()
    monkeypatch.setattr(guard_module, "workflow_start_guard", fake)
    return fake


@pytest.fixture
def director(monkeypatch):
    fake = SimpleNamespace(owns_run=False)
    monkeypatch.setattr(director_module, "autonomous_director", fake)
    return fake


@pytest.fixture
def proof_runs(monkeypatch):
    runs: list[dict] = []

    async def _restart_requests():
        return [dict(run) for run in runs]

    monkeypatch.setattr(proof_run_manager, "restart_requests", _restart_requests)
    return runs


@pytest.fixture
def harness(tmp_path, monkeypatch, guard, director, proof_runs):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "data_dir", str(data_dir))
    monkeypatch.setattr(system_config, "logs_dir", str(tmp_path / "logs"))
    monkeypatch.setattr(autonomous_coordinator, "_direct_answer_enabled", False)
    monkeypatch.setattr(autonomous_coordinator, "_direct_answer_writing", False)
    monkeypatch.setattr(autonomous_coordinator, "_direct_answer_reason", "")
    monkeypatch.setattr(autonomous_coordinator, "get_runtime_limit", lambda: None)
    return _Harness(data_dir)


def _autonomous_template(**overrides) -> dict:
    body = {
        "user_research_prompt": "Solve the goal.",
        "submitter_configs": [{
            "submitter_id": 1,
            "model_id": "x/model",
            "provider": "openrouter",
            "context_window": 100_000,
            "max_output_tokens": 10_000,
        }],
        "validator_model": "x/validator",
    }
    body.update(overrides)
    return body


def _plan(**fields) -> dict:
    plan = {
        "schema": PLAN_SCHEMA,
        "created_at_epoch": time.time(),
        "restart_id": "r-1",
        "workflow": None,
        "proof_runs": [],
    }
    plan.update(fields)
    return plan


def _write_plan(harness: _Harness, plan) -> Path:
    harness.restart_dir.mkdir(parents=True, exist_ok=True)
    path = harness.restart_dir / restart_module.PLAN_FILE_NAME
    path.write_text(plan if isinstance(plan, str) else json.dumps(plan), encoding="utf-8")
    return path


# -- availability ----------------------------------------------------------------


def test_available_for_a_launcher_started_desktop_backend(harness) -> None:
    assert harness.service.unavailable_reason() == ""


def test_unavailable_in_generic_mode(harness, monkeypatch) -> None:
    monkeypatch.setattr(system_config, "generic_mode", True)
    assert "desktop app" in harness.service.unavailable_reason()


def test_unavailable_when_not_opened_by_the_launcher(harness) -> None:
    harness.service._launcher_record_reader = lambda: None
    assert "launcher" in harness.service.unavailable_reason()


def test_unavailable_while_a_restart_is_pending(harness) -> None:
    harness.service._pending_restart_id = "r-1"
    assert "already under way" in harness.service.unavailable_reason()


def test_launcher_record_must_match_this_process_and_instance(harness, tmp_path, monkeypatch) -> None:
    state_path = tmp_path / ".moto_launcher_state.json"
    monkeypatch.setattr(restart_module, "LAUNCHER_STATE_PATH", state_path)
    service = SaveAndRestart()
    assert service._read_launcher_record() is None
    instance = str(system_config.instance_id)
    state_path.write_text(json.dumps({"instances": [
        {"instance_id": instance, "backend_window_pid": os.getpid() + 1},
        {"instance_id": "other", "backend_window_pid": os.getpid()},
    ]}), encoding="utf-8")
    assert service._read_launcher_record() is None
    own = {"instance_id": instance, "backend_window_pid": os.getpid(), "frontend_window_pid": 9}
    state_path.write_text(json.dumps({"instances": [own]}), encoding="utf-8")
    assert service._read_launcher_record() == own
    state_path.write_text("not json", encoding="utf-8")
    assert service._read_launcher_record() is None


# -- plan capture ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_nothing_running_captures_an_empty_plan(harness) -> None:
    plan = await harness.service.capture_plan()
    assert plan["schema"] == PLAN_SCHEMA
    assert plan["workflow"] is None and plan["proof_runs"] == []
    summary = SaveAndRestart.summarize_plan(plan)
    assert summary == {"workflow": None, "proof_runs": [], "nothing_running": True, "notes": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "mode"),
    [
        ("manual_aggregator", "aggregator"),
        ("manual_compiler", "compiler"),
        ("manual_compiler_proof_only", "compiler"),
        ("leanoj", "leanoj"),
    ],
)
async def test_each_workflow_owner_is_captured_with_its_template(harness, guard, owner, mode) -> None:
    guard.active_owner = owner
    harness.write_template(mode, {"marker": mode})
    plan = await harness.service.capture_plan()
    assert plan["workflow"] == {"mode": mode, "template": {"marker": mode}}
    summary = SaveAndRestart.summarize_plan(plan)
    assert summary["workflow"]["label"] == restart_module.MODE_LABELS[mode]
    assert summary["notes"] == [] and summary["nothing_running"] is False


@pytest.mark.asyncio
async def test_unknown_owner_is_not_captured(harness, guard) -> None:
    guard.active_owner = "translation"
    assert (await harness.service.capture_plan())["workflow"] is None


@pytest.mark.asyncio
async def test_autonomous_run_keeps_its_remaining_runtime(harness, guard, monkeypatch) -> None:
    guard.active_owner = "autonomous"
    harness.write_template("autonomous", {"marker": "plain"})
    monkeypatch.setattr(autonomous_coordinator, "get_runtime_limit", lambda: {"remaining_seconds": 1234.5})
    workflow = (await harness.service.capture_plan())["workflow"]
    assert workflow == {
        "mode": "autonomous",
        "remaining_runtime_seconds": 1234.5,
        "direct_answer_reason": "",
        "template": {"marker": "plain"},
    }
    summary = SaveAndRestart.summarize_plan({"workflow": workflow})
    assert summary["workflow"]["remaining_runtime_seconds"] == 1234


@pytest.mark.asyncio
async def test_direct_answer_run_is_captured_as_think(harness, guard, monkeypatch) -> None:
    guard.active_owner = "autonomous"
    harness.write_template("think", {"marker": "think"})
    harness.write_template("autonomous", {"marker": "plain"})
    monkeypatch.setattr(autonomous_coordinator, "_direct_answer_enabled", True)
    monkeypatch.setattr(autonomous_coordinator, "_direct_answer_reason", "time_limit:1h")
    workflow = (await harness.service.capture_plan())["workflow"]
    assert workflow["mode"] == "think"
    assert workflow["template"] == {"marker": "think"}
    assert workflow["direct_answer_reason"] == "time_limit:1h"
    assert "remaining_runtime_seconds" not in workflow


@pytest.mark.asyncio
async def test_a_directed_run_is_captured_as_director_even_between_episodes(harness, guard, director) -> None:
    director.owns_run = True
    guard.active_owner = None
    plan = await harness.service.capture_plan()
    assert plan["workflow"] == {"mode": "director", "template": None}
    summary = SaveAndRestart.summarize_plan(plan)
    assert summary["notes"] == []
    assert summary["workflow"]["label"] == restart_module.MODE_LABELS["director"]


@pytest.mark.asyncio
async def test_missing_template_is_explained_in_the_notes(harness, guard) -> None:
    guard.active_owner = "manual_aggregator"
    plan = await harness.service.capture_plan()
    assert plan["workflow"] == {"mode": "aggregator", "template": None}
    notes = SaveAndRestart.summarize_plan(plan)["notes"]
    assert len(notes) == 1 and "press Start" in notes[0]


@pytest.mark.asyncio
async def test_proof_runs_are_summarized_without_model_settings(harness, proof_runs) -> None:
    proof_runs.append({
        "request": {
            "source_type": "paper",
            "source_id": "paper-1",
            "run_mode": "loop_with_pruning",
            "proof_runtime_config": {"secret-ish": "settings"},
        },
        "pinned_session_id": "S1",
        "source_title": "Paper One",
        "resume_progress": {"last_completed_round": 3, "consecutive_no_discovery_rounds": 1},
    })
    summary = SaveAndRestart.summarize_plan(await harness.service.capture_plan())
    assert summary["proof_runs"] == [{
        "source_type": "paper",
        "source_id": "paper-1",
        "source_title": "Paper One",
        "run_mode": "loop_with_pruning",
        "run_mode_label": "continuous loop",
        "last_completed_round": 3,
    }]
    assert summary["nothing_running"] is False


# -- status ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_reports_availability_plan_and_last_helper_result(harness) -> None:
    status = await harness.service.status()
    assert status["boot_id"] == harness.service.boot_id
    assert status["available"] is True and status["unavailable_reason"] == ""
    assert status["restart_pending"] is False
    assert status["plan"]["nothing_running"] is True
    assert status["restore"] == {"state": "none", "restart_id": None, "items": []}
    assert status["last_helper_result"] is None

    harness.restart_dir.mkdir(parents=True)
    (harness.restart_dir / restart_module.HELPER_RESULT_FILE_NAME).write_text(json.dumps({
        "ok": False, "restart_id": "r-0", "finished_at": "2026-01-01T00:00:00+00:00",
        "error": "port busy", "new_backend_pid": None,
    }), encoding="utf-8")
    harness.service._pending_restart_id = "r-1"
    status = await harness.service.status()
    assert status["plan"] is None and status["restart_pending"] is True
    assert status["available"] is False
    assert status["last_helper_result"] == {
        "ok": False, "restart_id": "r-0", "finished_at": "2026-01-01T00:00:00+00:00", "error": "port busy",
    }


# -- request ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_writes_files_spawns_the_helper_and_schedules_exit(harness, guard, monkeypatch) -> None:
    monkeypatch.setattr(restart_module, "EXIT_DELAY_SECONDS", 0.0)
    guard.active_owner = "manual_aggregator"
    harness.write_template("aggregator", {"marker": "agg"})
    result = await harness.service.request_restart()

    assert guard.reserved == 1
    restart_id = result["restart_id"]
    assert result["boot_id"] == harness.service.boot_id
    assert result["plan"]["workflow"]["mode"] == "aggregator"

    plan = json.loads((harness.restart_dir / restart_module.PLAN_FILE_NAME).read_text(encoding="utf-8"))
    assert plan["restart_id"] == restart_id and plan["workflow"]["template"] == {"marker": "agg"}
    request_path = harness.restart_dir / restart_module.HELPER_REQUEST_FILE_NAME
    request = json.loads(request_path.read_text(encoding="utf-8"))
    assert request["schema"] == HELPER_REQUEST_SCHEMA
    assert request["restart_id"] == restart_id
    assert request["backend_pid"] == os.getpid()
    assert request["instance_id"] == str(system_config.instance_id)
    assert request["backend_port"] == int(system_config.backend_port)
    assert Path(request["data_root"]) == harness.data_dir.resolve()
    assert request["write_runtime_lock"] is False
    assert request["launcher_record"] == harness.record
    assert request["deadline_seconds"] == restart_module.HELPER_DEADLINE_SECONDS
    pending = json.loads(harness.service.pending_marker_path().read_text(encoding="utf-8"))
    assert pending["restart_id"] == restart_id and pending["backend_pid"] == os.getpid()
    expected_deadline = (
        time.time() + restart_module.HELPER_DEADLINE_SECONDS + restart_module.HELPER_AFTER_EXIT_SECONDS
    )
    assert expected_deadline - 60 < pending["deadline_epoch"] <= expected_deadline
    assert guard.start_block_reason == restart_module.RESTARTING_MESSAGE

    assert harness.spawned == [request_path]
    assert harness.service._pending_restart_id == restart_id
    assert harness.exits == []
    await asyncio.sleep(0.05)
    assert harness.exits == [True]

    with pytest.raises(SaveRestartUnavailable, match="already under way"):
        await harness.service.request_restart()
    assert len(harness.spawned) == 1


@pytest.mark.asyncio
async def test_request_keeps_the_runtime_lock_current_for_its_owner(harness, monkeypatch) -> None:
    monkeypatch.setattr(restart_module, "EXIT_DELAY_SECONDS", 60.0)
    (harness.data_dir / ".moto_runtime.lock").write_text(
        json.dumps({"backend_pid": os.getpid()}), encoding="utf-8"
    )
    await harness.service.request_restart()
    request = json.loads(
        (harness.restart_dir / restart_module.HELPER_REQUEST_FILE_NAME).read_text(encoding="utf-8")
    )
    assert request["write_runtime_lock"] is True


@pytest.mark.asyncio
async def test_request_is_refused_when_unavailable(harness) -> None:
    harness.service._launcher_record_reader = lambda: None
    with pytest.raises(SaveRestartUnavailable, match="launcher"):
        await harness.service.request_restart()
    assert not harness.restart_dir.exists()
    assert harness.spawned == []


@pytest.mark.asyncio
async def test_helper_spawn_failure_cleans_up_and_raises(harness, guard) -> None:
    harness.spawn_error = OSError("no python")
    with pytest.raises(SaveRestartUnavailable, match="restart helper"):
        await harness.service.request_restart()
    assert list(harness.restart_dir.iterdir()) == []
    assert harness.service._pending_restart_id is None
    assert harness.exits == []
    assert harness.service.unavailable_reason() == ""
    assert not getattr(guard, "start_block_reason", "")


# -- boot ------------------------------------------------------------------------


def test_take_plan_at_boot_is_one_shot(harness) -> None:
    path = _write_plan(harness, _plan(workflow={"mode": "aggregator", "template": {}}))
    plan = harness.service.take_plan_at_boot()
    assert plan is not None and plan["workflow"]["mode"] == "aggregator"
    assert not path.exists()
    assert harness.service._restore == {"state": "pending", "restart_id": "r-1", "items": []}
    assert harness.service.take_plan_at_boot() is None


def test_take_plan_at_boot_ignores_a_missing_plan(harness) -> None:
    assert harness.service.take_plan_at_boot() is None
    assert harness.service._restore["state"] == "none"


@pytest.mark.parametrize(
    "plan",
    [
        "not json",
        json.dumps(["a", "list"]),
        json.dumps(_plan(schema="other-schema")),
        json.dumps(_plan(created_at_epoch=time.time() - restart_module.PLAN_MAX_AGE_SECONDS - 10)),
        json.dumps(_plan(created_at_epoch=time.time() + 3600)),
        json.dumps(_plan(created_at_epoch="yesterday")),
        json.dumps(_plan(workflow="autonomous")),
        json.dumps(_plan(proof_runs={"not": "a list"})),
    ],
    ids=["unreadable", "not-object", "schema", "stale", "future", "bad-time", "bad-workflow", "bad-runs"],
)
def test_take_plan_at_boot_rejects_bad_plans_and_still_deletes_them(harness, plan) -> None:
    path = _write_plan(harness, plan)
    assert harness.service.take_plan_at_boot() is None
    assert not path.exists()
    assert harness.service._restore["state"] == "none"


def test_take_plan_at_boot_drops_unreadable_proof_runs(harness) -> None:
    _write_plan(harness, _plan(proof_runs=[{"request": {}}, "junk", 3]))
    assert harness.service.take_plan_at_boot()["proof_runs"] == [{"request": {}}]


def test_take_plan_at_boot_is_off_in_generic_mode(harness, monkeypatch) -> None:
    path = _write_plan(harness, _plan())
    monkeypatch.setattr(system_config, "generic_mode", True)
    assert harness.service.take_plan_at_boot() is None
    assert path.exists()


def test_boot_resume_helpers_read_the_workflow_mode() -> None:
    for mode, autonomous, director in [
        ("autonomous", True, False),
        ("think", True, False),
        ("director", True, True),
        ("aggregator", False, False),
    ]:
        plan = {"workflow": {"mode": mode}}
        assert SaveAndRestart.resumes_autonomous(plan) is autonomous
        assert SaveAndRestart.resumes_director(plan) is director
    assert SaveAndRestart.resumes_autonomous(None) is False
    assert SaveAndRestart.resumes_director({"workflow": None}) is False


def test_leanoj_boot_start_runs_only_when_no_other_workflow_resumes() -> None:
    assert SaveAndRestart.allows_leanoj_boot_start(None) is True
    assert SaveAndRestart.allows_leanoj_boot_start({"workflow": None}) is True
    assert SaveAndRestart.allows_leanoj_boot_start({"workflow": {"mode": "leanoj"}}) is True
    for mode in ("aggregator", "compiler", "autonomous", "think", "director"):
        assert SaveAndRestart.allows_leanoj_boot_start({"workflow": {"mode": mode}}) is False


def test_schedule_restore_without_a_plan_does_nothing(harness) -> None:
    assert harness.service.schedule_restore(None) is None


# -- restore ---------------------------------------------------------------------


async def _restore(harness: _Harness, plan: dict) -> dict:
    task = harness.service.schedule_restore(plan)
    await task
    status = await harness.service.status()
    return status["restore"]


@pytest.fixture
def autonomous_routes(monkeypatch):
    from backend.api.routes import autonomous as autonomous_routes_module

    calls: dict = {"starts": [], "finish": [], "armed": []}

    async def _start(request):
        calls["starts"].append(request)
        return {"success": True}

    async def _finish(reason):
        calls["finish"].append(reason)
        return True

    monkeypatch.setattr(autonomous_routes_module, "start_autonomous_research", _start)
    monkeypatch.setattr(autonomous_routes_module, "finish_autonomous_with_direct_answer", _finish)
    monkeypatch.setattr(autonomous_coordinator, "arm_runtime_limit", lambda seconds: calls["armed"].append(seconds))
    return calls


@pytest.mark.asyncio
async def test_restore_starts_autonomous_and_rearms_its_runtime_limit(harness, autonomous_routes) -> None:
    restore = await _restore(harness, _plan(workflow={
        "mode": "autonomous",
        "template": _autonomous_template(),
        "remaining_runtime_seconds": 20.0,
        "direct_answer_reason": "",
    }))
    assert harness.sleeps == [restart_module.RESTORE_DELAY_SECONDS]
    assert len(autonomous_routes["starts"]) == 1
    assert autonomous_routes["starts"][0].user_research_prompt == "Solve the goal."
    assert autonomous_routes["armed"] == [60.0]
    assert autonomous_routes["finish"] == []
    assert restore["state"] == "done" and restore["finished_at"]
    assert restore["items"] == [{
        "kind": "workflow", "label": "Autonomous Research", "status": "resumed", "detail": "",
    }]
    saved = json.loads((harness.restart_dir / "last_restore.json").read_text(encoding="utf-8"))
    assert saved["state"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["exploration_complete", "time_limit:1h", "finish_requested"])
async def test_restore_writes_a_direct_answer_again_for_its_recorded_reason(
    harness, autonomous_routes, reason
) -> None:
    await _restore(harness, _plan(workflow={
        "mode": "think",
        "template": _autonomous_template(direct_answer_enabled=True),
        "remaining_runtime_seconds": 500.0,
        "direct_answer_reason": reason,
    }))
    assert len(autonomous_routes["starts"]) == 1
    assert autonomous_routes["armed"] == []
    assert autonomous_routes["finish"] == [reason]


@pytest.mark.asyncio
async def test_restore_of_a_think_run_not_answering_yet_rearms_its_limit(harness, autonomous_routes) -> None:
    await _restore(harness, _plan(workflow={
        "mode": "think",
        "template": _autonomous_template(direct_answer_enabled=True),
        "remaining_runtime_seconds": 500.0,
        "direct_answer_reason": "",
    }))
    assert autonomous_routes["finish"] == []
    assert autonomous_routes["armed"] == [500.0]


@pytest.fixture
def auto_resume_calls(monkeypatch):
    from backend.api import autonomous_auto_resume as auto_resume_module

    calls: list[bool] = []
    monkeypatch.setattr(
        auto_resume_module.autonomous_auto_resume, "resume_at_boot", lambda: calls.append(True)
    )
    return calls


@pytest.mark.asyncio
async def test_a_failed_autonomous_restore_falls_back_to_auto_resume(
    harness, monkeypatch, autonomous_routes, auto_resume_calls
) -> None:
    from fastapi import HTTPException

    from backend.api.routes import autonomous as autonomous_routes_module

    async def _refuse(_request):
        raise HTTPException(status_code=400, detail="Configure Main Submitter 1.")

    monkeypatch.setattr(autonomous_routes_module, "start_autonomous_research", _refuse)
    restore = await _restore(harness, _plan(workflow={"mode": "think", "template": _autonomous_template()}))
    assert restore["items"][0]["status"] == "failed"
    assert restore["items"][0]["detail"] == "Configure Main Submitter 1."
    assert auto_resume_calls == [True]


@pytest.mark.asyncio
async def test_an_autonomous_restore_without_settings_falls_back_to_auto_resume(
    harness, auto_resume_calls
) -> None:
    restore = await _restore(harness, _plan(workflow={"mode": "autonomous", "template": None}))
    assert restore["items"][0]["status"] == "failed"
    assert auto_resume_calls == [True]


@pytest.mark.asyncio
async def test_a_failed_manual_workflow_restore_does_not_touch_auto_resume(harness, auto_resume_calls) -> None:
    await _restore(harness, _plan(workflow={"mode": "compiler", "template": None}))
    assert auto_resume_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "route_module", "function", "template"),
    [
        ("aggregator", "aggregator", "start_aggregator", {
            "user_prompt": "Q",
            "submitter_configs": [{
                "submitter_id": 1, "model_id": "x", "provider": "openrouter",
                "context_window": 100_000, "max_output_tokens": 10_000,
            }],
            "validator_model": "v",
        }),
        ("compiler", "compiler", "start_compiler", {
            "compiler_prompt": "Q", "validator_model": "v", "writer_model": "w", "high_param_model": "h",
        }),
        ("leanoj", "leanoj", "start_leanoj", {
            "user_prompt": "Q",
            "lean_template": "theorem t : True := by sorry",
            **{
                role: {"model_id": "x", "provider": "openrouter", "context_window": 100_000, "max_output_tokens": 10_000}
                for role in ("topic_generator", "topic_validator", "brainstorm_validator", "final_solver")
            },
        }),
    ],
)
async def test_restore_starts_manual_workflows_with_their_template(
    harness, monkeypatch, mode, route_module, function, template
) -> None:
    import importlib

    module = importlib.import_module(f"backend.api.routes.{route_module}")
    started = []

    async def _start(request):
        started.append(request)

    monkeypatch.setattr(module, function, _start)
    restore = await _restore(harness, _plan(workflow={"mode": mode, "template": template}))
    assert len(started) == 1
    assert restore["items"][0]["status"] == "resumed"
    assert restore["items"][0]["label"] == restart_module.MODE_LABELS[mode]


@pytest.mark.asyncio
async def test_restore_reports_a_failed_start_with_its_detail(harness, monkeypatch) -> None:
    from fastapi import HTTPException

    from backend.api.routes import aggregator

    async def _start(_request):
        raise HTTPException(status_code=409, detail="Configure the validator model.")

    monkeypatch.setattr(aggregator, "start_aggregator", _start)
    restore = await _restore(harness, _plan(workflow={
        "mode": "aggregator",
        "template": {
            "user_prompt": "Q",
            "submitter_configs": [{
                "submitter_id": 1, "model_id": "x", "provider": "openrouter",
                "context_window": 100_000, "max_output_tokens": 10_000,
            }],
            "validator_model": "v",
        },
    }))
    assert restore["items"] == [{
        "kind": "workflow", "label": "Aggregator", "status": "failed",
        "detail": "Configure the validator model.",
    }]


@pytest.mark.asyncio
async def test_restore_without_a_template_fails_visibly(harness) -> None:
    restore = await _restore(harness, _plan(workflow={"mode": "compiler", "template": None}))
    assert restore["items"][0]["status"] == "failed"
    assert "press Start" in restore["items"][0]["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owns_run", "status"),
    [(True, "resumed"), (False, "failed")],
)
async def test_restore_of_a_director_run_reports_without_starting(
    harness, director, autonomous_routes, owns_run, status
) -> None:
    director.owns_run = owns_run
    restore = await _restore(harness, _plan(workflow={"mode": "director", "template": None}))
    assert autonomous_routes["starts"] == []
    assert restore["items"][0]["status"] == status
    assert restore["items"][0]["label"] == restart_module.MODE_LABELS["director"]


@pytest.mark.asyncio
async def test_restore_respects_a_workflow_that_already_runs(harness, guard, autonomous_routes) -> None:
    guard.active_owner = "autonomous"
    restore = await _restore(harness, _plan(workflow={"mode": "think", "template": _autonomous_template()}))
    assert autonomous_routes["starts"] == []
    assert restore["items"][0]["status"] == "resumed"

    guard.active_owner = "manual_aggregator"
    harness.service._restore = {"state": "pending", "restart_id": "r-2", "items": []}
    restore = await _restore(harness, _plan(workflow={"mode": "autonomous", "template": _autonomous_template()}))
    assert restore["items"][0]["status"] == "failed"
    assert "Another workflow" in restore["items"][0]["detail"]


@pytest.fixture
def proof_routes(monkeypatch):
    from backend.api.routes import proofs

    calls: list[tuple[ProofCheckRequest, object]] = []
    active = {"session": ""}

    async def _queue(request, *, resume_progress=None):
        calls.append((request, resume_progress))

    monkeypatch.setattr(proofs, "queue_manual_proof_check", _queue)
    monkeypatch.setattr(proofs, "_active_autonomous_session_id", lambda: active["session"])
    return SimpleNamespace(calls=calls, active=active)


def _proof_run(source_id: str = "paper-1", pinned: str = "", **request_fields) -> dict:
    return {
        "request": {"source_type": "paper", "source_id": source_id, "run_mode": "loop_with_pruning", **request_fields},
        "pinned_session_id": pinned,
        "source_title": "Paper One",
        "resume_progress": {"last_completed_round": 4, "consecutive_no_discovery_rounds": 2},
    }


@pytest.mark.asyncio
async def test_restore_queues_proof_runs_with_their_progress(harness, proof_routes) -> None:
    proof_routes.active["session"] = "S1"
    restore = await _restore(harness, _plan(proof_runs=[_proof_run(pinned="S1")]))
    [(request, progress)] = proof_routes.calls
    assert request.source_id == "paper-1"
    assert request.run_mode == "loop_with_pruning"
    assert progress == {"last_completed_round": 4, "consecutive_no_discovery_rounds": 2}
    assert restore["items"] == [{
        "kind": "proof_run", "label": "Proof check of Paper One", "status": "resumed", "detail": "",
    }]


@pytest.mark.asyncio
async def test_restore_qualifies_a_source_whose_session_is_no_longer_active(harness, proof_routes) -> None:
    proof_routes.active["session"] = "S2"
    await _restore(harness, _plan(proof_runs=[
        _proof_run(pinned="S1"),
        _proof_run(source_id="S0:paper-9", pinned=""),
        _proof_run(source_id="manual_aggregator", pinned=""),
    ]))
    assert [request.source_id for request, _ in proof_routes.calls] == [
        "S1:paper-1", "S0:paper-9", "manual_aggregator",
    ]


@pytest.mark.asyncio
async def test_a_failing_proof_run_does_not_stop_the_others(harness, proof_routes) -> None:
    bad = _proof_run()
    bad["request"] = {"source_type": "nonsense", "source_id": "x"}
    restore = await _restore(harness, _plan(proof_runs=[bad, _proof_run()]))
    assert [item["status"] for item in restore["items"]] == ["failed", "resumed"]
    assert len(proof_routes.calls) == 1


@pytest.mark.asyncio
async def test_shutdown_cancels_a_pending_restore(harness) -> None:
    gate = asyncio.Event()

    async def _blocking_sleep(_delay):
        await gate.wait()

    harness.service._sleep = _blocking_sleep
    task = harness.service.schedule_restore(_plan())
    await asyncio.sleep(0)
    await harness.service.shutdown()
    assert task.cancelled() or task.done()
    assert harness.service._restore_task is None


# -- routes ----------------------------------------------------------------------


@pytest.fixture
def client(harness, monkeypatch):
    monkeypatch.setattr(system_restart, "save_and_restart", harness.service)
    monkeypatch.setattr(restart_module, "EXIT_DELAY_SECONDS", 60.0)
    app = FastAPI()
    app.include_router(system_restart.router)
    with TestClient(app) as test_client:
        yield test_client


def test_route_status(client, harness) -> None:
    response = client.get("/api/system/restart")
    assert response.status_code == 200
    payload = response.json()
    assert payload["boot_id"] == harness.service.boot_id and payload["available"] is True


def test_route_requires_confirmation(client, harness) -> None:
    assert client.post("/api/system/restart", json={}).status_code == 400
    assert client.post("/api/system/restart", json={"confirm": False}).status_code == 400
    assert client.post("/api/system/restart", json={"confirm": True, "x": 1}).status_code == 422
    assert harness.spawned == []


def test_route_reports_unavailable_as_conflict(client, harness) -> None:
    harness.service._launcher_record_reader = lambda: None
    response = client.post("/api/system/restart", json={"confirm": True})
    assert response.status_code == 409
    assert "launcher" in response.json()["detail"]


def test_route_accepts_a_confirmed_restart(client, harness) -> None:
    response = client.post("/api/system/restart", json={"confirm": True})
    assert response.status_code == 202
    payload = response.json()
    assert payload["boot_id"] == harness.service.boot_id
    assert payload["restart_id"] and payload["plan"]["nothing_running"] is True
    assert len(harness.spawned) == 1
    assert client.post("/api/system/restart", json={"confirm": True}).status_code == 409


def test_routes_are_unavailable_in_generic_mode(client, harness, monkeypatch) -> None:
    monkeypatch.setattr(system_config, "generic_mode", True)
    assert client.get("/api/system/restart").status_code == 501
    assert client.post("/api/system/restart", json={"confirm": True}).status_code == 501
    assert harness.spawned == []


# -- proof run manager -----------------------------------------------------------


async def _queue(manager: ProofRunManager, monkeypatch, run_mode: str, **kwargs):
    async def _reserve(*_args, **_kwargs):
        return None

    monkeypatch.setattr(manager_module.ProofVerificationStage, "reserve_source", _reserve)
    monkeypatch.setattr(manager_module.ProofVerificationStage, "release_source", _reserve)
    monkeypatch.setattr(manager_module.sleep_inhibitor, "acquire", lambda *_: None)
    monkeypatch.setattr(manager_module.sleep_inhibitor, "release", lambda *_: None)
    blocker = asyncio.Event()

    async def _worker(_control):
        await blocker.wait()

    response = await manager.queue(
        scope="manual",
        source_type="paper",
        source_id=kwargs.pop("source_id", "paper-1"),
        proof_store_id="manual:active",
        run_id="manual-run",
        worker=_worker,
        run_mode=run_mode,
        source_title="Paper One",
        journal_activity=False,
        **kwargs,
    )
    return response, blocker


@pytest.mark.asyncio
async def test_resume_progress_continues_a_continuous_run(monkeypatch) -> None:
    manager = ProofRunManager()
    response, blocker = await _queue(
        manager, monkeypatch, "loop_with_pruning",
        resume_progress={"last_completed_round": 5, "consecutive_no_discovery_rounds": 2},
    )
    try:
        assert response.last_completed_round == 5
        assert response.current_round == 5
        assert response.consecutive_no_discovery_rounds == 2
    finally:
        blocker.set()
        await manager._runs[response.proof_run_id].task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_mode", "progress"),
    [
        ("one_round", {"last_completed_round": 1, "consecutive_no_discovery_rounds": 1}),
        ("loop_with_pruning", {"last_completed_round": 0, "consecutive_no_discovery_rounds": -1}),
        ("loop_with_pruning", {"last_completed_round": "3"}),
        ("loop_with_pruning", None),
    ],
)
async def test_resume_progress_is_ignored_when_it_does_not_apply(monkeypatch, run_mode, progress) -> None:
    manager = ProofRunManager()
    response, blocker = await _queue(manager, monkeypatch, run_mode, resume_progress=progress)
    try:
        assert response.last_completed_round == 0
        assert response.consecutive_no_discovery_rounds == 0
    finally:
        blocker.set()
        await manager._runs[response.proof_run_id].task


@pytest.mark.asyncio
async def test_restart_requests_list_only_active_runs_that_can_be_queued_again(monkeypatch) -> None:
    manager = ProofRunManager()
    saved = {"request": {"source_type": "paper", "source_id": "paper-1"}, "pinned_session_id": "S1"}
    with_request, blocker_a = await _queue(manager, monkeypatch, "loop_with_pruning", restart_request=saved)
    without_request, blocker_b = await _queue(manager, monkeypatch, "one_round", source_id="paper-2")
    stopping, blocker_c = await _queue(
        manager, monkeypatch, "one_round", source_id="paper-3", restart_request=dict(saved)
    )
    try:
        control = manager._runs[with_request.proof_run_id]
        await manager.complete_round(control, round_number=2, valid_candidate_count=0)
        manager._runs[stopping.proof_run_id].stop_event.set()

        entries = await manager.restart_requests()
        assert entries == [{
            "request": {"source_type": "paper", "source_id": "paper-1"},
            "pinned_session_id": "S1",
            "source_title": "Paper One",
            "resume_progress": {
                "last_completed_round": 2,
                "consecutive_no_discovery_rounds": 1,
                "round_memory": [],
                "master_proof_owner": with_request.proof_run_id,
            },
        }]
    finally:
        for blocker in (blocker_a, blocker_b, blocker_c):
            blocker.set()
        for response in (with_request, without_request, stopping):
            await manager._runs[response.proof_run_id].task
    assert await manager.restart_requests() == []


@pytest.mark.asyncio
async def test_queue_manual_proof_check_saves_a_request_that_can_be_queued_again(monkeypatch) -> None:
    from backend.api.routes import proofs as proofs_route
    from backend.shared.models import ProofRoleConfigSnapshot, ProofRuntimeConfigSnapshot

    def _role(model_id: str) -> ProofRoleConfigSnapshot:
        return ProofRoleConfigSnapshot(
            provider="openrouter", model_id=model_id, context_window=200_000, max_output_tokens=40_000,
        )

    snapshot = ProofRuntimeConfigSnapshot(
        brainstorm=_role("saved/proof"), paper=_role("saved/proof"), validator=_role("saved/validator"),
    )
    captured: dict = {}

    class _Database:
        async def get_live_context_run_id(self):
            return "S1"

        async def get_proof_set_revision(self):
            return 0

    class _Source:
        scope = "autonomous"
        proof_store_id = "autonomous:S1"
        source_title = "Paper One"
        proof_database = _Database()

        async def fingerprint(self):
            return "fingerprint"

    async def _snapshot_for(_request):
        return snapshot

    async def _source_for(_request, **_kwargs):
        return _Source()

    async def _queue_run(**kwargs):
        captured.update(kwargs)
        return "queued"

    class _Lean:
        def start_workspace_bootstrap(self):
            return None

    monkeypatch.setattr(proofs_route.system_config, "lean4_enabled", True)
    monkeypatch.setattr(proofs_route, "_get_runtime_snapshot", _snapshot_for)
    monkeypatch.setattr(proofs_route, "_resolve_proof_source_adapter", _source_for)
    monkeypatch.setattr(proofs_route, "_active_autonomous_session_id", lambda: "S1")
    monkeypatch.setattr(proofs_route.proof_run_manager, "queue", _queue_run)
    monkeypatch.setattr(proofs_route, "get_lean4_client", lambda: _Lean())

    override = {
        "provider": "openrouter", "model_id": "other/prover",
        "context_window": 128_000, "max_output_tokens": 32_000,
    }
    progress = {"last_completed_round": 3, "consecutive_no_discovery_rounds": 1}
    result = await proofs_route.queue_manual_proof_check(
        ProofCheckRequest(
            source_type="paper", source_id="paper-1", run_mode="loop_with_pruning",
            proof_model_override=override,
        ),
        resume_progress=progress,
    )
    assert result == "queued"
    assert captured["resume_progress"] == progress
    saved = captured["restart_request"]
    assert saved["pinned_session_id"] == "S1"
    # The saved request round-trips, keeps the per-run override, and carries the
    # resolved (pre-override) model settings so it runs before its workflow is back.
    again = ProofCheckRequest(**json.loads(json.dumps(saved["request"])))
    assert again.source_id == "paper-1" and again.run_mode == "loop_with_pruning"
    assert again.proof_model_override is not None
    assert again.proof_runtime_config["paper"]["model_id"] == "saved/proof"


# -- starts are refused while a restart is pending --------------------------------


@pytest.mark.parametrize("route_module", ["aggregator", "compiler", "autonomous", "leanoj"])
def test_each_start_route_refuses_while_a_restart_is_pending(route_module) -> None:
    import importlib

    from backend.shared.workflow_start_guard import workflow_start_guard

    module = importlib.import_module(f"backend.api.routes.{route_module}")
    assert module._get_start_conflict() != restart_module.RESTARTING_MESSAGE
    workflow_start_guard.start_block_reason = restart_module.RESTARTING_MESSAGE
    assert module._get_start_conflict() == restart_module.RESTARTING_MESSAGE


@pytest.mark.asyncio
async def test_a_manual_proof_check_is_refused_while_a_restart_is_pending(monkeypatch) -> None:
    from fastapi import HTTPException

    from backend.api.routes import proofs as proofs_route

    async def _no_snapshot(_request):
        raise AssertionError("a pending restart must refuse before reading settings")

    monkeypatch.setattr(proofs_route.system_config, "lean4_enabled", True)
    monkeypatch.setattr(proofs_route, "_get_runtime_snapshot", _no_snapshot)
    monkeypatch.setattr(restart_module.save_and_restart, "_pending_restart_id", "r-1")
    with pytest.raises(HTTPException) as refused:
        await proofs_route.queue_manual_proof_check(
            ProofCheckRequest(source_type="paper", source_id="paper-1")
        )
    assert refused.value.status_code == 409
    assert refused.value.detail == restart_module.RESTARTING_MESSAGE


# -- boot order ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("allow", "started"), [(True, True), (False, False)])
async def test_the_proof_solver_boot_start_follows_the_restart_plan(monkeypatch, allow, started) -> None:
    from backend.api import main as main_module
    from backend.api.routes import leanoj as leanoj_routes
    from backend.shared.translation.service import translation_service

    starts: list[bool] = []

    async def _restore_latest_session(*, auto_resume: bool) -> None:
        assert auto_resume is False

    def _start_in_background() -> bool:
        starts.append(True)
        return False

    monkeypatch.setattr(main_module, "leanoj_coordinator", SimpleNamespace(
        restore_latest_session=_restore_latest_session,
        _request=object(),
        start_in_background=_start_in_background,
        is_active=False,
    ))
    monkeypatch.setattr(main_module, "workflow_start_guard", _FakeGuard())
    monkeypatch.setattr(main_module.system_config, "lean4_enabled", True)
    monkeypatch.setattr(main_module.system_config, "leanoj_auto_resume_enabled", True)
    monkeypatch.setattr(leanoj_routes, "commit_leanoj_workflow_lease", lambda: None)
    monkeypatch.setattr(leanoj_routes, "release_leanoj_workflow_lease", lambda: None)
    monkeypatch.setattr(translation_service, "note_outputs_changed", lambda _reason: None)
    await main_module._restore_leanoj_session(allow_auto_start=allow)
    assert bool(starts) is started


def test_the_restart_plan_is_read_before_the_proof_solver_restores() -> None:
    import inspect

    from backend.api import main as main_module

    source = inspect.getsource(main_module._application_lifespan)
    plan_at = source.index("save_and_restart.take_plan_at_boot()")
    leanoj_at = source.index("await _restore_leanoj_session(")
    assert plan_at < leanoj_at
    assert "allows_leanoj_boot_start(restart_plan)" in source[leanoj_at:leanoj_at + 200]


# -- round memory ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restart_requests_carry_the_round_memory(monkeypatch) -> None:
    manager = ProofRunManager()
    saved = {"request": {"source_type": "paper", "source_id": "paper-1"}, "pinned_session_id": ""}
    response, blocker = await _queue(manager, monkeypatch, "loop_with_pruning", restart_request=saved)
    try:
        manager._runs[response.proof_run_id].round_memory = ("Round 1: A verified.", "Round 2: B failed.")
        [entry] = await manager.restart_requests()
        assert entry["resume_progress"]["round_memory"] == ["Round 1: A verified.", "Round 2: B failed."]
    finally:
        blocker.set()
        await manager._runs[response.proof_run_id].task


@pytest.mark.asyncio
async def test_master_proof_owner_carries_through_save_and_restart(monkeypatch) -> None:
    manager = ProofRunManager()
    saved = {"request": {"source_type": "paper", "source_id": "paper-1"}, "pinned_session_id": ""}
    first, first_blocker = await _queue(manager, monkeypatch, "one_round", restart_request=saved)
    try:
        control = manager._runs[first.proof_run_id]
        assert control.master_proof_owner == first.proof_run_id
        assert control.replayed is False
        [entry] = await manager.restart_requests()
        assert entry["resume_progress"]["master_proof_owner"] == first.proof_run_id
    finally:
        first_blocker.set()
        await manager._runs[first.proof_run_id].task

    replay, replay_blocker = await _queue(
        manager, monkeypatch, "one_round",
        resume_progress={"last_completed_round": 0, "master_proof_owner": first.proof_run_id},
    )
    try:
        control = manager._runs[replay.proof_run_id]
        assert control.master_proof_owner == first.proof_run_id
        assert control.replayed is True
        assert first.proof_run_id in await manager.active_master_proof_owners()
        assert await manager.active_master_proof_owners(exclude_run_id=replay.proof_run_id) == set()
    finally:
        replay_blocker.set()
        await manager._runs[replay.proof_run_id].task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_mode", "memory", "expected"),
    [
        ("loop_with_pruning", ["Round 1: A.", " ", 7, "Round 2: B."], ("Round 1: A.", "Round 2: B.")),
        ("loop_with_pruning", "not a list", ()),
        ("one_round", ["Round 1: A."], ()),
    ],
)
async def test_queue_seeds_round_memory_only_for_continuous_runs(monkeypatch, run_mode, memory, expected) -> None:
    manager = ProofRunManager()
    response, blocker = await _queue(
        manager, monkeypatch, run_mode,
        resume_progress={"last_completed_round": 2, "round_memory": memory},
    )
    try:
        assert manager._runs[response.proof_run_id].round_memory == expected
    finally:
        blocker.set()
        await manager._runs[response.proof_run_id].task


@pytest.mark.asyncio
async def test_a_manual_proof_check_hands_its_round_memory_to_the_driver_and_keeps_it(monkeypatch) -> None:
    from backend.api.routes import proofs as proofs_route
    from backend.autonomous.core.proof_run_manager import ProofRunControl
    from backend.shared.models import (
        ProofRoleConfigSnapshot,
        ProofRunSnapshot,
        ProofRuntimeConfigSnapshot,
    )

    def _role(model_id: str) -> ProofRoleConfigSnapshot:
        return ProofRoleConfigSnapshot(
            provider="openrouter", model_id=model_id, context_window=100_000, max_output_tokens=10_000,
        )

    runtime = ProofRuntimeConfigSnapshot(brainstorm=_role("p"), paper=_role("p"), validator=_role("v"))

    class _Database:
        async def get_live_context_run_id(self):
            return "run-1"

        async def get_proof_set_revision(self):
            return 0

    class _Source:
        scope = "manual"
        proof_store_id = "manual:active"
        source_title = "Paper One"
        source_id = "paper-1"
        canonical_user_prompt = "Q"
        isolated_proof_context = False
        proof_database = _Database()

        async def fingerprint(self):
            return "fingerprint"

    async def _source_for(_request, **_kwargs):
        return _Source()

    class _Pruning:
        def __init__(self, **_kwargs):
            pass

        async def restore(self):
            return None

    captured: dict = {}

    class _Driver:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def run(self):
            captured["round_memory_observer"](("Round 3: kept.", "Round 4: new."))
            return "stopped"

    async def _stop_all(**_kwargs):
        return None

    monkeypatch.setattr(proofs_route, "_resolve_proof_source_adapter", _source_for)
    monkeypatch.setattr(proofs_route, "_configure_manual_roles", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(proofs_route, "ProofPruningCoordinator", _Pruning)
    monkeypatch.setattr(proofs_route, "ProofRoundDriver", _Driver)
    monkeypatch.setattr(proofs_route.assistant_proof_search_coordinator, "stop_all", _stop_all)

    control = ProofRunControl(
        snapshot=ProofRunSnapshot(
            proof_run_id="run-a", run_mode="loop_with_pruning", scope="manual",
            source_type="paper", source_id="paper-1", proof_store_id="manual:active",
            run_id="run-1", lifecycle_generation=1, status="running", last_completed_round=3,
        ),
        activity_journal_enabled=False,
        round_memory=("Round 3: kept.",),
    )
    await proofs_route._run_manual_proof_check(
        ProofCheckRequest(source_type="paper", source_id="paper-1", run_mode="loop_with_pruning"),
        control,
        runtime,
    )
    assert captured["initial_round_memory"] == ("Round 3: kept.",)
    assert captured["initial_round_index"] == 4
    assert control.round_memory == ("Round 3: kept.", "Round 4: new.")
