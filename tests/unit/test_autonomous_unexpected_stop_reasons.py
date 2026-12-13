"""Unexpected errors that end an Autonomous run get a named, resumable terminal reason."""

from __future__ import annotations

import importlib

coordinator_module = importlib.import_module("backend.autonomous.core.autonomous_coordinator")
AutonomousCoordinator = coordinator_module.AutonomousCoordinator


def _coordinator() -> AutonomousCoordinator:
    coordinator = AutonomousCoordinator()
    coordinator._run_id = "run-unexpected"
    coordinator._lifecycle_generation = 3
    return coordinator


def test_internal_error_names_only_the_exception_type():
    coordinator = _coordinator()

    coordinator._mark_internal_error_stop(OSError("C:/secret/path/data.json is locked"))

    event = coordinator._terminal_event
    assert event is not None
    assert event.reason == coordinator_module.INTERNAL_ERROR_STOP_REASON
    assert event.recoverable is True
    assert event.fatal is False
    assert event.error_detail == "OSError"
    assert "secret" not in event.message
    assert "OSError" in event.message


def test_internal_error_keeps_an_earlier_named_cause():
    coordinator = _coordinator()
    coordinator._mark_terminal_stop(reason="context_overflow", message="Overflow.")

    coordinator._mark_internal_error_stop(RuntimeError("later"))

    assert coordinator._terminal_event.reason == "context_overflow"


def test_proof_stage_error_stops_and_names_the_cause():
    coordinator = _coordinator()

    coordinator._stop_for_proof_stage_error("the proof check ran into an error")

    assert coordinator._stop_event.is_set()
    event = coordinator._terminal_event
    assert event.reason == coordinator_module.PROOF_STAGE_ERROR_STOP_REASON
    assert event.recoverable is True
    assert "the proof check ran into an error" in event.message
