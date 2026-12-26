"""A forced skip-incomplete Tier 3 run is the tracked main task: Stop can end it,
and the coordinator reports itself active while it runs."""
from __future__ import annotations

import asyncio
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator
from backend.shared.openrouter_client import FreeModelExhaustedError

module = import_module("backend.autonomous.core.autonomous_coordinator")


@pytest.mark.asyncio
async def test_forced_tier3_is_tracked_and_stoppable():
    coordinator = AutonomousCoordinator()
    coordinator._running = True
    coordinator._state.is_running = True
    coordinator._state.current_tier = "tier1_aggregation"
    coordinator._brainstorm_aggregator = None
    coordinator._paper_compiler = None
    coordinator._broadcast = AsyncMock()
    coordinator._broadcast_stopped_once = AsyncMock()
    coordinator._save_workflow_state = AsyncMock()
    coordinator._stop_active_child_aggregators = AsyncMock()
    tier3_started = asyncio.Event()
    tier3_cancelled = asyncio.Event()

    async def blocking_tier3() -> bool:
        tier3_started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            tier3_cancelled.set()
            raise
        return True

    coordinator._tier3_final_answer_workflow = blocking_tier3  # type: ignore[method-assign]

    with patch.object(module.paper_library, "get_all_papers", AsyncMock(return_value=[{"paper_id": "p1"}])), \
         patch.object(module.api_client_manager, "set_autonomous_logger_callback"), \
         patch.object(module.token_tracker, "stop_timer"):
        force = asyncio.create_task(coordinator.force_tier3_final_answer(mode="skip_incomplete"))
        await asyncio.wait_for(tier3_started.wait(), timeout=5)

        assert coordinator.is_active
        assert coordinator._main_task is not None and not coordinator._main_task.done()

        await coordinator.stop()
        result = await asyncio.wait_for(force, timeout=5)

    assert tier3_cancelled.is_set()
    assert result["success"] is False
    assert result["result"] == "stopped"
    assert not coordinator.is_active
    assert coordinator._ownership_handoff_active is False


def _free_models_cooling_down() -> FreeModelExhaustedError:
    return FreeModelExhaustedError("All free model options exhausted for role 'autonomous_certainty_assessor'.")


@pytest.mark.asyncio
async def test_provider_interruption_hands_forced_tier3_to_the_research_loop():
    coordinator = AutonomousCoordinator()
    coordinator._running = True
    coordinator._state.is_running = True
    coordinator._state.current_tier = "tier1_aggregation"
    coordinator._brainstorm_aggregator = None
    coordinator._paper_compiler = None
    coordinator._broadcast = AsyncMock()
    coordinator._save_workflow_state = AsyncMock()
    coordinator._stop_active_child_aggregators = AsyncMock()
    resume_point = {"current_tier": "tier3_final_answer"}
    coordinator._get_resume_point = AsyncMock(return_value=resume_point)
    coordinator._tier3_final_answer_workflow = AsyncMock(side_effect=_free_models_cooling_down())
    resumed_with = []

    async def resume_loop(resume_state=None):
        resumed_with.append(resume_state)

    coordinator._resume_research_loop_after_tier3 = resume_loop  # type: ignore[method-assign]

    with patch.object(module.paper_library, "get_all_papers", AsyncMock(return_value=[{"paper_id": "p1"}])):
        result = await asyncio.wait_for(
            coordinator.force_tier3_final_answer(mode="skip_incomplete"), timeout=5
        )
        await asyncio.sleep(0)

    assert result["success"] is True
    assert result["result"] == "initiated"
    assert resumed_with == [resume_point]
    # The loop resumes this Tier 3 even when automatic Tier 3 is off.
    assert coordinator._tier3_forced is True
    assert coordinator._ownership_handoff_active is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, propagates",
    [
        (_free_models_cooling_down(), True),
        (KeyError("bug"), False),
    ],
)
async def test_tier3_keeps_its_state_only_for_provider_failures(error, propagates):
    coordinator = AutonomousCoordinator()
    coordinator._broadcast = AsyncMock()
    coordinator._save_workflow_state = AsyncMock()
    coordinator._certainty_assessor = SimpleNamespace(assess_certainty=AsyncMock(side_effect=error))
    set_active = AsyncMock()

    with patch.object(module, "final_answer_memory", _FinalAnswerMemory(set_active)), \
         patch.object(module.paper_library, "count_papers", AsyncMock(return_value={"active": 5})), \
         patch.object(module.autonomous_rag_manager, "get_all_papers_summary", AsyncMock(return_value=[{}])), \
         patch.object(module.api_client_manager, "set_model_tracking_callback"), \
         patch.object(module.api_client_manager, "set_autonomous_phase"):
        if propagates:
            with pytest.raises(FreeModelExhaustedError):
                await coordinator._tier3_final_answer_workflow()
        else:
            assert await coordinator._tier3_final_answer_workflow() is False

    ended = [call.args[0] for call in set_active.await_args_list] == [True, False]
    assert ended is not propagates
    assert coordinator._tier3_active is False


class _FinalAnswerMemory:
    def __init__(self, set_active):
        self.set_active = set_active

    def __getattr__(self, _name):
        return AsyncMock()


@pytest.mark.asyncio
async def test_unfinished_tier3_stays_resumable_when_the_run_is_stopping():
    coordinator = AutonomousCoordinator()
    set_active = AsyncMock()
    with patch.object(module.final_answer_memory, "set_active", set_active):
        coordinator._stop_event.set()
        await coordinator._deactivate_unfinished_tier3()
        set_active.assert_not_awaited()
        coordinator._stop_event.clear()
        await coordinator._deactivate_unfinished_tier3()
        set_active.assert_awaited_once_with(False)


@pytest.mark.asyncio
async def test_child_repair_stop_ends_the_forced_run_and_keeps_its_reason():
    coordinator = AutonomousCoordinator()
    coordinator._running = True
    coordinator._state.is_running = True
    coordinator._state.current_tier = "tier1_aggregation"
    coordinator._brainstorm_aggregator = None
    coordinator._paper_compiler = None
    coordinator._broadcast = AsyncMock()
    coordinator._broadcast_stopped_once = AsyncMock()
    coordinator._save_workflow_state = AsyncMock()
    coordinator._stop_active_child_aggregators = AsyncMock()
    coordinator._resume_research_loop_after_tier3 = AsyncMock()

    # The interrupted research loop already announced its own stop.
    coordinator._stop_broadcast_sent = True

    async def child_needs_repair() -> bool:
        assert coordinator._stop_broadcast_sent is False
        coordinator._terminal_event = "repair reason"
        coordinator._stop_event.set()
        return False

    coordinator._tier3_final_answer_workflow = child_needs_repair  # type: ignore[method-assign]

    with patch.object(module.paper_library, "get_all_papers", AsyncMock(return_value=[{"paper_id": "p1"}])), \
         patch.object(module.token_tracker, "stop_timer"):
        result = await asyncio.wait_for(
            coordinator.force_tier3_final_answer(mode="skip_incomplete"), timeout=5
        )

    assert result["result"] == "stopped"
    coordinator._resume_research_loop_after_tier3.assert_not_awaited()
    coordinator._broadcast_stopped_once.assert_awaited_once()
    assert coordinator._terminal_event == "repair reason"
    assert coordinator._tier3_forced is True
    assert not coordinator.is_active


@pytest.mark.parametrize("phase", ["topic_exploration", "reference_selection", "brainstorm_continuation"])
def test_interrupted_research_phase_never_replaces_the_tier3_checkpoint(phase):
    state = AutonomousCoordinator()._normalize_workflow_state_fields(
        {"current_tier": "tier3_final_answer", "paper_phase": phase, "current_topic_id": None}
    )

    assert state["current_tier"] == "tier3_final_answer"
    assert state["paper_phase"] is None


@pytest.mark.asyncio
async def test_completed_tier3_is_recorded_and_no_longer_forced():
    coordinator = AutonomousCoordinator()
    coordinator._tier3_forced = True
    coordinator._save_workflow_state = AsyncMock()
    set_status = AsyncMock()

    with patch.object(module.final_answer_memory, "set_status", set_status):
        await coordinator._record_tier3_completion()

    set_status.assert_awaited_once_with("complete")
    assert coordinator._tier3_forced is False
    coordinator._save_workflow_state.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, saved_phase", [("complete", None), ("phase3a_short_form", "phase3a_short_form")]
)
async def test_finished_tier3_does_not_claim_a_later_paper_checkpoint(status, saved_phase):
    coordinator = AutonomousCoordinator()
    save = AsyncMock()
    tier3 = SimpleNamespace(is_active=True, status=status)

    with patch.object(module.final_answer_memory, "get_state", return_value=tier3), \
         patch.object(module.research_metadata, "save_workflow_state", save):
        await coordinator._save_workflow_state(tier="tier2_paper_writing", phase="body")

    assert save.await_args.args[0]["tier3_phase"] == saved_phase
