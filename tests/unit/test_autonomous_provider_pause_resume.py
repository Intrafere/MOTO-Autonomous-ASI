"""A provider pause in the research loop continues the saved work.

A retryable provider failure that reaches the Autonomous research loop is waited
out, and the loop then continues from the saved checkpoint, the same way Start
does after Stop. It must not start a new topic cycle, which used to leave a
just-selected topic with no brainstorm and could write a paper without the
write-another-or-move-on decision. Each topic also starts its own counters, so
one topic's rejections never make a new brainstorm look like a resume.
"""
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import pytest

from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator
from backend.shared.api_client_manager import RetryableProviderError

coordinator_module = importlib.import_module("backend.autonomous.core.autonomous_coordinator")


def _provider_pause(role_id: str) -> RetryableProviderError:
    return RetryableProviderError(
        provider="openrouter",
        provider_label="OpenRouter",
        role_id=role_id,
        model="test/model:free",
        reason="transient_provider_error",
        message="content safety screening is temporarily unavailable",
    )


class _FakeResearchMetadata:
    def __init__(self):
        self.workflow_states = []

    async def get_workflow_state(self):
        return dict(self.workflow_states[-1]) if self.workflow_states else {}

    async def save_workflow_state(self, state):
        self.workflow_states.append(dict(state))

    def has_interrupted_workflow(self):
        if not self.workflow_states:
            return False
        state = self.workflow_states[-1]
        return bool(state.get("current_tier")) and bool(
            state.get("current_topic_id") or state.get("papers_completed_count", 0) > 0
        )

    @property
    def saved_phases(self):
        return [state.get("paper_phase") for state in self.workflow_states]

    def __getattr__(self, name):
        return AsyncMock(return_value=None)


class _FakeBrainstormMemory:
    def __init__(self, db_path):
        self.db_path = db_path
        self.papers_generated = []

    async def get_metadata(self, topic_id):
        return SimpleNamespace(
            topic_id=topic_id,
            topic_prompt="Topic prompt",
            status="in_progress",
            submission_count=0,
            papers_generated=list(self.papers_generated),
        )

    def get_database_path(self, _topic_id):
        return str(self.db_path)


class _LoopTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = Path(tmp.name) / "brainstorm_topic.txt"
        db_path.write_text("submission", encoding="utf-8")
        self.metadata = _FakeResearchMetadata()
        self.brainstorms = _FakeBrainstormMemory(db_path)
        self._patch("research_metadata", self.metadata)
        self._patch("brainstorm_memory", self.brainstorms)
        wait = mock.patch.object(
            coordinator_module.api_client_manager,
            "wait_for_retryable_provider_error",
            AsyncMock(return_value=None),
        )
        self.provider_wait = wait.start()
        self.addCleanup(wait.stop)

    def _patch(self, name, value):
        patcher = mock.patch.object(coordinator_module, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _coordinator(self) -> AutonomousCoordinator:
        coordinator = AutonomousCoordinator()
        coordinator._running = True
        coordinator._allow_research_papers = True
        coordinator._allow_mathematical_proofs = False
        coordinator._proof_framing_gate_pending = False
        coordinator._broadcast = AsyncMock()
        coordinator._recover_brainstorm_acceptance_count = AsyncMock(return_value=0)
        coordinator._should_trigger_tier3 = AsyncMock(return_value=False)
        coordinator._check_paper_redundancy = AsyncMock()

        async def explore():
            await coordinator._enter_topic_exploration_boundary()
            return "1. candidate question"

        async def select_topic(_candidates):
            coordinator._current_topic_id = "topic_002"
            return "topic_002"

        coordinator._topic_exploration_phase = AsyncMock(side_effect=explore)
        coordinator._topic_selection_loop = AsyncMock(side_effect=select_topic)
        return coordinator


class ProviderPauseResumeTests(_LoopTestCase):
    async def test_pause_during_reference_selection_keeps_the_selected_topic(self):
        coordinator = self._coordinator()
        coordinator._pre_brainstorm_reference_selection = AsyncMock(
            side_effect=[_provider_pause("autonomous_reference_selector"), ["paper_001"]]
        )
        brainstormed = []

        async def brainstorm():
            brainstormed.append(
                (coordinator._current_topic_id, list(coordinator._current_reference_papers))
            )
            coordinator._stop_event.set()
            return False

        coordinator._brainstorm_aggregation_loop = AsyncMock(side_effect=brainstorm)

        await coordinator._run_research_loop(None)

        self.provider_wait.assert_awaited_once()
        coordinator._topic_exploration_phase.assert_awaited_once()
        coordinator._topic_selection_loop.assert_awaited_once()
        self.assertEqual(coordinator._pre_brainstorm_reference_selection.await_count, 2)
        self.assertEqual(brainstormed, [("topic_002", ["paper_001"])])
        self.assertIn("reference_selection", self.metadata.saved_phases)

    @pytest.mark.asserts_law("state.completed_brainstorm_no_replay_handoff")
    async def test_pause_during_continuation_decision_does_not_write_another_paper(self):
        coordinator = self._coordinator()
        coordinator._pre_brainstorm_reference_selection = AsyncMock(return_value=[])
        coordinator._brainstorm_aggregation_loop = AsyncMock(return_value=True)

        async def compile_paper(**_kwargs):
            coordinator._last_completed_paper_id = "paper_002"
            self.brainstorms.papers_generated.append("paper_002")
            return True

        coordinator._paper_compilation_workflow = AsyncMock(side_effect=compile_paper)

        async def decide():
            if coordinator._brainstorm_continuation_decision.await_count == 1:
                raise _provider_pause("autonomous_topic_validator")
            coordinator._stop_event.set()
            return "move_on"

        coordinator._brainstorm_continuation_decision = AsyncMock(side_effect=decide)

        await coordinator._run_research_loop(None)

        self.provider_wait.assert_awaited_once()
        coordinator._paper_compilation_workflow.assert_awaited_once()
        self.assertEqual(coordinator._brainstorm_continuation_decision.await_count, 2)
        coordinator._topic_exploration_phase.assert_awaited_once()
        self.assertIn("brainstorm_continuation", self.metadata.saved_phases)


class TopicCounterTests(_LoopTestCase):
    def _stale_coordinator(self) -> AutonomousCoordinator:
        coordinator = AutonomousCoordinator()
        # Left over from a previous topic that reached its hard limit.
        coordinator._acceptance_count = 30
        coordinator._rejection_count = 27
        coordinator._cleanup_removals = 1
        coordinator._consecutive_rejections = 4
        coordinator._exhaustion_signals = 1
        coordinator._last_completion_review_at = 20
        coordinator._brainstorm_hard_limit_triggered = True
        return coordinator

    def _assert_reset(self, coordinator, *, acceptances, review_at):
        self.assertEqual(coordinator._acceptance_count, acceptances)
        self.assertEqual(coordinator._rejection_count, 0)
        self.assertEqual(coordinator._cleanup_removals, 0)
        self.assertEqual(coordinator._consecutive_rejections, 0)
        self.assertEqual(coordinator._exhaustion_signals, 0)
        self.assertEqual(coordinator._last_completion_review_at, review_at)
        self.assertFalse(coordinator._brainstorm_hard_limit_triggered)

    async def test_new_topic_starts_with_fresh_counters(self):
        self.metadata.generate_topic_id = AsyncMock(return_value="topic_003")
        self.brainstorms.create_brainstorm = AsyncMock(
            return_value=SimpleNamespace(topic_id="topic_003")
        )
        coordinator = self._stale_coordinator()

        topic_id = await coordinator._execute_topic_selection(
            SimpleNamespace(action="new_topic", topic_prompt="Next topic", topic_id=None)
        )

        self.assertEqual(topic_id, "topic_003")
        self._assert_reset(coordinator, acceptances=0, review_at=0)

    async def test_continued_topic_keeps_acceptances_and_review_cadence(self):
        coordinator = self._stale_coordinator()
        self.brainstorms.get_metadata = AsyncMock(return_value=SimpleNamespace(
            topic_id="topic_001", status="in_progress", submission_count=14,
            papers_generated=[],
        ))

        topic_id = await coordinator._execute_topic_selection(
            SimpleNamespace(action="continue_existing", topic_prompt="", topic_id="topic_001")
        )

        self.assertEqual(topic_id, "topic_001")
        self._assert_reset(coordinator, acceptances=14, review_at=10)


class CheckpointNormalizationTests(unittest.TestCase):
    def test_topic_checkpoints_without_a_topic_restart_topic_exploration(self):
        coordinator = AutonomousCoordinator()
        for tier, phase in (
            ("tier1_aggregation", "reference_selection"),
            ("tier2_paper_writing", "brainstorm_continuation"),
        ):
            with self.subTest(phase=phase):
                normalized = coordinator._normalize_workflow_state_fields({
                    "current_tier": tier,
                    "current_topic_id": None,
                    "paper_phase": phase,
                })
                self.assertEqual(normalized["current_tier"], "tier1_aggregation")
                self.assertEqual(normalized["paper_phase"], "topic_exploration")

    def test_topic_checkpoints_with_a_topic_are_kept(self):
        coordinator = AutonomousCoordinator()
        for tier, phase in (
            ("tier1_aggregation", "reference_selection"),
            ("tier2_paper_writing", "brainstorm_continuation"),
        ):
            with self.subTest(phase=phase):
                normalized = coordinator._normalize_workflow_state_fields({
                    "current_tier": tier,
                    "current_topic_id": "topic_002",
                    "paper_phase": phase,
                })
                self.assertEqual(normalized["current_tier"], tier)
                self.assertEqual(normalized["paper_phase"], phase)


if __name__ == "__main__":
    unittest.main()
