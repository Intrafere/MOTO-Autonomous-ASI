"""Resuming an in-progress Tier 2 paper that is not yet in the paper library.

An in-progress paper is written to the paper library only when it completes, so
after Stop/Start its id, title, and phase live in workflow state and its outline
and body live in compiler memory. Resume must continue that paper instead of
treating its id as stale, while a genuinely stale id is still dropped.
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

coordinator_module = importlib.import_module("backend.autonomous.core.autonomous_coordinator")


class _FakeResearchMetadata:
    def __init__(self, workflow_state=None, paper_entries=None, stats=None):
        self.workflow_states = [dict(workflow_state)] if workflow_state else []
        self.paper_entries = dict(paper_entries or {})
        self.stats = dict(stats or {})

    async def begin_lifecycle(self, _run_id):
        return 1

    async def get_workflow_state(self):
        return dict(self.workflow_states[-1]) if self.workflow_states else {}

    async def save_workflow_state(self, state):
        self.workflow_states.append(dict(state))

    def has_interrupted_workflow(self):
        return False

    async def get_paper_entry(self, paper_id):
        return self.paper_entries.get(paper_id)

    async def get_stats(self):
        return dict(self.stats)

    def __getattr__(self, name):
        # Remaining bookkeeping calls made by start() and its cleanup.
        return AsyncMock(return_value=None)


class _FakeBrainstormMemory:
    def __init__(self, db_path, papers_generated=None):
        self.db_path = db_path
        self.papers_generated = list(papers_generated or [])

    async def get_metadata(self, topic_id):
        return SimpleNamespace(
            topic_id=topic_id,
            topic_prompt="Topic prompt",
            status="in_progress",
            papers_generated=list(self.papers_generated),
        )

    def get_database_path(self, _topic_id):
        return str(self.db_path)


class _FakeTextMemory:
    def __init__(self, text=""):
        self.text = text

    async def get_paper(self):
        return self.text

    async def get_outline(self):
        return self.text


class _ResumeTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)

    def _patch(self, name, value):
        patcher = mock.patch.object(coordinator_module, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _install(self, tmp_path, *, workflow_state=None, paper_entries=None, stats=None,
                 papers_generated=None, paper_text="", outline_text=""):
        db_path = tmp_path / "brainstorm_topic_001.txt"
        db_path.write_text("submission", encoding="utf-8")
        self.metadata = _FakeResearchMetadata(workflow_state, paper_entries, stats)
        self._patch("research_metadata", self.metadata)
        self._patch("brainstorm_memory", _FakeBrainstormMemory(db_path, papers_generated))
        self._patch("paper_library", SimpleNamespace(get_metadata=AsyncMock(return_value=None)))
        self._patch("compiler_paper_memory", _FakeTextMemory(paper_text))
        self._patch("outline_memory", _FakeTextMemory(outline_text))


def _workflow_state(**overrides):
    state = {
        "is_running": False,
        "current_tier": "tier2_paper_writing",
        "current_topic_id": "topic_001",
        "current_paper_id": "paper_001",
        "current_paper_title": "Saved In-Progress Title",
        "paper_phase": "body",
        "reference_paper_ids": [],
    }
    state.update(overrides)
    return state


class Tier2ResumeTests(_ResumeTestCase):
    def _coordinator(self, resume_state):
        coordinator = AutonomousCoordinator()
        coordinator._allow_research_papers = True
        coordinator._allow_mathematical_proofs = False
        coordinator._current_paper_title = resume_state.get("current_paper_title")
        coordinator._resume_paper_phase = resume_state.get("paper_phase")
        coordinator._get_resume_point = AsyncMock(return_value=dict(resume_state))
        coordinator.refresh_workflow_predictions = AsyncMock()
        coordinator._broadcast_stopped_once = AsyncMock()
        coordinator._recover_brainstorm_acceptance_count = AsyncMock(return_value=3)
        coordinator._current_brainstorm_available_for_paper = AsyncMock(return_value=True)
        coordinator._preserve_failed_paper_state = AsyncMock()

        async def stop_compile(**kwargs):
            coordinator._stop_event.set()
            return None

        async def stop_selection():
            coordinator._stop_event.set()
            return []

        coordinator._compile_paper = AsyncMock(side_effect=stop_compile)
        coordinator._reference_selection_workflow = AsyncMock(side_effect=stop_selection)
        coordinator._paper_title_exploration_phase = AsyncMock(return_value="")
        return coordinator

    async def test_unregistered_in_progress_paper_resumes_with_saved_title(self):
        self._install(
            self.tmp_path,
            paper_text="II. Body Section\nSeven thousand words.",
            outline_text="Outline",
        )
        state = _workflow_state()
        coordinator = self._coordinator(state)

        await coordinator.start()

        coordinator._reference_selection_workflow.assert_not_awaited()
        coordinator._paper_title_exploration_phase.assert_not_awaited()
        coordinator._compile_paper.assert_awaited_once()
        kwargs = coordinator._compile_paper.await_args.kwargs
        self.assertEqual(kwargs["paper_id"], "paper_001")
        self.assertEqual(kwargs["paper_title"], "Saved In-Progress Title")
        # is_resume=True keeps compiler memory: clear_paper runs only on fresh starts.
        self.assertTrue(kwargs["is_resume"])
        self.assertEqual(kwargs["resume_phase"], "body")

    async def test_unregistered_paper_saved_at_outline_phase_resumes_in_body(self):
        self._install(self.tmp_path, outline_text="Outline")
        coordinator = self._coordinator(_workflow_state(paper_phase="outline"))

        await coordinator.start()

        kwargs = coordinator._compile_paper.await_args.kwargs
        self.assertTrue(kwargs["is_resume"])
        self.assertEqual(kwargs["resume_phase"], "body")

    async def test_stale_paper_id_without_title_or_content_is_dropped(self):
        self._install(self.tmp_path)
        coordinator = self._coordinator(_workflow_state(current_paper_title=None))

        await coordinator.start()

        coordinator._compile_paper.assert_not_awaited()
        coordinator._reference_selection_workflow.assert_awaited_once()
        self.assertIsNone(coordinator._current_paper_id)

    async def test_registered_paper_id_without_library_metadata_is_dropped(self):
        self._install(
            self.tmp_path,
            paper_entries={"paper_001": {"paper_id": "paper_001", "status": "pruned"}},
            paper_text="II. Body\nOld content.",
        )
        coordinator = self._coordinator(_workflow_state())

        await coordinator.start()

        coordinator._compile_paper.assert_not_awaited()
        coordinator._reference_selection_workflow.assert_awaited_once()

    @pytest.mark.asserts_law("state.completed_brainstorm_no_replay_handoff")
    async def test_paper_already_generated_by_topic_is_dropped(self):
        self._install(self.tmp_path, papers_generated=["paper_001"], paper_text="II. Body\nx")
        coordinator = self._coordinator(_workflow_state())

        await coordinator.start()

        coordinator._compile_paper.assert_not_awaited()
        coordinator._reference_selection_workflow.assert_awaited_once()


class ResumeHelperTests(_ResumeTestCase):
    async def test_paper_id_saved_before_paper_writing_is_not_resumed(self):
        self._install(self.tmp_path, paper_text="II. Body\nprevious paper")
        coordinator = AutonomousCoordinator()

        for phase in ("brainstorm_proof_verification", "pre_paper_compilation", "paper_title_exploration"):
            with self.subTest(phase=phase):
                self.assertFalse(await coordinator._unregistered_paper_is_resumable(
                    "paper_001", "topic_001", "Saved In-Progress Title", phase,
                ))
        self.assertTrue(await coordinator._unregistered_paper_is_resumable(
            "paper_001", "topic_001", "Saved In-Progress Title", "outline",
        ))

    async def test_saved_later_section_phase_with_empty_compiler_paper_resumes_in_body(self):
        self._install(self.tmp_path, outline_text="")
        coordinator = AutonomousCoordinator()

        self.assertEqual(await coordinator._unregistered_paper_section_phase("abstract"), "body")

    async def test_saved_section_phase_is_kept_while_compiler_paper_exists(self):
        self._install(self.tmp_path, paper_text="II. Body\ncontent")
        coordinator = AutonomousCoordinator()

        self.assertEqual(await coordinator._unregistered_paper_section_phase("conclusion"), "conclusion")


class RecoverResumePointTests(_ResumeTestCase):
    def _coordinator(self):
        coordinator = AutonomousCoordinator()
        coordinator._recover_brainstorm_acceptance_count = AsyncMock(return_value=3)
        return coordinator

    async def test_stale_stats_paper_id_without_saved_title_is_dropped(self):
        self._install(
            self.tmp_path,
            workflow_state={"current_tier": None},
            stats={"current_brainstorm_id": "topic_001", "current_paper_id": "paper_001"},
            paper_text="II. Body\ncontent",
        )

        recovered = await self._coordinator()._recover_resume_point_from_current_metadata()

        self.assertEqual(recovered["current_tier"], "tier1_aggregation")
        self.assertIsNone(recovered["current_paper_id"])


if __name__ == "__main__":
    unittest.main()
