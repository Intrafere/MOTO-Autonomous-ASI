"""Context overflow and internal errors in Autonomous validators are never rejections.

A prompt that cannot fit its role's input budget follows the workflow's
context-overflow stop. It must never become a semantic rejection, a failed
self-validation written to durable completion feedback, or a Tier 3 rejection
that uses up one of the fixed tries.
"""
import importlib
import json
import unittest
from unittest import mock
from unittest.mock import AsyncMock

# The coordinator imports the agents in dependency order.
import backend.autonomous.core.autonomous_coordinator  # noqa: F401
from backend.autonomous.agents.completion_reviewer import CompletionReviewerAgent
from backend.autonomous.agents.final_answer.answer_format_selector import AnswerFormatSelector
from backend.autonomous.agents.final_answer.certainty_assessor import CertaintyAssessor
from backend.autonomous.agents.final_answer.volume_organizer import (
    VolumeOrganizer,
    _parse_organization,
)
from backend.autonomous.agents.topic_validator import TopicValidatorAgent
from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator
from backend.autonomous.memory.research_metadata import research_metadata
from backend.shared.api_client_manager import api_client_manager
from backend.shared.context_overflow import CONTEXT_OVERFLOW_STOP_REASON
from backend.shared.models import (
    AnswerFormatSelection,
    CertaintyAssessment,
    CompletionReviewResult,
    ModelConfig,
    TopicSelectionSubmission,
)
from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity

completion_module = importlib.import_module("backend.autonomous.agents.completion_reviewer")
certainty_module = importlib.import_module(
    "backend.autonomous.agents.final_answer.certainty_assessor"
)
format_module = importlib.import_module(
    "backend.autonomous.agents.final_answer.answer_format_selector"
)
volume_module = importlib.import_module("backend.autonomous.agents.final_answer.volume_organizer")

# 600-token windows with a 50-token output leave a few dozen input tokens, so
# every real prompt overflows.
TINY = {"context_window": 600, "max_output_tokens": 50}
LARGE_PROMPT = "word " * 4000


def _role(model: str) -> ModelConfig:
    return ModelConfig(
        model_id=model, provider="openrouter", context_window=600, max_output_tokens=50
    )


def _assessment() -> CertaintyAssessment:
    return CertaintyAssessment(
        certainty_level="partial_answer", known_certainties_summary="S", reasoning="R"
    )


def _volume() -> dict:
    return {
        "volume_title": "Volume",
        "outline_complete": True,
        "reasoning": "R",
        "chapters": [
            {"chapter_type": "introduction", "paper_id": None, "title": "Intro",
             "order": 1, "description": "D"},
            {"chapter_type": "existing_paper", "paper_id": "p1", "title": "Body",
             "order": 2, "description": "D"},
            {"chapter_type": "conclusion", "paper_id": None, "title": "End",
             "order": 3, "description": "D"},
        ],
    }


class _AgentTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.completion = AsyncMock(
            return_value={"choices": [{"message": {"content": json.dumps(
                {"decision": "accept", "reasoning": "fine"}
            )}}]}
        )
        patches = [
            mock.patch.object(api_client_manager, "generate_completion", new=self.completion),
            mock.patch.object(
                api_client_manager, "prewarm_assistant_memory_context", new=AsyncMock()
            ),
            mock.patch.object(
                api_client_manager, "get_role_config", new=lambda role: _role(f"{role}-model")
            ),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)


class TopicValidatorOverflowTests(_AgentTestCase):
    def _submission(self):
        return TopicSelectionSubmission(action="new_topic", topic_prompt="Q", reasoning="R")

    async def test_oversized_override_prompt_raises_typed_overflow(self):
        validator = TopicValidatorAgent("gemma", **TINY)
        with self.assertRaises(ProviderContextLengthError) as ctx:
            await validator.validate(
                submission=self._submission(),
                user_research_prompt="prompt",
                brainstorms_summary=[],
                papers_summary=[],
                override_prompt=LARGE_PROMPT,
            )
        self.assertEqual(ctx.exception.route.role_id, "autonomous_topic_validator")
        self.assertEqual(ctx.exception.route.provider, "openrouter")
        self.assertGreater(ctx.exception.required_tokens, 50)
        self.completion.assert_not_awaited()

    async def test_prompt_still_too_large_after_truncation_raises_typed_overflow(self):
        validator = TopicValidatorAgent("gemma", **TINY)
        with self.assertRaises(ProviderContextLengthError):
            await validator.validate(
                submission=self._submission(),
                user_research_prompt=LARGE_PROMPT,
                brainstorms_summary=[],
                papers_summary=[{"title": "T", "abstract": "A" * 2000}],
            )
        self.completion.assert_not_awaited()

    async def test_internal_error_propagates_instead_of_rejecting(self):
        self.completion.side_effect = RuntimeError("internal bug")
        validator = TopicValidatorAgent("gemma", context_window=32000, max_output_tokens=1000)
        with self.assertRaises(RuntimeError):
            await validator.validate(
                submission=self._submission(),
                user_research_prompt="prompt",
                brainstorms_summary=[],
                papers_summary=[],
                override_prompt="VALIDATE THIS",
            )


class CompletionReviewerOverflowTests(_AgentTestCase):
    def setUp(self):
        super().setUp()
        self.logs = mock.Mock()
        self.logs.add_completion_feedback = AsyncMock()
        self.logs.get_completion_feedback = AsyncMock(return_value=[])
        self.logs.render_completion_feedback = lambda entries: ""
        patcher = mock.patch.object(completion_module, "autonomous_rejection_logs", self.logs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _reviewer(self, **limits):
        reviewer = CompletionReviewerAgent("gemma", **limits)
        reviewer._prepare_brainstorm_context = AsyncMock(return_value=(LARGE_PROMPT, False))
        reviewer._generate_assessment = AsyncMock(
            return_value=CompletionReviewResult(
                decision="write_paper", reasoning="Ready.", suggested_additions=""
            )
        )
        return reviewer

    async def test_self_validation_overflow_is_not_a_failed_self_validation(self):
        with self.assertRaises(ProviderContextLengthError) as ctx:
            await self._reviewer(**TINY).review_completion(
                "prompt", "topic_001", "topic", LARGE_PROMPT, 9
            )
        self.assertEqual(ctx.exception.route.role_id, "autonomous_completion_reviewer")
        self.logs.add_completion_feedback.assert_not_awaited()
        self.completion.assert_not_awaited()

    async def test_self_validation_internal_error_writes_no_feedback(self):
        self.completion.side_effect = RuntimeError("internal bug")
        reviewer = self._reviewer(context_window=200000, max_output_tokens=1000)
        result, validated = await reviewer.review_completion(
            "prompt", "topic_001", "topic", "db", 9
        )
        self.assertFalse(validated)
        self.assertEqual(result.decision, "continue_brainstorm")
        self.assertIn("rule-defined fallback", result.reasoning)
        self.logs.add_completion_feedback.assert_not_awaited()

    async def test_assessment_overflow_raises_instead_of_quiet_retry(self):
        reviewer = CompletionReviewerAgent("gemma", **TINY)
        with self.assertRaises(ProviderContextLengthError):
            await reviewer._generate_assessment(
                "prompt", "topic_001", "topic", LARGE_PROMPT, 9, False
            )
        self.completion.assert_not_awaited()


class Tier3OverflowTests(_AgentTestCase):
    def _memory(self):
        return mock.Mock(
            get_rejections=AsyncMock(return_value=[]),
            add_rejection=AsyncMock(),
            save_certainty_assessment=AsyncMock(),
            set_answer_format=AsyncMock(),
            save_volume_organization=AsyncMock(),
            render_rejection_context=lambda phase, entries: "",
        )

    async def test_validator_overflow_raises_and_records_no_rejection(self):
        certainty = CertaintyAssessor("sub", "val", **TINY)
        certainty._request_paper_expansion = AsyncMock(return_value=[])
        certainty._generate_assessment = AsyncMock(return_value=_assessment())
        selector = AnswerFormatSelector("sub", "val", **TINY)
        selector._generate_selection = AsyncMock(
            return_value=AnswerFormatSelection(answer_format="short_form", reasoning="R")
        )
        organizer = VolumeOrganizer("sub", "val", **TINY)
        organizer._generate_organization = AsyncMock(
            return_value=_parse_organization(_volume(), role="r")
        )
        papers = [{"paper_id": "p1", "title": "T", "abstract": LARGE_PROMPT}]
        cases = (
            (certainty_module, "autonomous_certainty_assessor_validator",
             lambda: certainty.assess_certainty("prompt", papers)),
            (format_module, "autonomous_format_selector_validator",
             lambda: selector.select_format("prompt", _assessment(), papers)),
            (volume_module, "autonomous_volume_organizer_validator",
             lambda: organizer.organize_volume("prompt", _assessment(), papers)),
        )
        for module, role_id, run in cases:
            with self.subTest(role=role_id):
                memory = self._memory()
                with mock.patch.object(module, "final_answer_memory", memory):
                    with self.assertRaises(ProviderContextLengthError) as ctx:
                        await run()
                self.assertEqual(ctx.exception.route.role_id, role_id)
                self.assertEqual(ctx.exception.route.model, "val")
                memory.add_rejection.assert_not_awaited()
        self.completion.assert_not_awaited()

    async def test_generation_overflow_raises_instead_of_using_up_a_try(self):
        papers = [{"paper_id": "p1", "title": "T", "abstract": LARGE_PROMPT}]
        cases = (
            (certainty_module, lambda: CertaintyAssessor("sub", "val", **TINY)._generate_assessment(
                "prompt", papers)),
            (format_module, lambda: AnswerFormatSelector("sub", "val", **TINY)._generate_selection(
                "prompt", _assessment(), papers)),
            (volume_module, lambda: VolumeOrganizer("sub", "val", **TINY)._generate_organization(
                "prompt", _assessment(), papers)),
        )
        for module, run in cases:
            with self.subTest(module=module.__name__):
                with mock.patch.object(module, "final_answer_memory", self._memory()):
                    with self.assertRaises(ProviderContextLengthError) as ctx:
                        await run()
                self.assertEqual(ctx.exception.route.model, "sub")
        self.completion.assert_not_awaited()

    async def test_validator_internal_error_propagates_instead_of_rejecting(self):
        self.completion.side_effect = RuntimeError("internal bug")
        limits = {"context_window": 200000, "max_output_tokens": 1000}
        cases = (
            lambda: CertaintyAssessor("sub", "val", **limits)._validate_assessment(
                "prompt", [], _assessment()),
            lambda: AnswerFormatSelector("sub", "val", **limits)._validate_selection(
                "prompt", _assessment(), [],
                AnswerFormatSelection(answer_format="short_form", reasoning="R")),
            lambda: VolumeOrganizer("sub", "val", **limits)._validate_organization(
                "prompt", [], _parse_organization(_volume(), role="r")),
        )
        for run in cases:
            with self.subTest():
                with self.assertRaises(RuntimeError):
                    await run()


class CoordinatorOverflowStopTests(unittest.IsolatedAsyncioTestCase):
    async def test_overflow_reaching_the_research_loop_marks_a_context_overflow_stop(self):
        coordinator = AutonomousCoordinator()
        coordinator._run_id = "run-overflow"
        coordinator.refresh_workflow_predictions = AsyncMock()
        coordinator._broadcast_stopped_once = AsyncMock()
        coordinator._save_workflow_state = AsyncMock()
        coordinator._get_resume_point = AsyncMock(return_value=None)
        error = ProviderContextLengthError(
            "Topic validation prompt (9000 tokens) exceeds the configured input "
            "budget (500 tokens).",
            route=ProviderRouteIdentity(
                provider="openrouter",
                model="validator-model",
                role_id="autonomous_topic_validator",
            ),
            required_tokens=9000,
        )
        coordinator._run_research_loop = AsyncMock(side_effect=error)

        # start() claims the shared research-metadata lifecycle; keep that global
        # untouched so later tests still own their own persistence generation.
        with mock.patch.object(
            api_client_manager, "get_role_config", new=lambda role: _role("validator-model")
        ), mock.patch.object(
            research_metadata, "begin_lifecycle", new=AsyncMock(return_value=1)
        ), mock.patch.object(
            api_client_manager, "set_autonomous_logger_callback"
        ):
            with self.assertRaises(ProviderContextLengthError):
                await coordinator.start()

        event = coordinator._terminal_event
        self.assertEqual(event.reason, CONTEXT_OVERFLOW_STOP_REASON)
        self.assertTrue(event.fatal)
        self.assertEqual(event.role_id, "autonomous_topic_validator")
        self.assertEqual(event.configured_model, "validator-model")
        self.assertEqual(event.effective_provider, "openrouter")
        self.assertEqual(event.required_tokens, 9000)
        self.assertEqual(event.available_tokens, 500)
        self.assertEqual(event.context_window, 600)
        coordinator._save_workflow_state.assert_awaited()
