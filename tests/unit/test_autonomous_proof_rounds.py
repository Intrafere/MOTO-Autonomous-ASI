import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.autonomous.core.autonomous_coordinator import (
    _AUTOMATIC_PROOF_LIST_VALIDATOR_ROLE_IDS,
    _AUTOMATIC_PROOF_NOVELTY_ROLE_IDS,
    _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF,
    _brainstorm_rejection_handoff_allowed,
    _proof_recovery_config_fingerprint,
    AutonomousCoordinator,
)
from backend.autonomous.core.proof_verification_stage import (
    LEAN_WORKSPACE_BLOCKED_STATUS,
    ProofVerificationStage,
)
from backend.autonomous.core.proof_verification_stage import (
    _candidate_fingerprint,
    _truncation_chain_exhausted,
)
from backend.autonomous.prompts.proof_prompts import (
    PROOF_FRAMING_CONTEXT,
    build_proof_identification_prompt,
    format_failure_hints_for_injection,
)
from backend.autonomous.prompts.topic_exploration_prompts import (
    build_exploration_user_prompt,
)
from backend.shared.config import system_config
from backend.shared.lean4_client import (
    LEAN_WORKSPACE_PATH_TOO_LONG,
    LeanWorkspaceRepairRequiredError,
)
from backend.shared.api_client_manager import api_client_manager
from backend.shared.models import (
    ModelConfig,
    ProofAttemptFeedback,
    ProofAttemptResult,
    ProofCandidate,
    ProofStageResult,
)


class AutonomousProofRoleRoutingTests(unittest.TestCase):
    def test_automatic_novelty_roles_cover_stage_source_scopes(self):
        stage = ProofVerificationStage()

        self.assertEqual(
            set(_AUTOMATIC_PROOF_NOVELTY_ROLE_IDS),
            {
                "autonomous_proof_novelty",
                f"autonomous_proof_novelty_{stage._role_suffix('brainstorm', None, None)}",
                f"autonomous_proof_novelty_{stage._role_suffix('paper', None, None)}",
            },
        )

    def test_automatic_list_validator_roles_cover_stage_source_scopes(self):
        stage = ProofVerificationStage()

        self.assertEqual(
            set(_AUTOMATIC_PROOF_LIST_VALIDATOR_ROLE_IDS),
            {
                (
                    "autonomous_proof_candidate_list_validator_"
                    f"{stage._role_suffix('brainstorm', None, None)}"
                ),
                (
                    "autonomous_proof_candidate_list_validator_"
                    f"{stage._role_suffix('paper', None, None)}"
                ),
            },
        )


class ProofTruncationStopPolicyTests(unittest.TestCase):
    def test_checkpoint_deserialization_restores_cumulative_stage_result(self):
        coordinator = AutonomousCoordinator()
        checkpoint = {
            "source_type": "brainstorm",
            "source_id": "topic-1",
            "total_candidates": 2,
            "verified_count": 1,
            "novel_count": 1,
            "processed_candidate_ids": ["done"],
            "candidates": [
                {
                    "index": 1,
                    "candidate": ProofCandidate(
                        theorem_id="done",
                        statement="True",
                    ).model_dump(mode="json"),
                },
                {
                    "index": 2,
                    "candidate": ProofCandidate(
                        theorem_id="remaining",
                        statement="False",
                    ).model_dump(mode="json"),
                },
            ],
            "results": [
                ProofAttemptResult(
                    theorem_id="done",
                    theorem_statement="True",
                    lean_code="theorem done : True := by trivial",
                    success=True,
                    novel=True,
                    proof_id="proof-1",
                ).model_dump(mode="json")
            ],
        }

        (
            candidates,
            indexes,
            _attempts,
            _names,
            _truncation,
            result,
            processed_candidate_ids,
        ) = coordinator._deserialize_proof_checkpoint(checkpoint)

        self.assertEqual([candidate.theorem_id for candidate in candidates], ["remaining"])
        self.assertEqual(indexes["remaining"], 2)
        self.assertEqual(result.total_candidates, 2)
        self.assertEqual(result.verified_count, 1)
        self.assertEqual(result.novel_count, 1)
        self.assertEqual([item.proof_id for item in result.results], ["proof-1"])
        self.assertEqual(processed_candidate_ids, ["done"])

    def test_recovery_fingerprint_tracks_every_effective_route_setting(self):
        base = {
            "provider": "openrouter",
            "model": "proof-model",
            "openrouter_provider": "Provider A",
            "openrouter_reasoning_effort": "auto",
            "lm_studio_fallback": "fallback-model",
            "context": 12000,
            "max_output": 3000,
            "supercharge_enabled": False,
            "recovery_policy_version": "proof-truncation-v1",
        }
        fingerprint = _proof_recovery_config_fingerprint(base)
        for field, changed in {
            "provider": "lm_studio",
            "model": "other-model",
            "openrouter_provider": "Provider B",
            "openrouter_reasoning_effort": "low",
            "lm_studio_fallback": "other-fallback",
            "context": 16000,
            "max_output": 4000,
            "supercharge_enabled": True,
            "recovery_policy_version": "proof-truncation-v2",
        }.items():
            self.assertNotEqual(
                fingerprint,
                _proof_recovery_config_fingerprint({**base, field: changed}),
                field,
            )

    def test_proof_labels_use_excel_style_sequence(self):
        stage = ProofVerificationStage()
        self.assertEqual(stage._proof_label_for_index(1), "A")
        self.assertEqual(stage._proof_label_for_index(26), "Z")
        self.assertEqual(stage._proof_label_for_index(27), "AA")
        self.assertEqual(stage._proof_label_for_index(28), "AB")
        self.assertEqual(stage._proof_label_for_index(52), "AZ")
        self.assertEqual(stage._proof_label_for_index(53), "BA")

    def test_complete_five_attempt_truncation_chain_qualifies(self):
        attempts = [
            ProofAttemptFeedback(
                attempt=index,
                theorem_id="candidate-a",
                failure_kind="output_truncated",
                recovery_mode=f"step-{index}",
            )
            for index in range(1, 6)
        ]

        self.assertTrue(_truncation_chain_exhausted(attempts))

    def test_non_truncation_or_usable_lean_does_not_qualify(self):
        attempts = [
            ProofAttemptFeedback(
                attempt=index,
                theorem_id="candidate-a",
                failure_kind="output_truncated",
            )
            for index in range(1, 6)
        ]
        attempts[-1] = attempts[-1].model_copy(
            update={"failure_kind": "lean_rejected", "lean_code": "theorem candidateA : True := by trivial"}
        )

        self.assertFalse(_truncation_chain_exhausted(attempts))

    def test_candidate_fingerprint_uses_complete_validator_visible_identity(self):
        first = ProofCandidate(
            theorem_id="generated-a",
            statement="  The same   theorem statement ",
            formal_sketch="Proof by construction.",
        )
        second = first.model_copy(update={"theorem_id": "generated-b"})
        different = first.model_copy(update={"statement": "A different theorem statement"})

        self.assertNotEqual(
            _candidate_fingerprint(first, "brainstorm", "source-1"),
            _candidate_fingerprint(second, "brainstorm", "source-1"),
        )
        self.assertNotEqual(
            _candidate_fingerprint(first, "brainstorm", "source-1"),
            _candidate_fingerprint(different, "brainstorm", "source-1"),
        )

    def test_manual_stage_explicitly_disables_terminal_truncation_stop(self):
        import inspect

        source = inspect.getsource(ProofVerificationStage.run_manual)
        self.assertIn("terminal_truncation_stop_enabled=False", source)

    def test_stage_checkpoint_persistence_remains_inside_snapshot_lock(self):
        import inspect

        source = inspect.getsource(ProofVerificationStage.run)
        lock_index = source.index("async with checkpoint_state_lock:")
        callback_index = source.index("await checkpoint_callback(payload)")
        stop_helper_index = source.index("def _stop_requested")
        self.assertLess(lock_index, callback_index)
        self.assertLess(callback_index, stop_helper_index)

coordinator_module = import_module("backend.autonomous.core.autonomous_coordinator")


class _FakeResearchMetadata:
    def __init__(self):
        self.checkpoint = None
        self.mark_calls = []
        self.clear_calls = []
        self.workflow_states = []
        self.proof_framing_states = []
        self.interrupted_workflow = False
        self.base_user_prompt = ""
        self.lifecycle_generation = 0

    async def begin_lifecycle(self, run_id):
        self.lifecycle_generation += 1
        return self.lifecycle_generation

    async def save_proof_checkpoint(self, checkpoint):
        self.checkpoint = dict(checkpoint)

    async def get_proof_checkpoint(self, source_type=None, source_id=None, trigger=None):
        if not self.checkpoint:
            return None
        if source_type and self.checkpoint.get("source_type") != source_type:
            return None
        if source_id and self.checkpoint.get("source_id") != source_id:
            return None
        if trigger and self.checkpoint.get("trigger") != trigger:
            return None
        return dict(self.checkpoint)

    async def mark_proof_checkpoint_trigger_complete(
        self,
        source_type,
        source_id,
        trigger,
        source_title="",
    ):
        self.mark_calls.append(trigger)
        completed_triggers = set()
        if self.checkpoint:
            completed_triggers.update(self.checkpoint.get("completed_triggers") or [])
        completed_triggers.add(trigger)
        self.checkpoint = {
            **(self.checkpoint or {}),
            "source_type": source_type,
            "source_id": source_id,
            "source_title": source_title,
            "trigger": trigger,
            "status": "trigger_complete",
            "completed_triggers": sorted(completed_triggers),
        }

    async def clear_proof_checkpoint(self, source_type=None, source_id=None):
        self.clear_calls.append((source_type, source_id))
        self.checkpoint = None

    async def save_workflow_state(self, state):
        self.workflow_states.append(dict(state))

    async def get_workflow_state(self):
        return dict(self.workflow_states[-1]) if self.workflow_states else {}

    def has_interrupted_workflow(self):
        return self.interrupted_workflow

    async def get_base_user_prompt(self):
        return self.base_user_prompt

    async def set_proof_framing_state(self, **state):
        self.proof_framing_states.append(dict(state))


class _FakeProofDatabase:
    def __init__(self):
        self.inject_count = 0

    def inject_into_prompt(self, prompt, requesting_run_id=""):
        self.inject_count += 1
        return f"proof_context_{self.inject_count}::{prompt}"


class _FakeAPIClientManager:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate_completion(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class _FakeBrainstormMemory:
    async def get_metadata(self, _topic_id):
        return SimpleNamespace(topic_prompt="Topic prompt", submission_count=0)

    async def get_database_content(self, _topic_id, *, strip_proofs=False):
        return "Brainstorm source."


class _FakeProofStage:
    def __init__(self, totals):
        self.totals = list(totals)
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        index = min(len(self.calls) - 1, len(self.totals) - 1)
        total = self.totals[index]
        return ProofStageResult(
            source_type=kwargs["source_type"],
            source_id=kwargs["source_id"],
            total_candidates=total,
            verified_count=total,
            novel_count=total,
        )


class _ErrorProofStage(_FakeProofStage):
    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ProofStageResult(
            source_type=kwargs["source_type"],
            source_id=kwargs["source_id"],
            had_error=True,
            error_message="retryable proof stage error",
        )


class _FatalContextOverflowProofStage(_FakeProofStage):
    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ProofStageResult(
            source_type=kwargs["source_type"],
            source_id=kwargs["source_id"],
            total_candidates=2,
            deferred_candidate_ids=["overflow"],
            context_overflow_payload={
                "workflow_mode": "autonomous",
                "role_id": "autonomous_proof_formalization_paper",
                "configured_model": "rigor-model",
                "configured_provider": "lm_studio",
            },
            fatal_stop_reason="context_overflow",
            fatal_stop_payload={
                "workflow_mode": "autonomous",
                "role_id": "autonomous_proof_formalization_paper",
                "configured_model": "rigor-model",
                "configured_provider": "lm_studio",
                "fatal": True,
                "notification_kind": "model_error",
            },
        )


class _SettledOverflowProofStage(_FakeProofStage):
    """Round 1 sets one candidate aside for overflow while another reached the model."""

    async def run(self, **kwargs):
        if self.calls:
            return await super().run(**kwargs)
        self.calls.append(kwargs)
        return ProofStageResult(
            source_type=kwargs["source_type"],
            source_id=kwargs["source_id"],
            total_candidates=2,
            results=[
                ProofAttemptResult(
                    theorem_id="reached",
                    theorem_statement="Reached the model.",
                    attempts_used=1,
                ),
                ProofAttemptResult(
                    theorem_id="overflow",
                    theorem_statement="Set aside for context overflow.",
                ),
            ],
            deferred_candidate_ids=["overflow"],
            context_overflow_payload={
                "workflow_mode": "autonomous",
                "role_id": "autonomous_proof_formalization_paper",
            },
        )

class _LeanBlockedThenCompleteProofStage:
    """First run: Lean cannot run, so the round is saved unprocessed and stops."""

    def __init__(self):
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            candidates = [
                ProofCandidate(theorem_id="first", statement="First theorem."),
                ProofCandidate(theorem_id="second", statement="Second theorem."),
            ]
            await kwargs["checkpoint_callback"](
                {
                    "source_type": kwargs["source_type"],
                    "source_id": kwargs["source_id"],
                    "source_title": kwargs["source_title"],
                    "trigger": kwargs["trigger"],
                    "status": LEAN_WORKSPACE_BLOCKED_STATUS,
                    "candidates": [
                        {"index": index, "candidate": candidate.model_dump(mode="json")}
                        for index, candidate in enumerate(candidates, start=1)
                    ],
                    "processed_candidate_ids": [],
                    "deferred_candidate_ids": [],
                    "attempts_by_candidate": {},
                    "theorem_names_by_candidate": {},
                    "results": [],
                    "total_candidates": 2,
                    "fatal_stop_reason": "",
                    "fatal_stop_payload": {},
                }
            )
            raise LeanWorkspaceRepairRequiredError(
                failure_kind=LEAN_WORKSPACE_PATH_TOO_LONG,
                message="MOTO's folder path is too long for Lean on Windows.",
                terminal_guidance="Move MOTO to a short folder, then press Start again.",
            )
        return ProofStageResult(
            source_type=kwargs["source_type"],
            source_id=kwargs["source_id"],
            total_candidates=2,
            verified_count=2,
        )


def _configured_coordinator(fake_stage, *, allow_research_papers=True):
    coordinator = AutonomousCoordinator()
    coordinator._allow_mathematical_proofs = True
    coordinator._allow_research_papers = allow_research_papers
    coordinator._user_research_prompt = "Solve the user prompt."
    coordinator._writer_model = "proof-model"
    coordinator._writer_context = 4000
    coordinator._writer_max_tokens = 1000
    coordinator._high_param_model = "rigor-model"
    coordinator._high_param_context = 6000
    coordinator._high_param_max_tokens = 1500
    coordinator._validator_model = "validator-model"
    coordinator._validator_context = 4000
    coordinator._validator_max_tokens = 1000
    coordinator._proof_verification_stage = fake_stage
    submitter_config = ModelConfig(
        provider="lm_studio",
        model_id="rigor-model",
        context_window=6000,
        max_output_tokens=1500,
    )
    validator_config = ModelConfig(
        provider="lm_studio",
        model_id="validator-model",
        context_window=4000,
        max_output_tokens=1000,
    )
    for source_type in ("brainstorm", "paper"):
        api_client_manager.configure_role(
            f"autonomous_proof_identification_{source_type}",
            submitter_config,
        )
        api_client_manager.configure_role(
            f"autonomous_proof_candidate_list_validator_{source_type}",
            validator_config,
        )
    return coordinator


class AutonomousAbstractExtractionTests(unittest.TestCase):
    def test_extract_abstract_from_plain_heading_after_attribution_header(self):
        coordinator = AutonomousCoordinator()

        abstract = coordinator._extract_abstract(
            "=" * 80
            + "\nAUTONOMOUS AI SOLUTION\n\n"
            + "Paper Title: Example\n"
            + "=" * 80
            + "\n\nAbstract\n\n"
            + "This is the real abstract paragraph. It should be stored, not the heading.\n\n"
            + "A second abstract paragraph should be preserved before the intro.\n\n"
            + "I. Introduction\n\nBody starts here."
        )

        self.assertIn("This is the real abstract paragraph", abstract)
        self.assertIn("A second abstract paragraph", abstract)
        self.assertNotEqual(abstract, "Abstract")
        self.assertNotIn("I. Introduction", abstract)

    def test_extract_abstract_from_markdown_heading(self):
        coordinator = AutonomousCoordinator()

        abstract = coordinator._extract_abstract(
            "# Abstract\n\nMarkdown abstract content.\n\n# Introduction\n\nIntro content."
        )

        self.assertEqual(abstract, "Markdown abstract content.")

    def test_long_abstract_is_kept_whole(self):
        long_text = "Background matters here. " + "A full sentence of the abstract. " * 60
        second = "Background results are extended " + "by a careful argument " * 20
        abstract = AutonomousCoordinator()._extract_abstract(
            f"Abstract\n\n{long_text.strip()}\n\n{second.strip()}\n\nII. Main Results\n\nBody text."
        )

        self.assertEqual(abstract, f"{long_text.strip()}\n\n{second.strip()}")

    def test_abstract_without_a_following_heading_is_its_first_paragraph(self):
        abstract = AutonomousCoordinator()._extract_abstract(
            "Abstract\n\nThe abstract.\n\nUnmarked body text.\n\nMore body."
        )

        self.assertEqual(abstract, "The abstract.")

    def test_structural_markers_are_never_the_abstract(self):
        abstract = AutonomousCoordinator()._extract_abstract(
            "[HARD CODED PLACEHOLDER FOR THE ABSTRACT SECTION]\n\nFirst real line of the paper."
        )

        self.assertEqual(abstract, "First real line of the paper.")


class AutonomousProofFramingBoundaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.old_research_metadata = coordinator_module.research_metadata
        self.old_proof_database = coordinator_module.proof_database
        self.old_api_client_manager = coordinator_module.api_client_manager
        coordinator_module.research_metadata = _FakeResearchMetadata()
        coordinator_module.proof_database = _FakeProofDatabase()

    def tearDown(self):
        coordinator_module.research_metadata = self.old_research_metadata
        coordinator_module.proof_database = self.old_proof_database
        coordinator_module.api_client_manager = self.old_api_client_manager

    @staticmethod
    def _gate_coordinator():
        coordinator = AutonomousCoordinator()
        coordinator._allow_mathematical_proofs = True
        coordinator._base_user_research_prompt = "Prove a new combinatorial bound."
        coordinator._user_research_prompt = "effective prompt should be reset"
        coordinator._submitter_configs = [
            SimpleNamespace(
                submitter_id=1,
                model_id="first-submitter-model",
                context_window=8192,
                max_output_tokens=777,
            ),
            SimpleNamespace(
                submitter_id=2,
                model_id="second-submitter-model",
                context_window=16384,
                max_output_tokens=999,
            ),
        ]
        return coordinator

    async def test_positive_gate_persists_context_broadcasts_and_uses_first_submitter(self):
        fake_api = _FakeAPIClientManager(
            response={
                "choices": [{
                    "message": {
                        "content": (
                            '{"is_proof_amenable": true, '
                            '"reasoning": "Formal bounds directly serve the goal."}'
                        )
                    }
                }]
            }
        )
        coordinator_module.api_client_manager = fake_api
        coordinator = self._gate_coordinator()
        events = []

        async def capture_event(event, data):
            events.append((event, data))

        coordinator.set_broadcast_callback(capture_event)
        await coordinator._run_proof_framing_gate()

        self.assertTrue(coordinator._proof_framing_active)
        self.assertEqual(coordinator._proof_framing_context, PROOF_FRAMING_CONTEXT)
        persisted = coordinator_module.research_metadata.proof_framing_states[-1]
        self.assertTrue(persisted["active"])
        self.assertEqual(persisted["context"], PROOF_FRAMING_CONTEXT)
        event_type, event_payload = events[-1]
        self.assertEqual(event_type, "proof_framing_decided")
        self.assertTrue(event_payload["is_proof_amenable"])
        self.assertEqual(
            event_payload["reasoning"],
            "Formal bounds directly serve the goal.",
        )
        self.assertEqual(event_payload["activity_workflow"], "autonomous")
        self.assertIn("lifecycle_generation", event_payload)
        self.assertEqual(len(fake_api.calls), 1)
        call = fake_api.calls[0]
        self.assertEqual(call["task_id"], "proof_framing_gate_000")
        self.assertEqual(call["role_id"], "autonomous_proof_framing_gate")
        self.assertEqual(call["model"], "first-submitter-model")
        self.assertEqual(call["max_tokens"], 777)
        self.assertNotIn("temperature", call)
        self.assertIn("Prove a new combinatorial bound.", call["messages"][0]["content"])

    async def test_negative_gate_persists_inactive_state(self):
        coordinator_module.api_client_manager = _FakeAPIClientManager(
            response={
                "choices": [{
                    "message": {
                        "content": (
                            '{"is_proof_amenable": false, '
                            '"reasoning": "The task is purely empirical."}'
                        )
                    }
                }]
            }
        )
        coordinator = self._gate_coordinator()

        await coordinator._run_proof_framing_gate()

        self.assertFalse(coordinator._proof_framing_active)
        self.assertEqual(coordinator._proof_framing_context, "")
        persisted = coordinator_module.research_metadata.proof_framing_states[-1]
        self.assertFalse(persisted["active"])
        self.assertEqual(persisted["context"], "")
        self.assertEqual(persisted["reasoning"], "The task is purely empirical.")

        ordinary_prompt = build_exploration_user_prompt(
            "Develop a safer desalination control strategy.",
            [],
            [],
        )
        captured_prompt = coordinator._append_proof_framing(ordinary_prompt)
        self.assertIn("Develop a safer desalination control strategy.", captured_prompt)
        self.assertNotIn(PROOF_FRAMING_CONTEXT, captured_prompt)
        self.assertIn(
            "mathematics, theorem discovery, proof, and formalization remain first-class "
            "whenever relevant",
            captured_prompt,
        )

    @pytest.mark.asserts_law("proof_framing.allowed_outputs_gate")
    async def test_fresh_start_awaits_proof_framing_gate_once_before_research(self):
        coordinator = self._gate_coordinator()
        coordinator._get_resume_point = AsyncMock(return_value=None)
        coordinator.refresh_workflow_predictions = AsyncMock()
        coordinator._broadcast_stopped_once = AsyncMock()
        coordinator._topic_exploration_phase = AsyncMock(
            side_effect=AssertionError("fresh-start audit must stop before normal research")
        )

        async def stop_after_gate():
            coordinator._stop_event.set()

        coordinator._run_proof_framing_gate = AsyncMock(side_effect=stop_after_gate)

        await coordinator.start()

        coordinator._get_resume_point.assert_awaited_once_with()
        coordinator._run_proof_framing_gate.assert_awaited_once_with()
        coordinator._topic_exploration_phase.assert_not_awaited()

    async def test_gate_provider_failure_propagates_without_persisting_a_decision(self):
        # Provider failures belong to the shared provider recovery path; the gate
        # must not swallow them into an inactive framing decision. Contract
        # failures are covered in test_autonomous_output_contracts.
        coordinator_module.api_client_manager = _FakeAPIClientManager(
            error=RuntimeError("provider unavailable")
        )
        coordinator = self._gate_coordinator()

        with self.assertRaises(RuntimeError):
            await coordinator._run_proof_framing_gate()

        self.assertEqual(coordinator_module.research_metadata.proof_framing_states, [])
        self.assertTrue(coordinator._proof_framing_gate_pending)

    async def test_disabled_proof_outputs_skip_gate_model_call(self):
        fake_api = _FakeAPIClientManager()
        coordinator_module.api_client_manager = fake_api
        coordinator = self._gate_coordinator()
        coordinator._allow_mathematical_proofs = False

        await coordinator._run_proof_framing_gate()

        self.assertEqual(fake_api.calls, [])
        self.assertFalse(coordinator._proof_framing_active)
        self.assertEqual(coordinator._proof_framing_context, "")
        self.assertEqual(
            coordinator._proof_framing_reasoning,
            "Mathematical proof outputs are disabled for this run.",
        )

    def test_append_proof_framing_is_idempotent(self):
        coordinator = self._gate_coordinator()
        coordinator._proof_framing_active = True
        coordinator._proof_framing_context = PROOF_FRAMING_CONTEXT

        once = coordinator._append_proof_framing("Research goal.")
        twice = coordinator._append_proof_framing(once)

        self.assertEqual(twice, once)
        self.assertEqual(twice.count(PROOF_FRAMING_CONTEXT), 1)

    def test_append_proof_framing_defaults_legacy_instance_to_enabled(self):
        coordinator = self._gate_coordinator()
        del coordinator._allow_mathematical_proofs
        coordinator._proof_framing_active = True
        coordinator._proof_framing_context = PROOF_FRAMING_CONTEXT

        result = coordinator._append_proof_framing("Research goal.")

        self.assertEqual(result, f"Research goal.\n\n{PROOF_FRAMING_CONTEXT}")

    def test_append_proof_framing_preserves_explicit_false_suppression(self):
        coordinator = self._gate_coordinator()
        coordinator._allow_mathematical_proofs = False
        coordinator._proof_framing_active = True
        coordinator._proof_framing_context = PROOF_FRAMING_CONTEXT

        result = coordinator._append_proof_framing("Research goal.")

        self.assertEqual(result, "Research goal.")

    def test_apply_proof_context_frames_before_library_injection(self):
        class CapturingProofDatabase:
            def __init__(self):
                self.received = None

            def inject_into_prompt(self, prompt, requesting_run_id=""):
                self.received = prompt
                return f"LIBRARY::{prompt}"

        fake_database = CapturingProofDatabase()
        coordinator_module.proof_database = fake_database
        coordinator = self._gate_coordinator()
        coordinator._proof_framing_active = True
        coordinator._proof_framing_context = PROOF_FRAMING_CONTEXT

        result = coordinator._apply_proof_context("Research goal.")

        self.assertEqual(
            fake_database.received,
            f"Research goal.\n\n{PROOF_FRAMING_CONTEXT}",
        )
        self.assertEqual(result, f"LIBRARY::{fake_database.received}")

    async def test_resume_restores_proof_framing_without_rerunning_gate(self):
        fake_metadata = coordinator_module.research_metadata
        fake_metadata.interrupted_workflow = True
        fake_metadata.base_user_prompt = "Persisted base prompt."
        fake_metadata.workflow_states.append(
            {
                "current_tier": "tier1_aggregation",
                "proof_framing_active": True,
                "proof_framing_context": PROOF_FRAMING_CONTEXT,
                "proof_framing_reasoning": "Persisted positive decision.",
            }
        )
        fake_api = _FakeAPIClientManager(
            error=AssertionError("resume must not rerun proof framing gate")
        )
        coordinator_module.api_client_manager = fake_api
        coordinator = self._gate_coordinator()

        async def identity_normalize(state):
            return state

        coordinator._normalize_resume_state = identity_normalize
        await coordinator._check_resume_state()

        self.assertEqual(fake_api.calls, [])
        self.assertTrue(coordinator._proof_framing_active)
        self.assertEqual(coordinator._proof_framing_context, PROOF_FRAMING_CONTEXT)
        self.assertEqual(
            coordinator._proof_framing_reasoning,
            "Persisted positive decision.",
        )
        self.assertEqual(coordinator._user_research_prompt, "Persisted base prompt.")


class AutonomousProofRoundTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.old_lean4_enabled = system_config.lean4_enabled
        self.old_research_metadata = coordinator_module.research_metadata
        self.old_proof_database = coordinator_module.proof_database
        self.old_brainstorm_memory = coordinator_module.brainstorm_memory
        system_config.lean4_enabled = True
        coordinator_module.research_metadata = _FakeResearchMetadata()
        coordinator_module.proof_database = _FakeProofDatabase()
        coordinator_module.brainstorm_memory = _FakeBrainstormMemory()

    def tearDown(self):
        system_config.lean4_enabled = self.old_lean4_enabled
        coordinator_module.research_metadata = self.old_research_metadata
        coordinator_module.proof_database = self.old_proof_database
        coordinator_module.brainstorm_memory = self.old_brainstorm_memory

    def test_brainstorm_handoff_minimum_is_seven_acceptances(self):
        self.assertEqual(_BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF, 7)

    def test_rejection_limit_handoff_waits_for_seven_acceptances(self):
        self.assertFalse(
            _brainstorm_rejection_handoff_allowed(
                consecutive_rejections=10,
                acceptance_count=_BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF - 1,
            )
        )
        self.assertTrue(
            _brainstorm_rejection_handoff_allowed(
                consecutive_rejections=10,
                acceptance_count=_BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF,
            )
        )

    def test_regular_completion_review_waits_for_handoff_minimum(self):
        coordinator = AutonomousCoordinator()
        coordinator._acceptance_count = _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF - 1
        coordinator._last_completion_review_at = 0

        self.assertFalse(
            coordinator._acceptance_count >= _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF
            and coordinator._should_run_completion_review()
        )

        coordinator._acceptance_count = _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF
        coordinator._last_completion_review_at = (
            _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF
            - system_config.autonomous_completion_review_interval
        )

        self.assertTrue(
            coordinator._acceptance_count >= _BRAINSTORM_MIN_ACCEPTANCES_BEFORE_HANDOFF
            and coordinator._should_run_completion_review()
        )

    def test_follow_up_prompt_uses_strict_question(self):
        prompt = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="paper",
            source_id="paper_001",
            source_content="Source content.",
            proof_round_index=2,
            proof_max_rounds=4,
            prior_round_results="Round 1: 1/1 candidates verified, 1 novel.",
        )

        self.assertIn(
            "Are there any novel proofs here to solve that directly solve the users prompt, "
            "get us substantially closer to solving it, or plausibly advance toward "
            "solving it, directly or indirectly?",
            prompt,
        )
        self.assertIn("Return TRUE only if the answer is yes.", prompt)
        self.assertIn("already verified", prompt)
        self.assertNotIn("loosely adjacent", prompt)
        self.assertIn("Round 1: 1/1 candidates verified, 1 novel.", prompt)

    def test_identification_allows_novel_incremental_and_indirect_candidates(self):
        prompt = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="brainstorm",
            source_id="topic_001",
            source_content="Source content.",
        )

        self.assertNotIn("Do not extract supporting subgoals", prompt)
        self.assertNotIn("high-impact prompt-solving theorem", prompt)
        self.assertIn(
            "genuinely novel intermediate, incremental, or indirect results",
            prompt,
        )
        self.assertIn("including incremental or indirect steps", prompt)
        self.assertIn("Seek the most impactful new or novel proof targets possible", prompt)
        self.assertIn("Do not choose tiny safe targets merely because they are easy", prompt)
        self.assertIn("NEVER valid proof targets", prompt)
        self.assertIn("NOT a known-knowledge-base construction task", prompt)
        self.assertIn("supporting lemmas without new mathematical content", prompt)

    def test_identification_prioritizes_direct_targets_with_reasonable_chance(self):
        prompt = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="brainstorm",
            source_id="topic_001",
            source_content="Source content.",
        )

        self.assertIn(
            "5 Lean 4 attempts (3 complete-proof attempts, then 2 "
            "tactic-script attempts)",
            prompt,
        )
        self.assertIn(
            "Direct solutions take priority whenever they have a reasonable chance "
            "of being fully proved within that budget",
            prompt,
        )
        self.assertIn("select its strongest genuinely novel piece", prompt)
        self.assertIn("Provability never lowers the novelty bar", prompt)
        self.assertIn("indirect result that moves toward the full solution", prompt)
        self.assertNotIn("multiple Lean 4 attempts", prompt)
        self.assertNotIn("handle narrowing", prompt)

    def test_follow_up_prompt_redirects_failed_targets_to_provable_pieces(self):
        follow_up = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="brainstorm",
            source_id="topic_001",
            source_content="Source content.",
            proof_round_index=2,
            proof_max_rounds=0,
            prior_round_results="Round 1: 0/1 candidates verified, 0 novel.\n- failed: Big target.",
        )
        first_round = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="brainstorm",
            source_id="topic_001",
            source_content="Source content.",
        )

        self.assertIn("Do not propose it again unchanged", follow_up)
        self.assertIn("materially different formalization", follow_up)
        self.assertNotIn("Do not propose it again unchanged", first_round)

    def test_identification_prompt_places_open_targets_before_source(self):
        hints = format_failure_hints_for_injection(
            [
                {
                    "theorem_statement": "Exhausted standard-Borel lifting target.",
                    "error_summary": "exact? could not close the goal.",
                    "expected_novelty_tier": "novel_variant",
                    "novelty_rationale": "Range-sensitive lifting.",
                }
            ]
        )
        prompt = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="brainstorm",
            source_id="topic_002",
            source_content="SOURCE SENTINEL",
            open_proof_targets=hints,
        )
        without_targets = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="brainstorm",
            source_id="topic_002",
            source_content="SOURCE SENTINEL",
        )

        self.assertIn("Exhausted standard-Borel lifting target.", prompt)
        self.assertIn('"retry_open_target_id": ""', prompt)
        self.assertIn("set retry_open_target_id to that target's Target ID", prompt)
        self.assertLess(
            prompt.index("=== OPEN PROOF TARGETS LEAN 4 COULD NOT YET CLOSE ==="),
            prompt.index("SOURCE SENTINEL"),
        )
        self.assertNotIn("OPEN PROOF TARGETS", without_targets)

    async def test_discovery_receives_open_targets_and_binds_valid_retry_links(self):
        class FakeProofDatabase:
            def __init__(self):
                self.calls = []

            async def get_recent_failure_hints(self, source_id, *, limit=5):
                self.calls.append((source_id, limit))
                return [
                    {
                        "source_brainstorm_id": source_id,
                        "theorem_id": "thm_1",
                        "theorem_statement": f"Exhausted lifting target from {source_id}.",
                        "error_summary": "Lean error.",
                    }
                ]

        class FakeIdentificationAgent:
            def __init__(self):
                self.kwargs = None

            async def identify_candidates(self, **kwargs):
                self.kwargs = kwargs
                return True, [
                    ProofCandidate(
                        theorem_id="thm_1",
                        statement="Retry with a new formalization.",
                        retry_open_target_id="topic_002:thm_1",
                    ),
                    ProofCandidate(
                        theorem_id="thm_2",
                        statement="Unknown link is dropped.",
                        retry_open_target_id="topic_999:thm_7",
                    ),
                    ProofCandidate(theorem_id="thm_3", statement="Fresh target."),
                ]

        stage = ProofVerificationStage()
        database = FakeProofDatabase()
        block, target_sources = await stage._load_open_proof_targets(
            database,
            ["topic_002", "topic_003", "topic_002"],
        )
        fake_identifier = FakeIdentificationAgent()
        candidates = await stage._resolve_candidates(
            theorem_candidates=None,
            identification_agent=fake_identifier,
            user_prompt="Solve the problem.",
            source_type="paper",
            source_id="paper_001",
            source_title="Paper",
            content="Source.",
            open_proof_targets=block,
            open_target_sources=target_sources,
        )

        self.assertEqual(database.calls, [("topic_002", 5), ("topic_003", 5)])
        self.assertIn("Target ID: topic_002:thm_1", block)
        self.assertIn("Target ID: topic_003:thm_1", block)
        self.assertEqual(
            target_sources,
            {"topic_002:thm_1": "topic_002", "topic_003:thm_1": "topic_003"},
        )
        self.assertEqual(fake_identifier.kwargs["open_proof_targets"], block)
        self.assertEqual(candidates[0].origin_source_id, "topic_002")
        self.assertEqual(stage._linked_failed_theorem_id(candidates[0]), "thm_1")
        self.assertEqual(candidates[1].retry_open_target_id, "")
        self.assertEqual(candidates[1].origin_source_id, "")
        self.assertEqual(stage._linked_failed_theorem_id(candidates[2]), "")
        self.assertEqual(await stage._load_open_proof_targets(object(), ["topic_002"]), ("", {}))

    async def test_failed_targets_record_against_original_open_target(self):
        class RecordingProofDatabase:
            def __init__(self):
                self.records = []

            async def record_failed_candidate(
                self,
                source_brainstorm_id,
                candidate,
                error_summary,
                suggested_lemma_targets=None,
            ):
                self.records.append((source_brainstorm_id, candidate.theorem_id))

        stage = ProofVerificationStage()
        database = RecordingProofDatabase()
        linked_retry = ProofCandidate(
            theorem_id="thm_9",
            statement="Retry.",
            retry_open_target_id="topic_002:thm_1",
            origin_source_id="topic_002",
        )
        fresh_paper_candidate = ProofCandidate(theorem_id="thm_4", statement="Fresh.")

        for source_type, source_id, candidate in (
            ("paper", "paper_001", linked_retry),
            ("paper", "paper_001", fresh_paper_candidate),
            ("brainstorm", "topic_002", fresh_paper_candidate),
        ):
            await stage._record_failed_target(
                database,
                source_type=source_type,
                source_id=source_id,
                candidate=candidate,
                error_summary="Lean error.",
                suggested_lemma_targets=[],
            )

        self.assertEqual(
            database.records,
            [("topic_002", "thm_1"), ("topic_002", "thm_4")],
        )

    def test_failure_hints_allow_novel_intermediate_blocker_results(self):
        hints = format_failure_hints_for_injection(
            [
                {
                    "theorem_statement": "Target theorem.",
                    "error_summary": "PROOF REJECTED: PLACEHOLDER USED in the attempt.",
                    "expected_novelty_tier": "mathematical_discovery",
                    "novelty_rationale": "New bound.",
                }
            ]
        )

        self.assertNotIn("Use them only to repair", hints)
        self.assertNotIn("merely supporting lemma", hints)
        self.assertNotIn("high-impact", hints)
        self.assertIn("genuinely novel intermediate result", hints)
        self.assertIn("reasonable chance of success", hints)
        self.assertIn("Do NOT downshift to routine helpers", hints)
        self.assertNotIn("Target ID:", hints)

    def test_follow_up_prompt_describes_unbounded_continuous_round(self):
        prompt = build_proof_identification_prompt(
            user_prompt="Solve the problem.",
            source_type="paper",
            source_id="paper_001",
            source_content="Source content.",
            proof_round_index=7,
            proof_max_rounds=0,
            prior_round_results="Round 6 found no candidates.",
        )

        self.assertIn("proof round 7 in an unbounded continuous run", prompt)
        self.assertNotIn("proof round 7 of 7", prompt)

    async def test_explicit_lean_prompt_uses_standard_discovery(self):
        class FakeIdentificationAgent:
            def __init__(self):
                self.called = False
                self.kwargs = None

            async def identify_candidates(self, **kwargs):
                self.called = True
                self.kwargs = kwargs
                return True, [
                    ProofCandidate(
                        theorem_id="goal_direct_solution",
                        statement="A discovered theorem that aggressively solves the user prompt.",
                        expected_novelty_tier="mathematical_discovery",
                    ),
                    ProofCandidate(
                        theorem_id="goal_supporting_lemma",
                        statement="A discovered theorem that builds toward solving the user prompt.",
                        expected_novelty_tier="novel_variant",
                    ),
                ]

        fake_identifier = FakeIdentificationAgent()
        stage = ProofVerificationStage()

        candidates = await stage._resolve_candidates(
            theorem_candidates=None,
            identification_agent=fake_identifier,
            user_prompt=(
                "Solve the following Lean theorem.\n\n"
                "theorem direct_user_target {n : Nat} (hn : 0 < n) : n = n := by\n"
                "  ...\n\n"
                "----\n\n"
                "Helper Proof #1, verified:\n"
                "theorem helper_verified : True := by trivial\n"
            ),
            source_type="brainstorm",
            source_id="manual_aggregator",
            source_title="Manual Aggregator Database",
            content="Manual source.",
        )

        self.assertTrue(fake_identifier.called)
        self.assertEqual(fake_identifier.kwargs["user_research_prompt"].count("direct_user_target"), 1)
        self.assertEqual([candidate.theorem_id for candidate in candidates], [
            "goal_direct_solution",
            "goal_supporting_lemma",
        ])

    async def test_proofs_only_brainstorm_rounds_run_all_rounds_after_empty_round(self):
        fake_stage = _FakeProofStage([0, 1, 0, 1])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)

        await coordinator._run_proof_verification(
            content="Brainstorm source.",
            source_type="brainstorm",
            source_id="topic_001",
            source_title="Topic title",
        )

        self.assertEqual(len(fake_stage.calls), 4)
        self.assertEqual(
            [call["proof_round_index"] for call in fake_stage.calls],
            [1, 2, 3, 4],
        )
        self.assertEqual(
            [call["trigger"] for call in fake_stage.calls],
            ["automatic", "automatic_round_2", "automatic_round_3", "automatic_round_4"],
        )

    async def test_proofs_only_paper_rounds_cap_at_four(self):
        fake_stage = _FakeProofStage([1, 1, 1, 1, 1])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)

        await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_001",
            source_title="Paper title",
        )

        self.assertEqual(len(fake_stage.calls), 4)
        self.assertEqual(fake_stage.calls[-1]["trigger"], "automatic_round_4")
        self.assertTrue(all(call["proof_max_rounds"] == 4 for call in fake_stage.calls))

    async def test_papers_plus_proofs_brainstorm_checks_cap_at_two_rounds(self):
        fake_stage = _FakeProofStage([1, 1, 1])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=True)

        await coordinator._run_proof_verification(
            content="Source.",
            source_type="brainstorm",
            source_id="brainstorm_001",
            source_title="Source title",
        )

        self.assertEqual(len(fake_stage.calls), 2)
        self.assertEqual(
            [call["trigger"] for call in fake_stage.calls],
            ["automatic", "automatic_round_2"],
        )
        self.assertEqual(
            [call["proof_round_index"] for call in fake_stage.calls],
            [1, 2],
        )
        self.assertTrue(all(call["proof_max_rounds"] == 2 for call in fake_stage.calls))

    async def test_papers_plus_proofs_paper_checks_remain_single_round(self):
        fake_stage = _FakeProofStage([1, 1, 1])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=True)

        await coordinator._run_proof_verification(
            content="Source.",
            source_type="paper",
            source_id="paper_001",
            source_title="Source title",
        )

        self.assertEqual(len(fake_stage.calls), 1)
        self.assertEqual(fake_stage.calls[0]["trigger"], "automatic")
        self.assertEqual(fake_stage.calls[0]["proof_round_index"], 1)
        self.assertEqual(fake_stage.calls[0]["proof_max_rounds"], 1)

    async def test_automatic_proof_check_uses_rigor_and_proofs_budget_for_all_sources(self):
        for source_type in ("brainstorm", "paper"):
            fake_stage = _FakeProofStage([0])
            coordinator = _configured_coordinator(fake_stage)

            await coordinator._run_proof_verification(
                content="Source.",
                source_type=source_type,
                source_id=f"{source_type}_001",
                source_title="Source title",
            )

            self.assertEqual(fake_stage.calls[0]["submitter_model"], "rigor-model")
            self.assertEqual(fake_stage.calls[0]["submitter_context"], 6000)
            self.assertEqual(fake_stage.calls[0]["submitter_max_tokens"], 1500)

    async def test_automatic_rounds_refresh_verified_proof_context(self):
        fake_stage = _FakeProofStage([1, 0])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)

        await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_001",
            source_title="Paper title",
        )

        self.assertEqual(len(fake_stage.calls), 4)
        self.assertTrue(fake_stage.calls[0]["user_prompt"].startswith("proof_context_1::"))
        self.assertTrue(fake_stage.calls[1]["user_prompt"].startswith("proof_context_2::"))

    async def test_later_round_resume_does_not_overwrite_active_checkpoint(self):
        resume_candidate = ProofCandidate(
            theorem_id="resume_target",
            statement="Resume theorem.",
            expected_novelty_tier="mathematical_discovery",
        )
        fake_metadata = coordinator_module.research_metadata
        fake_metadata.checkpoint = {
            "source_type": "paper",
            "source_id": "paper_resume",
            "source_title": "Paper title",
            "trigger": "automatic_round_2",
            "status": "running",
            "completed_triggers": ["automatic"],
            "candidates": [
                {
                    "index": 1,
                    "candidate": resume_candidate.model_dump(mode="json"),
                }
            ],
            "processed_candidate_ids": [],
            "attempts_by_candidate": {},
            "theorem_names_by_candidate": {},
            "results": [],
            "total_candidates": 1,
        }
        fake_stage = _FakeProofStage([0])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)

        await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_resume",
            source_title="Paper title",
        )

        self.assertEqual(
            [call["trigger"] for call in fake_stage.calls],
            ["automatic_round_2", "automatic_round_3", "automatic_round_4"],
        )
        self.assertEqual(
            fake_stage.calls[0]["theorem_candidates"][0].theorem_id,
            "resume_target",
        )
        self.assertNotEqual(fake_metadata.mark_calls[0], "automatic")

    async def test_settled_overflow_round_completes_without_replay(self):
        fake_stage = _SettledOverflowProofStage([1])
        coordinator = _configured_coordinator(fake_stage)
        fake_metadata = coordinator_module.research_metadata

        first_status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_overflow_settled",
            source_title="Paper title",
        )

        self.assertEqual(first_status, "complete")
        self.assertFalse(coordinator._stop_event.is_set())
        self.assertEqual(fake_metadata.mark_calls, ["automatic"])
        self.assertEqual(
            fake_stage.calls[0]["proof_run_context"]["owner"],
            "autonomous_workflow",
        )

        second_status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_overflow_settled",
            source_title="Paper title",
        )

        self.assertEqual(second_status, "complete")
        self.assertEqual(len(fake_stage.calls), 1)

    async def test_overflow_round_continues_to_next_automatic_round(self):
        fake_stage = _SettledOverflowProofStage([1])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)
        fake_metadata = coordinator_module.research_metadata

        status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_overflow_rounds",
            source_title="Paper title",
        )

        self.assertEqual(status, "complete")
        self.assertFalse(coordinator._stop_event.is_set())
        self.assertEqual(
            [call["trigger"] for call in fake_stage.calls],
            ["automatic", "automatic_round_2", "automatic_round_3", "automatic_round_4"],
        )
        self.assertEqual(
            fake_metadata.mark_calls,
            ["automatic", "automatic_round_2", "automatic_round_3", "automatic_round_4"],
        )

    async def test_automatic_follow_up_rounds_hold_source_reservation(self):
        class ReservationCheckingStage(_FakeProofStage):
            def __init__(self, totals):
                super().__init__(totals)
                self.reserved_during_calls = []

            async def run(self, **kwargs):
                self.reserved_during_calls.append(
                    await ProofVerificationStage.is_source_running(
                        kwargs["source_type"],
                        kwargs["source_id"],
                    )
                )
                return await super().run(**kwargs)

        fake_stage = ReservationCheckingStage([1, 0])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)

        await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_reserved",
            source_title="Paper title",
        )

        self.assertEqual(fake_stage.reserved_during_calls, [True, True, True, True])
        self.assertTrue(all(call["source_reserved"] for call in fake_stage.calls))
        self.assertTrue(all(not call["release_source_on_exit"] for call in fake_stage.calls))
        self.assertFalse(
            await ProofVerificationStage.is_source_running("paper", "paper_reserved")
        )

    async def test_proof_stage_error_returns_preserved_status(self):
        fake_stage = _ErrorProofStage([])
        coordinator = _configured_coordinator(fake_stage)

        status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_error",
            source_title="Paper title",
        )

        self.assertEqual(status, "error_preserved")
        self.assertEqual(len(fake_stage.calls), 1)

    @pytest.mark.asserts_law("events.autonomous_mandatory_overflow_checkpoint_preserved")
    async def test_autonomous_context_overflow_marks_durable_terminal_stop(self):
        fake_stage = _FatalContextOverflowProofStage([])
        coordinator = _configured_coordinator(fake_stage)
        coordinator._run_id = "autonomous-run"
        coordinator._lifecycle_generation = 4

        status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_overflow",
            source_title="Paper title",
        )

        self.assertEqual(status, "fatal_stop")
        self.assertTrue(coordinator._stop_event.is_set())
        self.assertEqual(coordinator._terminal_event.reason, "context_overflow")
        self.assertEqual(coordinator._terminal_event.workflow_mode, "autonomous")
        self.assertEqual(coordinator._terminal_event.notification_kind, "model_error")
        self.assertEqual(
            coordinator._terminal_event.role_id,
            "autonomous_proof_formalization_paper",
        )

    async def test_lean_workspace_stop_is_durable_and_resumes_with_unchanged_settings(self):
        fake_stage = _LeanBlockedThenCompleteProofStage()
        coordinator = _configured_coordinator(fake_stage)
        coordinator._run_id = "autonomous-run"
        fake_metadata = coordinator_module.research_metadata

        first_status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_lean_blocked",
            source_title="Paper title",
        )

        self.assertEqual(first_status, "fatal_stop")
        self.assertTrue(coordinator._stop_event.is_set())
        self.assertEqual(coordinator._terminal_event.reason, "lean_workspace_repair_required")
        self.assertEqual(
            coordinator._terminal_event.terminal_guidance,
            "Move MOTO to a short folder, then press Start again.",
        )
        self.assertEqual(fake_metadata.checkpoint["status"], LEAN_WORKSPACE_BLOCKED_STATUS)
        self.assertEqual(fake_metadata.mark_calls, [])

        # The user repairs Lean and presses Start; proof model settings are unchanged.
        coordinator._stop_event.clear()
        coordinator._terminal_event = None
        second_status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_lean_blocked",
            source_title="Paper title",
        )

        self.assertEqual(second_status, "complete")
        resumed = fake_stage.calls[1]["theorem_candidates"]
        self.assertEqual([candidate.theorem_id for candidate in resumed], ["first", "second"])
        self.assertEqual(fake_metadata.mark_calls, ["automatic"])

    async def test_changed_context_route_retries_fatal_checkpoint_without_stale_overflow_attempt(self):
        coordinator = _configured_coordinator(_FakeProofStage([1]))
        fake_metadata = coordinator_module.research_metadata
        overflow_candidate = ProofCandidate(
            theorem_id="overflow",
            statement="Retry this theorem.",
        )
        stale_attempt = ProofAttemptFeedback(
            attempt=1,
            theorem_id="overflow",
            error_output="MANDATORY FULL SOURCE CONTEXT OVERFLOW",
            overflow_origin="local_preflight",
            prompt_tokens=7000,
            max_input_tokens=6000,
        )
        fake_metadata.checkpoint = {
            "source_type": "paper",
            "source_id": "paper_overflow",
            "source_title": "Paper title",
            "trigger": "automatic",
            "status": "fatal_context_overflow",
            "proof_role_fingerprint": "old-route",
            "validator_role_fingerprint": "old-validator-route",
            "recovery_policy_version": "proof-truncation-v1",
            "fatal_stop_reason": "context_overflow",
            "fatal_stop_payload": {"fatal": True},
            "candidates": [
                {
                    "index": 1,
                    "candidate": overflow_candidate.model_dump(mode="json"),
                }
            ],
            "processed_candidate_ids": [],
            "deferred_candidate_ids": ["overflow"],
            "context_overflow_payload": {"reason": "context_overflow"},
            "attempts_by_candidate": {
                "overflow": [stale_attempt.model_dump(mode="json")],
            },
            "theorem_names_by_candidate": {},
            "results": [],
            "total_candidates": 1,
        }

        status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_overflow",
            source_title="Paper title",
        )

        self.assertEqual(status, "complete")
        call = coordinator._proof_verification_stage.calls[0]
        self.assertEqual(
            [candidate.theorem_id for candidate in call["theorem_candidates"]],
            ["overflow"],
        )
        self.assertEqual(call["checkpoint_attempts_by_candidate"], {})
        self.assertEqual(call["checkpoint_result"].deferred_candidate_ids, [])
        self.assertEqual(call["checkpoint_result"].context_overflow_payload, {})

    async def test_changed_validator_route_retries_candidate_list_overflow_checkpoint(self):
        coordinator = _configured_coordinator(_FakeProofStage([1]))
        fake_metadata = coordinator_module.research_metadata
        candidate = ProofCandidate(theorem_id="validator-overflow", statement="Retry review.")
        current_proof_fingerprint = _proof_recovery_config_fingerprint(
            {
                "provider": coordinator._high_param_provider,
                "model": coordinator._high_param_model,
                "openrouter_provider": coordinator._high_param_openrouter_provider,
                "openrouter_reasoning_effort": coordinator._high_param_openrouter_reasoning_effort,
                "lm_studio_fallback": coordinator._high_param_lm_studio_fallback,
                "context": coordinator._high_param_context,
                "max_output": coordinator._high_param_max_tokens,
                "supercharge_enabled": coordinator._high_param_supercharge_enabled,
                "recovery_policy_version": "proof-truncation-v1",
            }
        )
        fake_metadata.checkpoint = {
            "source_type": "paper",
            "source_id": "paper_validator_overflow",
            "source_title": "Paper title",
            "trigger": "automatic",
            "status": "fatal_context_overflow",
            "proof_role_fingerprint": current_proof_fingerprint,
            "validator_role_fingerprint": "old-validator-route",
            "recovery_policy_version": "proof-truncation-v1",
            "fatal_stop_reason": "context_overflow",
            "fatal_stop_payload": {
                "role_id": "autonomous_proof_candidate_list_validator_paper",
                "fatal": True,
            },
            "candidates": [
                {"index": 1, "candidate": candidate.model_dump(mode="json")}
            ],
            "processed_candidate_ids": [],
            "deferred_candidate_ids": [],
            "context_overflow_payload": {"reason": "context_overflow"},
            "attempts_by_candidate": {},
            "theorem_names_by_candidate": {},
            "results": [],
            "total_candidates": 1,
            "candidate_list_review": {
                "status": "reviewing",
                "list_fingerprint": "stale-review",
            },
        }

        status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_validator_overflow",
            source_title="Paper title",
        )

        self.assertEqual(status, "complete")
        self.assertEqual(len(coordinator._proof_verification_stage.calls), 1)
        self.assertEqual(
            coordinator._proof_verification_stage.calls[0][
                "checkpoint_candidate_list_state"
            ],
            {},
        )

    @pytest.mark.asserts_law("events.autonomous_mandatory_overflow_checkpoint_preserved")
    async def test_unchanged_validator_route_keeps_candidate_list_overflow_stopped(self):
        coordinator = _configured_coordinator(_FakeProofStage([1]))
        fake_metadata = coordinator_module.research_metadata
        proof_fingerprint = _proof_recovery_config_fingerprint(
            {
                "provider": coordinator._high_param_provider,
                "model": coordinator._high_param_model,
                "openrouter_provider": coordinator._high_param_openrouter_provider,
                "openrouter_reasoning_effort": coordinator._high_param_openrouter_reasoning_effort,
                "lm_studio_fallback": coordinator._high_param_lm_studio_fallback,
                "context": coordinator._high_param_context,
                "max_output": coordinator._high_param_max_tokens,
                "supercharge_enabled": coordinator._high_param_supercharge_enabled,
                "recovery_policy_version": "proof-truncation-v1",
            }
        )
        validator_fingerprint = _proof_recovery_config_fingerprint(
            {
                "provider": coordinator._validator_provider,
                "model": coordinator._validator_model,
                "openrouter_provider": coordinator._validator_openrouter_provider,
                "openrouter_reasoning_effort": coordinator._validator_openrouter_reasoning_effort,
                "lm_studio_fallback": coordinator._validator_lm_studio_fallback,
                "context": coordinator._validator_context,
                "max_output": coordinator._validator_max_tokens,
                "supercharge_enabled": coordinator._validator_supercharge_enabled,
            }
        )
        fake_metadata.checkpoint = {
            "source_type": "paper",
            "source_id": "paper_validator_overflow",
            "trigger": "automatic",
            "status": "fatal_context_overflow",
            "proof_role_fingerprint": proof_fingerprint,
            "validator_role_fingerprint": validator_fingerprint,
            "recovery_policy_version": "proof-truncation-v1",
            "fatal_stop_reason": "context_overflow",
            "fatal_stop_payload": {
                "role_id": "autonomous_proof_candidate_list_validator_paper",
                "fatal": True,
            },
            "candidates": [],
            "processed_candidate_ids": [],
            "results": [],
            "total_candidates": 1,
        }

        status = await coordinator._run_proof_verification(
            content="Paper source.",
            source_type="paper",
            source_id="paper_validator_overflow",
            source_title="Paper title",
        )

        self.assertEqual(status, "fatal_stop")
        self.assertTrue(coordinator._stop_event.is_set())
        self.assertEqual(coordinator._proof_verification_stage.calls, [])

    async def test_brainstorm_proof_error_sets_stop_before_paper_handoff(self):
        fake_stage = _ErrorProofStage([])
        coordinator = _configured_coordinator(fake_stage)
        coordinator._current_topic_id = "topic_error"

        status = await coordinator._run_brainstorm_completion_proofs()

        self.assertEqual(status, "error_preserved")
        self.assertTrue(coordinator._stop_event.is_set())
        self.assertEqual(coordinator_module.research_metadata.clear_calls, [])
        terminal = coordinator._terminal_event
        self.assertIsNotNone(terminal)
        self.assertEqual(terminal.reason, coordinator_module.PROOF_STAGE_ERROR_STOP_REASON)
        self.assertTrue(terminal.recoverable)
        self.assertFalse(terminal.fatal)

    async def test_proof_error_after_stop_request_names_no_error(self):
        fake_stage = _ErrorProofStage([])
        coordinator = _configured_coordinator(fake_stage)
        coordinator._current_topic_id = "topic_error"
        coordinator._stop_event.set()

        coordinator._stop_for_proof_stage_error("the proof check ran into an error")

        self.assertIsNone(coordinator._terminal_event)

    async def test_proofs_only_handoff_saves_topic_boundary_without_paper_state(self):
        fake_stage = _FakeProofStage([0])
        coordinator = _configured_coordinator(fake_stage, allow_research_papers=False)
        coordinator._running = True
        coordinator._state.current_tier = "tier2_paper_writing"
        coordinator._current_topic_id = "topic_done"
        coordinator._current_paper_id = "paper_should_not_resume"
        coordinator._current_paper_title = "Should Not Resume"
        coordinator._current_reference_papers = ["paper_ref"]
        coordinator._current_reference_brainstorms = ["brainstorm_ref"]
        coordinator._brainstorm_paper_count = 2
        coordinator._current_brainstorm_paper_ids = ["paper_a"]
        coordinator._last_completed_paper_id = "paper_a"
        events = []

        async def capture_event(event, data):
            events.append((event, data))

        coordinator.set_broadcast_callback(capture_event)

        await coordinator._handle_papers_disabled_after_brainstorm()

        self.assertEqual(coordinator._state.current_tier, "tier1_aggregation")
        self.assertIsNone(coordinator._current_topic_id)
        self.assertIsNone(coordinator._current_paper_id)
        self.assertIsNone(coordinator._current_paper_title)
        self.assertEqual(coordinator._current_reference_papers, [])
        self.assertEqual(coordinator._current_reference_brainstorms, [])
        self.assertEqual(coordinator._brainstorm_paper_count, 0)
        self.assertEqual(coordinator._current_brainstorm_paper_ids, [])
        self.assertIsNone(coordinator._last_completed_paper_id)
        self.assertEqual(events[0][0], "research_papers_disabled_brainstorm_complete")
        self.assertEqual(
            coordinator_module.research_metadata.workflow_states[-1]["current_tier"],
            "tier1_aggregation",
        )
        self.assertEqual(
            coordinator_module.research_metadata.workflow_states[-1]["paper_phase"],
            "topic_exploration",
        )
        self.assertIsNone(
            coordinator_module.research_metadata.workflow_states[-1]["current_paper_id"]
        )

    async def test_paper_proof_error_does_not_clear_or_retry_checkpoint(self):
        fake_stage = _ErrorProofStage([])
        coordinator = _configured_coordinator(fake_stage)
        fake_metadata = coordinator_module.research_metadata
        fake_metadata.checkpoint = {
            "source_type": "paper",
            "source_id": "paper_error",
            "source_title": "Paper title",
            "trigger": "automatic",
            "status": "running",
            "completed_triggers": [],
            "candidates": [],
            "processed_candidate_ids": [],
            "attempts_by_candidate": {},
            "theorem_names_by_candidate": {},
            "results": [],
            "total_candidates": 1,
        }

        status = await coordinator._run_completed_paper_proof_checks(
            paper_id="paper_error",
            title="Paper title",
            content="Paper source.",
            source_brainstorm_ids=["topic_001"],
        )

        self.assertEqual(status, "stopped")
        self.assertTrue(coordinator._stop_event.is_set())
        self.assertEqual(fake_metadata.clear_calls, [])
        self.assertEqual(len(fake_stage.calls), 1)

    async def test_completed_paper_proof_check_strips_existing_proof_appendix(self):
        fake_stage = _FakeProofStage([0])
        coordinator = _configured_coordinator(fake_stage)

        status = await coordinator._run_completed_paper_proof_checks(
            paper_id="paper_stripped",
            title="Paper title",
            content=(
                "Paper body sentinel.\n\n"
                "=== PROOFS ATTACHED TO THIS PAPER (Lean 4 Verified) ===\n"
                "Lean 4 Code:\n"
                "theorem autonomous_paper_duplicate : True := by trivial\n"
            ),
            source_brainstorm_ids=[],
        )

        self.assertEqual(status, "complete")
        self.assertIn("Paper body sentinel.", fake_stage.calls[0]["content"])
        self.assertNotIn("autonomous_paper_duplicate", fake_stage.calls[0]["content"])

    async def test_completed_paper_discovery_receives_source_brainstorm_open_targets(self):
        fake_stage = _FakeProofStage([1, 1, 1])
        coordinator = _configured_coordinator(fake_stage)

        status = await coordinator._run_completed_paper_proof_checks(
            paper_id="paper_001",
            title="Paper title",
            content="Paper source.",
            source_brainstorm_ids=["topic_002"],
        )

        self.assertEqual(status, "complete")
        self.assertEqual(len(fake_stage.calls), 1)
        self.assertEqual(fake_stage.calls[0]["trigger"], "automatic")
        self.assertIsNone(fake_stage.calls[0]["theorem_candidates"])
        self.assertEqual(fake_stage.calls[0]["open_target_source_ids"], ["topic_002"])

    async def test_manual_stage_wrapper_remains_single_round(self):
        class CaptureStage(ProofVerificationStage):
            def __init__(self):
                super().__init__()
                self.kwargs = None

            async def run(self, **kwargs):
                self.kwargs = kwargs
                return ProofStageResult(
                    source_type=kwargs["source_type"],
                    source_id=kwargs["source_id"],
                )

        stage = CaptureStage()
        await stage.run_manual(
            content="Manual source.",
            source_type="paper",
            source_id="paper_001",
            user_prompt="Prompt.",
            submitter_model="model",
            submitter_context=4000,
            submitter_max_tokens=1000,
            validator_model="validator",
            validator_context=4000,
            validator_max_tokens=1000,
            broadcast_fn=None,
            novel_proofs_db=object(),
        )

        self.assertEqual(stage.kwargs["trigger"], "manual")
        self.assertEqual(stage.kwargs.get("proof_max_rounds", 1), 1)


if __name__ == "__main__":
    unittest.main()
