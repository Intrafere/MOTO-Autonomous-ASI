"""LeanOJ validator contracts, preserved proofs, topic requeue, and final feedback window."""

import asyncio
import unittest
from unittest.mock import patch

from backend.leanoj.core import leanoj_coordinator as leanoj_module
from backend.leanoj.core.leanoj_coordinator import (
    LeanOJBatchValidationContractError,
    LeanOJCoordinator,
)
from backend.shared.config import system_config
from backend.shared.models import LeanOJRoleConfig, LeanOJStartRequest, ProofRecord


def _role() -> LeanOJRoleConfig:
    return LeanOJRoleConfig(model_id="test-model", context_window=8192, max_output_tokens=1024)


def _request() -> LeanOJStartRequest:
    return LeanOJStartRequest(
        user_prompt="Prove one equals one.",
        lean_template="import Mathlib\n\nexample : 1 = 1 := by\n  sorry",
        topic_generator=_role(),
        topic_validator=_role(),
        brainstorm_submitters=[_role()],
        brainstorm_validator=_role(),
        path_decider=_role(),
        final_solver=_role(),
    )


async def _noop(*_args, **_kwargs):
    return None


async def _no_context_blocks(*_args, **_kwargs):
    return {}


class LeanOJValidationContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = patch.object(system_config, "agent_conversation_memory_enabled", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _coordinator(self) -> LeanOJCoordinator:
        coordinator = LeanOJCoordinator()
        await coordinator.initialize(_request())
        coordinator._persist_state = _noop  # type: ignore[method-assign]
        coordinator._broadcast = _noop  # type: ignore[method-assign]
        coordinator._build_context_blocks = _no_context_blocks  # type: ignore[method-assign]

        async def fake_register(*_args, **_kwargs):
            return ProofRecord(
                proof_id="proof_brainstorm_test",
                theorem_statement="True is true.",
                source_type="leanoj_subproof",
                source_id=coordinator.get_state().session_id,
                lean_code="import Mathlib\n\ntheorem brainstorm_true : True := by trivial\n",
            )

        coordinator._register_verified_leanoj_proof = fake_register  # type: ignore[method-assign]
        return coordinator

    def _scripted_call_json(self, coordinator: LeanOJCoordinator, replies: list[dict]) -> list[str]:
        calls: list[str] = []

        async def fake_call_json(_config, task_prefix, *_args, **_kwargs):
            calls.append(task_prefix)
            return replies.pop(0)

        coordinator._call_json = fake_call_json  # type: ignore[method-assign]
        return calls

    # Single-item validator replies without a usable decision are contract failures.

    async def test_single_topic_reply_without_decision_is_a_contract_failure(self) -> None:
        coordinator = await self._coordinator()
        self._scripted_call_json(coordinator, [{"reasoning": "no decision given"}])

        with self.assertRaises(LeanOJBatchValidationContractError):
            await coordinator._validate_topic_batch(_request(), ["only topic"])  # type: ignore[attr-defined]

    async def test_single_brainstorm_reply_with_unknown_decision_is_a_contract_failure(self) -> None:
        coordinator = await self._coordinator()
        self._scripted_call_json(coordinator, [{"decision": "maybe"}])

        with self.assertRaises(LeanOJBatchValidationContractError):
            await coordinator._validate_brainstorm_batch(_request(), ["only submission"])  # type: ignore[attr-defined]

    async def test_topic_selection_asks_again_after_an_unusable_validator_reply(self) -> None:
        coordinator = await self._coordinator()

        async def fake_collect(*_args, **_kwargs):
            coordinator._validated_topics = ["topic A", "topic B"]  # type: ignore[attr-defined]
            return True

        coordinator._collect_initial_topics = fake_collect  # type: ignore[method-assign]
        calls = self._scripted_call_json(
            coordinator,
            [{"topic": "topic B"}, {"summary": "no decision"}, {"decision": "accept"}],
        )

        selected = await coordinator._initial_topic_phase(_request())  # type: ignore[attr-defined]

        self.assertEqual(selected, "topic B")
        self.assertEqual(calls, ["leanoj_topic", "leanoj_topic_val", "leanoj_topic_val"])

    # A rejected Lean-verified brainstorm proof stays rejected but is preserved.

    async def test_rejected_lean_proof_submission_is_preserved_but_not_accepted(self) -> None:
        coordinator = await self._coordinator()
        proof_metadata = {
            "brainstorm_lean_proof": {
                "theorem_statement": "True is true.",
                "theorem_name": "brainstorm_true",
                "lean_code": "import Mathlib\n\ntheorem brainstorm_true : True := by trivial\n",
                "attempt_count": 1,
            }
        }

        async def one_submission(_request, submitter_index, _submitter, submission_queue):
            await submission_queue.put((submitter_index, "Proof of a side fact.", proof_metadata))

        coordinator._brainstorm_submitter_loop = one_submission  # type: ignore[method-assign]
        calls = self._scripted_call_json(
            coordinator,
            [
                {"decision": ""},
                {"decision": "reject", "summary": "Does not discharge a template obligation."},
            ],
        )

        await asyncio.wait_for(
            coordinator._brainstorm_until_path_check(  # type: ignore[attr-defined]
                _request(),
                max_accepts=10,
                sufficiency_interval=5,
                force_after_max=True,
            ),
            timeout=10,
        )

        state = coordinator.get_state()
        self.assertEqual(calls, ["leanoj_brainstorm_val", "leanoj_brainstorm_val"])
        self.assertEqual(coordinator._accepted_ideas, [])  # type: ignore[attr-defined]
        self.assertEqual(state.brainstorm_acceptance_events, 0)
        self.assertEqual(state.rejected_brainstorm_count, 1)
        rejections = [
            item
            for item in coordinator._failed_feedback  # type: ignore[attr-defined]
            if item.get("source") == "brainstorm_validator"
        ]
        self.assertEqual(len(rejections), 1)
        self.assertEqual(len(state.verified_subproofs), 1)
        self.assertEqual(state.verified_subproofs[0].proof_id, "proof_brainstorm_test")

    # A malformed topic batch goes back ahead of a full bounded queue.

    async def test_malformed_topic_batch_requeues_without_blocking_on_a_full_queue(self) -> None:
        coordinator = await self._coordinator()
        produced = 0

        async def endless_topics(_request, submitter_index, _submitter, topic_queue, *, target_topics):
            nonlocal produced
            while True:
                await topic_queue.put((submitter_index, f"topic {produced}", {}))
                produced += 1

        validated_batches: list[list[str]] = []

        async def flaky_validation(_request, topics, accepted_topics=None):
            validated_batches.append(list(topics))
            if len(validated_batches) == 1:
                # Let the submitter refill the bounded queue before the batch comes back.
                await asyncio.sleep(0.1)
                raise LeanOJBatchValidationContractError("decision count mismatch")
            coordinator._last_brainstorm_validation_decisions = [  # type: ignore[attr-defined]
                {"accepted": True, "reasoning": "", "summary": ""} for _ in topics
            ]
            return [True for _ in topics]

        coordinator._topic_submitter_loop = endless_topics  # type: ignore[method-assign]
        coordinator._validate_topic_batch = flaky_validation  # type: ignore[method-assign]

        collected = await asyncio.wait_for(
            coordinator._collect_initial_topics(_request(), target_topics=3),  # type: ignore[attr-defined]
            timeout=10,
        )

        self.assertTrue(collected)
        self.assertEqual(validated_batches[0], ["topic 0", "topic 1", "topic 2"])
        self.assertEqual(validated_batches[1], validated_batches[0])
        self.assertEqual(coordinator._validated_topics, ["topic 0", "topic 1", "topic 2"])  # type: ignore[attr-defined]

    # The final-solver feedback window holds only final execution entries.

    def _record_final_failure(self, coordinator: LeanOJCoordinator, index: int, *, with_event: bool) -> dict:
        attempt = {
            "request": "final Proof Solver master proof edit",
            "error_summary": f"Lean error: unsolved goals case {index}",
            "lean_code": f"example : True := by -- attempt {index}",
        }
        coordinator._final_attempts.append(attempt)  # type: ignore[attr-defined]
        if with_event:
            coordinator._record_final_context_event(  # type: ignore[attr-defined]
                "failure",
                request=attempt["request"],
                error_summary=attempt["error_summary"],
            )
        return attempt

    def test_final_window_excludes_brainstorm_rejections(self) -> None:
        coordinator = LeanOJCoordinator()
        attempts = [self._record_final_failure(coordinator, index, with_event=True) for index in range(3)]
        for index in range(6):
            coordinator._record_brainstorm_rejection_feedback(  # type: ignore[attr-defined]
                1,
                f"brainstorm idea {index}",
                {"summary": "Rejected as redundant.", "reasoning": "Repeats an accepted idea."},
            )

        projected = coordinator._final_prompt_feedback_entries()  # type: ignore[attr-defined]

        self.assertEqual(projected, attempts)

    def test_final_window_keeps_newest_attempts_when_older_events_were_evicted(self) -> None:
        coordinator = LeanOJCoordinator()
        attempts = [
            self._record_final_failure(coordinator, index, with_event=index >= 4)
            for index in range(7)
        ]

        projected = coordinator._final_prompt_feedback_entries()  # type: ignore[attr-defined]

        self.assertEqual(projected, attempts[2:])

    async def test_unusable_final_solver_json_enters_the_final_window(self) -> None:
        coordinator = LeanOJCoordinator()
        coordinator._persist_state = _noop  # type: ignore[method-assign]
        coordinator._broadcast = _noop  # type: ignore[method-assign]
        replies = ["not json", '{"action": "edit_proof"}']

        async def generate_completion(**_kwargs):
            return {"choices": [{"message": {"content": replies.pop(0)}}]}

        with patch.object(leanoj_module.api_client_manager, "generate_completion", new=generate_completion):
            result = await coordinator._call_json(  # type: ignore[attr-defined]
                _role(),
                "leanoj_final",
                "leanoj_final_solver",
                "final prompt",
            )

        self.assertEqual(result["action"], "edit_proof")
        projected = coordinator._final_prompt_feedback_entries()  # type: ignore[attr-defined]
        self.assertEqual(len(projected), 1)
        self.assertEqual(projected[0]["request"], "final Proof Solver master proof edit JSON")
        self.assertNotIn("attempt", projected[0]["error_summary"].lower())


if __name__ == "__main__":
    unittest.main()
