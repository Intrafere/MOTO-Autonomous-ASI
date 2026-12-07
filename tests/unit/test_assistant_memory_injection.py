import asyncio
import unittest
from unittest import mock

import pytest

from backend.autonomous.agents import proof_formalization_agent as formalization
from backend.shared import api_client_manager as manager_module
from backend.shared.api_client_manager import APIClientManager
from backend.shared.config import rag_config, system_config
from backend.shared.master_proof_context import (
    PROOF_OUTLINE_NOTICE,
    RETRIEVAL_EVIDENCE_TOKENS,
    entry_end_marker,
    offered_handles,
    outline_start_line,
    proof_handle,
)
from backend.shared.models import ModelConfig, ProofCandidate
from backend.shared.proof_search.assistant_models import AssistantProofPack, AssistantProofSupport
from backend.shared.utils import count_tokens


def _support() -> AssistantProofSupport:
    return AssistantProofSupport(
        search_id="manual:proof_1",
        corpus="manual",
        corpus_scope="history",
        proof_id="proof_1",
        theorem_name="Memory.Helper",
        theorem_statement="theorem helper : True",
        proof_description="A reusable verified proof.",
        imports=["Mathlib"],
        relevance_reason="lexically similar to the active workflow target",
        transfer_hint="Use only as optional mathematical context.",
        lean_code="import Mathlib\n\ntheorem helper : True := by\n  trivial\n",
    )


class _FakeAssistantCoordinator:
    def __init__(self, latest_pack: AssistantProofPack | None = None) -> None:
        self.latest_pack = latest_pack
        self.snapshots = []
        self.target_packs = {}
        self.consumed = []

    def submit_target(self, snapshot):
        self.snapshots.append(snapshot)
        target_hash = f"new_target_hash_{len(self.snapshots)}"
        if (
            self.latest_pack is not None
            and self.latest_pack.workflow_mode == snapshot.workflow_mode
            and self.latest_pack.target_kind == snapshot.target_kind
        ):
            self.target_packs[target_hash] = self.latest_pack.model_copy(
                update={
                    "target_hash": target_hash,
                    "freshness": "stale-but-best-known",
                    "selection_mode": "stale-but-best-known",
                }
            )
        return target_hash

    def get_latest_pack(self, target_hash=None):
        if target_hash:
            return self.target_packs.get(target_hash)
        return self.latest_pack

    def mark_pack_consumed_by_solver(self, target_hash, *, role_id="", task_id=""):
        self.consumed.append((target_hash, role_id, task_id))


class AssistantMemoryInjectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.old_memory_enabled = system_config.agent_conversation_memory_enabled
        self.old_assistant = manager_module.assistant_proof_search_coordinator
        system_config.agent_conversation_memory_enabled = True

    async def asyncTearDown(self) -> None:
        system_config.agent_conversation_memory_enabled = self.old_memory_enabled
        manager_module.assistant_proof_search_coordinator = self.old_assistant

    @pytest.mark.asserts_law("assistant.non_blocking_retrieval")
    async def test_creative_producer_gets_latest_compatible_memory_without_blocking(self) -> None:
        pack = AssistantProofPack(
            workflow_mode="aggregator",
            target_kind="brainstorm_context",
            target_hash="old_target_hash",
            results=[_support()],
        )
        fake_assistant = _FakeAssistantCoordinator(pack)
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()

        messages, consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="agg_sub1_001",
            role_id="aggregator_submitter_1",
            role_config=ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
            messages=[
                {
                    "role": "user",
                    "content": "USER PROMPT:\nProve useful facts about True.\n\nYOUR TASK:\nGenerate a brainstorm submission.",
                }
            ],
            max_tokens=1000,
            tools=None,
            tool_choice=None,
        )

        self.assertEqual(len(fake_assistant.snapshots), 1)
        self.assertEqual(fake_assistant.snapshots[0].target_kind, "brainstorm_context")
        self.assertEqual(fake_assistant.snapshots[0].user_prompt, "Prove useful facts about True.")
        self.assertTrue(consumed_hash)
        self.assertIn("OPTIONAL ASSISTANT MEMORY CONTEXT", messages[0]["content"])
        self.assertIn("ASSISTANT RETRIEVED MEMORY SUPPORT", messages[0]["content"])

    async def test_formalization_role_does_not_refresh_assistant_memory(self) -> None:
        pack = AssistantProofPack(
            workflow_mode="autonomous",
            target_kind="proof_candidate",
            target_hash="old_target_hash",
            results=[_support()],
        )
        fake_assistant = _FakeAssistantCoordinator(pack)
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        prompt = (
            "USER PROMPT:\nProve useful facts about True.\n\n"
            "THEOREM CANDIDATE:\ntheorem target : True\n\n"
            "YOUR TASK:\nReturn Lean 4 proof JSON."
        )

        messages, consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="proof_form_001",
            role_id="autonomous_proof_formalization_paper_1",
            role_config=ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            tools=None,
            tool_choice=None,
        )

        self.assertEqual(messages[0]["content"], prompt)
        self.assertEqual(consumed_hash, "")
        self.assertEqual(fake_assistant.snapshots, [])

    async def test_section_extraction_keeps_uppercase_prompt_content(self) -> None:
        snapshot = APIClientManager._build_assistant_target_snapshot(
            "aggregator_submitter_1",
            "agg_sub1_001",
            "USER PROMPT:\nPROVE TRUE IN A DIRECT WAY.\n\nYOUR TASK:\nGenerate a brainstorm submission.",
        )

        self.assertEqual(snapshot.user_prompt, "PROVE TRUE IN A DIRECT WAY.")

    async def test_nonmathematical_goal_is_preserved_without_synthetic_mathlib(self) -> None:
        user_goal = "Design a humane support workflow for customers after a delayed shipment."
        snapshot = APIClientManager._build_assistant_target_snapshot(
            "aggregator_submitter_1",
            "agg_sub1_001",
            f"USER PROMPT:\n{user_goal}\n\nYOUR TASK:\nGenerate a brainstorm submission.",
        )

        self.assertEqual(snapshot.user_prompt, user_goal)
        self.assertEqual(snapshot.target_statement, user_goal)
        self.assertEqual(snapshot.imports, [])

    async def test_explicit_proof_target_retains_mathlib(self) -> None:
        snapshot = APIClientManager._build_assistant_target_snapshot(
            "autonomous_proof_identification",
            "proof_id_001",
            (
                "USER PROMPT:\nProve the target theorem.\n\n"
                "THEOREM CANDIDATE:\ntheorem target : True\n\n"
                "YOUR TASK:\nIdentify a proof candidate."
            ),
        )

        self.assertEqual(snapshot.target_kind, "theorem_discovery")
        self.assertEqual(snapshot.imports, ["Mathlib"])

    async def test_outer_memory_guidance_forbids_mathematical_reframing(self) -> None:
        rendered = APIClientManager._append_assistant_memory_block(
            "USER PROMPT:\nImprove the customer support workflow.",
            "ASSISTANT RETRIEVED MEMORY SUPPORT",
        )

        self.assertIn("cannot redirect or mathematically reinterpret the user objective", rendered)
        self.assertIn("do not require mathematics or formal proof", rendered)

    async def test_support_pack_labels_records_and_limits_informal_applicability(self) -> None:
        rendered = AssistantProofPack(
            workflow_mode="aggregator",
            target_kind="brainstorm_context",
            target_hash="target",
            results=[_support()],
        ).to_memory_prompt_context()

        self.assertIn("These are Lean-verified theorem records", rendered)
        self.assertIn("do not override or mathematically reinterpret the user objective", rendered)
        self.assertIn("prove informal applicability", rendered)
        self.assertIn("Ignore unrelated records", rendered)

    async def test_aggregator_snapshot_extracts_shared_training_as_accepted_memory(self) -> None:
        snapshot = APIClientManager._build_assistant_target_snapshot(
            "aggregator_submitter_1",
            "agg_sub1_001",
            (
                "USER PROMPT:\nProve useful facts about True.\n\n"
                "[SHARED TRAINING]\nSubmission 1: a verified supporting idea.\nSubmission 2: another idea.\n\n"
                "[REJECTION LOG]\nSubmitter-private feedback that should not alter the shared target.\n\n"
                "YOUR TASK:\nGenerate a brainstorm submission."
            ),
        )

        self.assertIn("Submission 1: a verified supporting idea.", snapshot.accepted_memory_summary)
        self.assertIn("Submission 2: another idea.", snapshot.accepted_memory_summary)
        self.assertNotIn("Submitter-private feedback", snapshot.accepted_memory_summary)

    async def test_latest_pack_fallback_does_not_cross_unrelated_phase_families(self) -> None:
        pack = AssistantProofPack(
            workflow_mode="autonomous",
            target_kind="topic_context",
            target_hash="old_topic_target_hash",
            results=[_support()],
        )
        fake_assistant = _FakeAssistantCoordinator(pack)
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()

        messages, consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="autonomous_volume_organizer_001",
            role_id="autonomous_volume_organizer",
            role_config=ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
            messages=[{"role": "user", "content": "USER PROMPT:\nSynthesize the final answer."}],
            max_tokens=1000,
            tools=None,
            tool_choice=None,
        )

        self.assertEqual(len(fake_assistant.snapshots), 1)
        self.assertEqual(consumed_hash, "")
        self.assertNotIn("OPTIONAL ASSISTANT MEMORY CONTEXT", messages[0]["content"])

    @pytest.mark.asserts_law(
        "assistant.no_validator_injection",
        "prompt.validator_excludes_assistant_memory",
    )
    async def test_validator_and_critique_calls_do_not_schedule_or_receive_memory(self) -> None:
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        role_config = ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000)

        validator_messages = [{"role": "user", "content": "Validate the submission and respond as JSON."}]
        unchanged_validator, validator_consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="agg_val_001",
            role_id="aggregator_validator",
            role_config=role_config,
            messages=validator_messages,
            max_tokens=1000,
            tools=None,
            tool_choice=None,
        )
        critique_messages = [{"role": "user", "content": '{"critique_needed": true, "submission": ""}'}]
        unchanged_critique, critique_consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="critique_sub1_001",
            role_id="compiler_high_param",
            role_config=role_config,
            messages=critique_messages,
            max_tokens=1000,
            tools=None,
            tool_choice=None,
        )

        self.assertEqual(unchanged_validator, validator_messages)
        self.assertEqual(unchanged_critique, critique_messages)
        self.assertEqual(validator_consumed_hash, "")
        self.assertEqual(critique_consumed_hash, "")
        self.assertEqual(fake_assistant.snapshots, [])

    async def test_disabled_agent_memory_prevents_assistant_schedule(self) -> None:
        system_config.agent_conversation_memory_enabled = False
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        original_messages = [{"role": "user", "content": "USER PROMPT:\nTry a creative construction."}]

        messages, consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="comp_writer_001",
            role_id="compiler_writer",
            role_config=ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
            messages=original_messages,
            max_tokens=1000,
            tools=None,
            tool_choice=None,
        )

        self.assertEqual(messages, original_messages)
        self.assertEqual(consumed_hash, "")
        self.assertEqual(fake_assistant.snapshots, [])

    async def test_initial_tool_enabled_writer_call_can_receive_memory(self) -> None:
        pack = AssistantProofPack(
            workflow_mode="compiler",
            target_kind="writing_context",
            target_hash="old_writer_target_hash",
            results=[_support()],
        )
        fake_assistant = _FakeAssistantCoordinator(pack)
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        tools = [{"type": "function", "function": {"name": "wolfram_alpha_query", "parameters": {}}}]

        messages, consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="comp_writer_001",
            role_id="compiler_writer",
            role_config=ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
            messages=[
                {
                    "role": "user",
                    "content": "CURRENT DOCUMENT PROGRESS:\nBody draft.\n\nYOUR TASK:\nContinue construction.",
                }
            ],
            max_tokens=1000,
            tools=tools,
            tool_choice="auto",
        )

        self.assertEqual(len(fake_assistant.snapshots), 1)
        self.assertTrue(consumed_hash)
        self.assertIn("OPTIONAL ASSISTANT MEMORY CONTEXT", messages[0]["content"])

    async def test_multiturn_tool_protocol_conversation_stays_untouched(self) -> None:
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        tool_conversation = [
            {"role": "user", "content": "CURRENT DOCUMENT PROGRESS:\nBody draft."},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "wolfram_alpha_query", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "wolfram_alpha_query", "content": "{}"},
        ]

        messages, consumed_hash = await manager._maybe_add_assistant_memory_context(
            task_id="comp_writer_001",
            role_id="compiler_writer",
            role_config=ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
            messages=tool_conversation,
            max_tokens=1000,
            tools=[{"type": "function", "function": {"name": "wolfram_alpha_query", "parameters": {}}}],
            tool_choice="auto",
        )

        self.assertEqual(messages, tool_conversation)
        self.assertEqual(consumed_hash, "")
        self.assertEqual(fake_assistant.snapshots, [])

    async def test_prewarm_schedules_assistant_before_prompt_validation(self) -> None:
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        manager.configure_role(
            "compiler_writer",
            ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
        )

        target_hash = await manager.prewarm_assistant_memory_context(
            task_id="comp_writer_001",
            role_id="compiler_writer",
            prompt="CURRENT DOCUMENT PROGRESS:\nA large draft.\n\nYOUR TASK:\nContinue writing.",
        )

        self.assertTrue(target_hash)
        self.assertEqual(len(fake_assistant.snapshots), 1)
        self.assertEqual(fake_assistant.snapshots[0].target_kind, "writing_context")

    async def test_prewarm_can_override_child_aggregator_workflow_mode(self) -> None:
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        manager.configure_role(
            "aggregator_submitter_1",
            ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
        )

        target_hash = await manager.prewarm_assistant_memory_context(
            task_id="agg_sub1_001",
            role_id="aggregator_submitter_1",
            prompt="USER PROMPT:\nExplore a topic.\n\nYOUR TASK:\nGenerate a candidate.",
            workflow_mode_override="autonomous",
        )

        self.assertTrue(target_hash)
        self.assertEqual(len(fake_assistant.snapshots), 1)
        self.assertEqual(fake_assistant.snapshots[0].workflow_mode, "autonomous")
        self.assertEqual(fake_assistant.snapshots[0].target_kind, "brainstorm_context")

    async def test_meta_exploration_submitter_prompts_do_not_schedule_assistant(self) -> None:
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        manager.configure_role(
            "aggregator_submitter_1",
            ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
        )

        topic_hash = await manager.prewarm_assistant_memory_context(
            task_id="agg_sub1_001",
            role_id="aggregator_submitter_1",
            prompt="USER PROMPT:\n=== TOPIC EXPLORATION PHASE ===\nPropose one candidate.",
            workflow_mode_override="autonomous",
        )
        title_hash = await manager.prewarm_assistant_memory_context(
            task_id="agg_sub1_002",
            role_id="aggregator_submitter_1",
            prompt="USER PROMPT:\n=== PAPER TITLE EXPLORATION PHASE ===\nPropose one candidate title.",
            workflow_mode_override="autonomous",
        )

        self.assertEqual(topic_hash, "")
        self.assertEqual(title_hash, "")
        self.assertEqual(fake_assistant.snapshots, [])

    @pytest.mark.asserts_law(
        "assistant.no_validator_injection",
        "prompt.validator_excludes_assistant_memory",
    )
    async def test_prewarm_keeps_validator_excluded(self) -> None:
        fake_assistant = _FakeAssistantCoordinator()
        manager_module.assistant_proof_search_coordinator = fake_assistant
        manager = APIClientManager()
        manager.configure_role(
            "compiler_validator",
            ModelConfig(model_id="local-model", context_window=20000, max_output_tokens=1000),
        )

        target_hash = await manager.prewarm_assistant_memory_context(
            task_id="comp_val_001",
            role_id="compiler_validator",
            prompt="Validate the submission and respond as JSON.",
        )

        self.assertEqual(target_hash, "")
        self.assertEqual(fake_assistant.snapshots, [])


def _long_lean(name: str, lemma_count: int = 8) -> str:
    """A verified-style Lean file far longer than 1200 characters, main theorem last."""
    parts = ["import Mathlib", ""]
    for index in range(lemma_count):
        parts.append(
            f"lemma {name}_shift_{index} (a b : Nat) (h : a ≤ b) : a + {index} ≤ b + {index} := by\n"
            f"  have h1 : a + {index} ≤ b + {index} := by\n"
            "    apply Nat.add_le_add_right\n"
            "    exact h\n"
            f"  have h2 : a ≤ b + {index} := by\n"
            f"    exact Nat.le_trans h (Nat.le_add_right b {index})\n"
            "  exact h1\n"
        )
    parts.append(
        f"theorem {name}_main (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1 := by\n"
        "  have key : a + 1 ≤ b + 1 := by\n"
        f"    exact {name}_shift_1 a b h\n"
        "  exact key\n"
    )
    return "\n".join(parts)


def _long_support(name: str, lemma_count: int = 8) -> AssistantProofSupport:
    return AssistantProofSupport(
        search_id=f"manual:{name}",
        corpus="manual",
        corpus_scope="history",
        proof_id=f"proof_{name}",
        theorem_name=f"{name}_main",
        theorem_statement=f"theorem {name}_main (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1",
        lean_code=_long_lean(name, lemma_count),
    )


def _memory_margin(full_budget: int) -> int:
    """Tokens of a role's budget that Assistant memory always leaves free."""
    return max(
        APIClientManager.ASSISTANT_MEMORY_MIN_MARGIN_TOKENS,
        int(full_budget * APIClientManager.ASSISTANT_MEMORY_MARGIN_RATIO),
    )


def _full_budget_for_usable(usable: int) -> int:
    """The smallest role budget whose Assistant-usable part is exactly ``usable``."""
    full = usable + APIClientManager.ASSISTANT_MEMORY_MIN_MARGIN_TOKENS
    while full - _memory_margin(full) < usable:
        full += 1
    assert full - _memory_margin(full) == usable
    return full


class _FixedPackCoordinator:
    """Always serves one pack, so prompt sizes can be computed exactly."""

    def __init__(self, pack: AssistantProofPack) -> None:
        self.pack = pack
        self.snapshots = []

    def submit_target(self, snapshot):
        self.snapshots.append(snapshot)
        return self.pack.target_hash

    def get_latest_pack(self, target_hash=None):
        return self.pack


MEMORY_ROLE_ID = "aggregator_submitter_1"
MEMORY_TASK_ID = "agg_sub1_001"
MEMORY_PROMPT = "USER PROMPT:\nBound shifted sums.\n\nYOUR TASK:\nGenerate a brainstorm submission."
MEMORY_MAX_OUTPUT = 1000


class AssistantMemoryFitTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.old_memory_enabled = system_config.agent_conversation_memory_enabled
        self.old_assistant = manager_module.assistant_proof_search_coordinator
        self.old_retrieve = manager_module.retrieve_context_evidence
        system_config.agent_conversation_memory_enabled = True
        self.retrieval_calls = []
        self.retrieval_delay = 0.0
        self.evidence = "EVIDENCE: exact Nat.le_trans h (Nat.le_add_right b 2)"

        async def fake_retrieve(kind, text, budget_tokens, query):
            self.retrieval_calls.append((kind, text, budget_tokens, query))
            if self.retrieval_delay:
                await asyncio.sleep(self.retrieval_delay)
            return self.evidence

        manager_module.retrieve_context_evidence = fake_retrieve
        self.pack = AssistantProofPack(
            workflow_mode="aggregator",
            target_kind="brainstorm_context",
            target_hash="fit_target_hash",
            created_at="2026-11-20T00:00:00+00:00",
            query_summary="shifted sum bounds",
            results=[_long_support("alpha"), _long_support("beta"), _long_support("gamma")],
        )
        manager_module.assistant_proof_search_coordinator = _FixedPackCoordinator(self.pack)
        self.manager = APIClientManager()
        self.outlined_tokens = count_tokens(
            APIClientManager._append_assistant_memory_block(
                MEMORY_PROMPT, self.pack.to_memory_prompt_context()
            )
        )
        self.listing_tokens = count_tokens(
            APIClientManager._append_assistant_memory_block(
                MEMORY_PROMPT, self.pack.to_memory_prompt_context(listing_only=True)
            )
        )

    async def asyncTearDown(self) -> None:
        system_config.agent_conversation_memory_enabled = self.old_memory_enabled
        manager_module.assistant_proof_search_coordinator = self.old_assistant
        manager_module.retrieve_context_evidence = self.old_retrieve

    def _config_for_full_budget(self, full_budget: int) -> ModelConfig:
        """A role config whose whole prompt budget is exactly ``full_budget`` tokens."""
        config = ModelConfig(
            model_id="local-model",
            context_window=full_budget + MEMORY_MAX_OUTPUT + rag_config.context_buffer_tokens,
            max_output_tokens=MEMORY_MAX_OUTPUT,
        )
        self.assertEqual(
            self.manager._role_input_budget(config, MEMORY_MAX_OUTPUT, MEMORY_ROLE_ID), full_budget
        )
        return config

    def _config_for_budget(self, budget: int) -> ModelConfig:
        """A role config leaving exactly ``budget`` tokens usable by Assistant memory.

        Assistant memory never uses the safety margin at the end of a role's budget.
        """
        return self._config_for_full_budget(_full_budget_for_usable(budget))

    async def _inject(self, config: ModelConfig, prompt: str = MEMORY_PROMPT):
        return await self.manager._maybe_add_assistant_memory_context(
            task_id=MEMORY_TASK_ID,
            role_id=MEMORY_ROLE_ID,
            role_config=config,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MEMORY_MAX_OUTPUT,
            tools=None,
            tool_choice=None,
        )

    def _retrieval_config(self, room: int = 1000) -> ModelConfig:
        """A budget too small for the outlines, leaving ``room`` tokens for retrieval."""
        budget = self.listing_tokens + 200 + room
        self.assertGreater(self.outlined_tokens, budget)
        return self._config_for_budget(budget)

    async def test_long_supports_appear_as_outlines_and_are_never_cut(self) -> None:
        messages, consumed_hash = await self._inject(ModelConfig(
            model_id="local-model", context_window=40000, max_output_tokens=MEMORY_MAX_OUTPUT
        ))

        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertIn(PROOF_OUTLINE_NOTICE, content)
        for name in ("alpha", "beta", "gamma"):
            code = _long_lean(name)
            self.assertGreater(len(code), 1200)
            handle = proof_handle(code.strip())
            self.assertIn(f"{name}_main (id {handle})", content)
            self.assertIn(outline_start_line(handle), content)
            self.assertIn(entry_end_marker(handle), content)
            # The main theorem sits past the first 1200 characters of the file and
            # is still shown, as is the last helper lemma.
            self.assertGreater(code.index(f"theorem {name}_main"), 1200)
            self.assertIn(
                f"theorem {name}_main (a b : Nat) (h : a ≤ b) : a + 1 ≤ b + 1 := by\n"
                "  have key : a + 1 ≤ b + 1 := by sorry  -- hidden\n"
                "  exact key",
                content,
            )
            self.assertIn(f"lemma {name}_shift_7 (a b : Nat)", content)
        self.assertNotIn("Nat.le_trans", content)
        # The notice explains the `…` mark; no proof text is cut off with one.
        self.assertNotIn("…", content.replace(PROOF_OUTLINE_NOTICE, ""))
        self.assertEqual(self.retrieval_calls, [])

    async def test_when_outlines_do_not_fit_the_code_moves_to_retrieval_beside_a_listing(self) -> None:
        room = 1000
        budget = self.listing_tokens + 200 + room
        self.assertGreater(self.outlined_tokens, budget)

        messages, consumed_hash = await self._inject(self._config_for_budget(budget))

        self.assertEqual(len(self.retrieval_calls), 1)
        kind, source_text, requested_room, query = self.retrieval_calls[0]
        self.assertEqual(kind, "assistant")
        for name in ("alpha", "beta", "gamma"):
            self.assertIn(_long_lean(name).strip(), source_text)
        self.assertEqual(requested_room, room)
        self.assertLessEqual(requested_room, RETRIEVAL_EVIDENCE_TOKENS)
        self.assertEqual(query, "shifted sum bounds")

        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertLessEqual(count_tokens(content), budget)
        self.assertEqual(content.count("Lean 4 code: hidden for the prompt budget."), 3)
        self.assertIn("Most relevant excerpts:", content)
        self.assertIn(self.evidence, content)
        self.assertNotIn("Outline of proof", content)
        self.assertEqual(len(offered_handles(content)), 3)

    async def test_retrieval_room_never_exceeds_the_evidence_reserve(self) -> None:
        pack = self.pack.model_copy(
            update={
                "results": [
                    _long_support(name, lemma_count=12)
                    for name in ("a1", "a2", "a3", "a4", "a5", "a6", "a7")
                ]
            }
        )
        manager_module.assistant_proof_search_coordinator = _FixedPackCoordinator(pack)
        listing_tokens = count_tokens(
            APIClientManager._append_assistant_memory_block(
                MEMORY_PROMPT, pack.to_memory_prompt_context(listing_only=True)
            )
        )
        outlined_tokens = count_tokens(
            APIClientManager._append_assistant_memory_block(MEMORY_PROMPT, pack.to_memory_prompt_context())
        )
        budget = outlined_tokens - 1
        self.assertGreater(budget - listing_tokens - 200, RETRIEVAL_EVIDENCE_TOKENS)

        await self._inject(self._config_for_budget(budget))

        self.assertEqual(len(self.retrieval_calls), 1)
        self.assertEqual(self.retrieval_calls[0][2], RETRIEVAL_EVIDENCE_TOKENS)

    async def test_empty_retrieval_falls_back_to_the_listing_alone(self) -> None:
        self.evidence = ""
        budget = self.listing_tokens + 200 + 1000
        self.assertGreater(self.outlined_tokens, budget)

        messages, consumed_hash = await self._inject(self._config_for_budget(budget))

        self.assertEqual(len(self.retrieval_calls), 1)
        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertEqual(content.count("Lean 4 code: hidden for the prompt budget."), 3)
        self.assertNotIn("Most relevant excerpts", content)
        self.assertNotIn("Outline of proof", content)
        self.assertIn(PROOF_OUTLINE_NOTICE, content)
        self.assertEqual(count_tokens(content), self.listing_tokens)

    async def test_memory_is_left_out_when_even_the_listing_does_not_fit(self) -> None:
        original = [{"role": "user", "content": MEMORY_PROMPT}]

        messages, consumed_hash = await self._inject(self._config_for_budget(self.listing_tokens - 1))

        self.assertEqual(messages, original)
        self.assertEqual(consumed_hash, "")
        self.assertEqual(self.retrieval_calls, [])

    async def test_too_little_room_skips_retrieval_and_keeps_the_listing(self) -> None:
        minimum = APIClientManager.ASSISTANT_MEMORY_MIN_RETRIEVAL_TOKENS
        budget = self.listing_tokens + 200 + minimum - 1
        self.assertGreater(self.outlined_tokens, budget)

        messages, consumed_hash = await self._inject(self._config_for_budget(budget))

        self.assertEqual(self.retrieval_calls, [])
        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertEqual(content.count("Lean 4 code: hidden for the prompt budget."), 3)
        self.assertNotIn("Most relevant excerpts", content)

    async def test_retrieval_at_exactly_the_minimum_room_is_tried(self) -> None:
        minimum = APIClientManager.ASSISTANT_MEMORY_MIN_RETRIEVAL_TOKENS
        budget = self.listing_tokens + 200 + minimum
        self.assertGreater(self.outlined_tokens, budget)

        await self._inject(self._config_for_budget(budget))

        self.assertEqual(len(self.retrieval_calls), 1)
        self.assertEqual(self.retrieval_calls[0][2], minimum)

    async def test_outlines_never_fill_the_safety_margin_of_the_budget(self) -> None:
        # The outlines fit the role's whole budget, but not once the margin is kept free.
        full_budget = self.outlined_tokens
        messages, consumed_hash = await self._inject(self._config_for_full_budget(full_budget))

        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertNotIn("Outline of proof", content)
        self.assertEqual(content.count("Lean 4 code: hidden for the prompt budget."), 3)
        self.assertLessEqual(count_tokens(content), full_budget - _memory_margin(full_budget))
        self.assertEqual(_memory_margin(full_budget), APIClientManager.ASSISTANT_MEMORY_MIN_MARGIN_TOKENS)

        # With the margin left free on top, the outlines are kept.
        messages, _ = await self._inject(self._config_for_budget(self.outlined_tokens))
        self.assertIn("Outline of proof", messages[0]["content"])

    async def test_large_budgets_keep_five_percent_free(self) -> None:
        prompt = MEMORY_PROMPT + "\n\nCURRENT DRAFT:\n" + ("Shifted sums bound each other. " * 4000)
        outlined_tokens = count_tokens(
            APIClientManager._append_assistant_memory_block(prompt, self.pack.to_memory_prompt_context())
        )
        # A minimum-sized margin would leave room for the outlines; five percent does not.
        full_budget = outlined_tokens + APIClientManager.ASSISTANT_MEMORY_MIN_MARGIN_TOKENS + 100
        self.assertGreater(_memory_margin(full_budget), full_budget - outlined_tokens)

        messages, consumed_hash = await self._inject(self._config_for_full_budget(full_budget), prompt)

        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertNotIn("Outline of proof", content)
        self.assertLessEqual(count_tokens(content), full_budget - _memory_margin(full_budget))

    async def test_retrieved_excerpts_are_reused_while_the_pack_is_current(self) -> None:
        config = self._retrieval_config(room=1000)

        first, _ = await self._inject(config)
        second, _ = await self._inject(config)

        self.assertEqual(len(self.retrieval_calls), 1)
        self.assertIn(self.evidence, first[0]["content"])
        self.assertEqual(first, second)

        # A smaller room reuses the excerpts when they still fit it.
        third, _ = await self._inject(self._retrieval_config(room=400))
        self.assertEqual(len(self.retrieval_calls), 1)
        self.assertIn(self.evidence, third[0]["content"])

    async def test_a_new_pack_retrieves_its_own_excerpts(self) -> None:
        config = self._retrieval_config()
        await self._inject(config)
        newer = self.pack.model_copy(update={"created_at": "2026-11-20T00:05:00+00:00"})
        manager_module.assistant_proof_search_coordinator = _FixedPackCoordinator(newer)

        await self._inject(config)

        self.assertEqual(len(self.retrieval_calls), 2)

    async def test_cached_excerpts_too_large_for_a_smaller_room_are_retrieved_again(self) -> None:
        self.evidence = "EVIDENCE: " + " ".join(f"bound_{index} holds" for index in range(200))
        evidence_tokens = count_tokens(self.evidence)
        self.assertGreater(evidence_tokens, 400)
        self.assertLess(evidence_tokens + 100, 1000)

        first, _ = await self._inject(self._retrieval_config(room=1000))
        self.assertIn(self.evidence, first[0]["content"])

        second, _ = await self._inject(self._retrieval_config(room=400))

        self.assertEqual([call[2] for call in self.retrieval_calls], [1000, 400])
        self.assertNotIn(self.evidence, second[0]["content"])
        self.assertEqual(second[0]["content"].count("Lean 4 code: hidden for the prompt budget."), 3)

    async def test_parallel_calls_share_one_retrieval(self) -> None:
        self.retrieval_delay = 0.05
        config = self._retrieval_config()

        results = await asyncio.gather(self._inject(config), self._inject(config))

        self.assertEqual(len(self.retrieval_calls), 1)
        for messages, consumed_hash in results:
            self.assertEqual(consumed_hash, "fit_target_hash")
            self.assertIn(self.evidence, messages[0]["content"])

    async def test_a_slow_retrieval_gives_way_to_the_listing(self) -> None:
        self.retrieval_delay = 5.0
        config = self._retrieval_config()

        with mock.patch.object(APIClientManager, "ASSISTANT_MEMORY_RETRIEVAL_TIMEOUT_SECONDS", 0.05):
            messages, consumed_hash = await self._inject(config)

        self.assertEqual(len(self.retrieval_calls), 1)
        content = messages[0]["content"]
        self.assertEqual(consumed_hash, "fit_target_hash")
        self.assertEqual(content.count("Lean 4 code: hidden for the prompt budget."), 3)
        self.assertNotIn("Most relevant excerpts", content)
        self.assertEqual(count_tokens(content), self.listing_tokens)

        # A slow retrieval is not retried for this pack for a while: the next
        # call uses the listing at once.
        self.retrieval_delay = 0.0
        messages, _ = await self._inject(config)
        self.assertEqual(len(self.retrieval_calls), 1)
        self.assertNotIn(self.evidence, messages[0]["content"])

        # Once that while has passed, retrieval is tried again.
        with mock.patch.object(APIClientManager, "ASSISTANT_MEMORY_RETRIEVAL_FAILURE_SECONDS", 0.0):
            messages, _ = await self._inject(config)
        self.assertEqual(len(self.retrieval_calls), 2)
        self.assertIn(self.evidence, messages[0]["content"])


class _ReusablePackCoordinator:
    def __init__(self, pack: AssistantProofPack) -> None:
        self.pack = pack

    def get_latest_reusable_pack(self, *, requesting_run_id: str = ""):
        return self.pack


class FormalizationAssistantFitTests(unittest.TestCase):
    def setUp(self) -> None:
        pack = AssistantProofPack(
            workflow_mode="autonomous",
            target_kind="proof_candidate",
            target_hash="formalization_target",
            results=[_long_support("delta")],
        )
        with mock.patch.object(
            formalization, "assistant_proof_search_coordinator", _ReusablePackCoordinator(pack)
        ):
            target_hash, self.context, records = formalization._latest_assistant_pack_for_lean_attempts()
        self.addCleanup(formalization._ASSISTANT_LISTING_FORMS.pop, self.context, None)
        self.assertEqual(target_hash, "formalization_target")
        self.assertEqual(records[0]["proof_id"], "proof_delta")
        self.handle = proof_handle(_long_lean("delta").strip())
        self.agent = formalization.ProofFormalizationAgent(
            model_id="fake-model", context_window=32000, max_output_tokens=2000, role_id="fit-proof-role"
        )

    @staticmethod
    def _builder(*, source_excerpt, retrieved_proofs_context):
        return f"TASK\n{source_excerpt}\n{retrieved_proofs_context}\nSCHEMA"

    def _fit(self, budget: int, context: str) -> str:
        with mock.patch.object(formalization, "count_tokens", len), mock.patch.object(
            type(formalization.rag_config), "get_available_input_tokens", lambda self, *args: budget
        ):
            fitted = self.agent._fit_prompt_to_context(
                self._builder,
                min_excerpt_length=0,
                source_excerpt="",
                retrieved_proofs_context=context,
            )
        return fitted[0]

    def test_outlined_pack_is_kept_when_it_fits(self) -> None:
        full_prompt = self._builder(source_excerpt="", retrieved_proofs_context=self.context)
        prompt = self._fit(len(full_prompt), self.context)
        self.assertEqual(prompt, full_prompt)
        self.assertIn(outline_start_line(self.handle), prompt)

    def test_listing_form_is_tried_before_the_pack_is_left_out(self) -> None:
        full_prompt = self._builder(source_excerpt="", retrieved_proofs_context=self.context)
        prompt = self._fit(len(full_prompt) - 1, self.context)

        self.assertIn("ASSISTANT RETRIEVED PROOF SUPPORT", prompt)
        self.assertIn("Lean 4 code: hidden for the prompt budget.", prompt)
        self.assertIn(entry_end_marker(self.handle), prompt)
        self.assertIn(PROOF_OUTLINE_NOTICE, prompt)
        self.assertNotIn(outline_start_line(self.handle), prompt)
        self.assertNotIn(formalization._PROOF_SEARCH_CONTEXT_OMITTED, prompt)
        self.assertLess(len(prompt), len(full_prompt))

    def test_pack_is_left_out_when_even_the_listing_does_not_fit(self) -> None:
        listing = formalization._ASSISTANT_LISTING_FORMS[self.context]
        listing_prompt = self._builder(source_excerpt="", retrieved_proofs_context=listing)
        prompt = self._fit(len(listing_prompt) - 1, self.context)

        self.assertIn(formalization._PROOF_SEARCH_CONTEXT_OMITTED, prompt)
        self.assertNotIn("ASSISTANT RETRIEVED PROOF SUPPORT", prompt)

    def test_unknown_context_goes_straight_to_omitted(self) -> None:
        other = "Some other proof-search context " * 20
        full_prompt = self._builder(source_excerpt="", retrieved_proofs_context=other)
        prompt = self._fit(len(full_prompt) - 1, other)

        self.assertIn(formalization._PROOF_SEARCH_CONTEXT_OMITTED, prompt)
        self.assertNotIn("Some other proof-search context", prompt)


class FormalizationAttestationTests(unittest.IsolatedAsyncioTestCase):
    """Only SyntheticLib4 supports shown in full count as model-visible code."""

    def setUp(self) -> None:
        self.agent = formalization.ProofFormalizationAgent(
            model_id="fake-model", context_window=32000, max_output_tokens=2000, role_id="attest-proof-role"
        )
        self.candidate = ProofCandidate(
            theorem_id="candidate_001",
            statement="theorem target : True",
            formal_sketch="Prove True.",
            expected_novelty_tier="novel_formulation",
            prompt_relevance_rationale="Relevant to the prompt.",
            novelty_rationale="A test target.",
            why_not_standard_known_result="Fixture-only test.",
        )
        self.outlined = _long_support("epsilon").model_copy(
            update={
                "corpus": "syntheticlib4",
                "fingerprint": "sl4_outlined",
                "theorem_statement_hash": "outlined_stmt",
                "lean_code_hash": "outlined_code",
            }
        )
        self.whole = _support().model_copy(
            update={
                "corpus": "syntheticlib4",
                "fingerprint": "sl4_whole",
                "theorem_statement_hash": "whole_stmt",
                "lean_code_hash": "whole_code",
            }
        )
        self.assertTrue(self.outlined.outline()[1])
        self.assertFalse(self.whole.outline()[1])

    async def _attest(self, *supports: AssistantProofSupport) -> list[dict]:
        calls: list[dict] = []

        async def fake_execute(arguments):
            calls.append(arguments)
            return {"success": True, "usage_attestation": {"persisted": True}}

        with mock.patch.object(formalization, "execute_search_lean_proofs", fake_execute):
            await self.agent._record_syntheticlib4_context_exposure(
                [support.model_dump(mode="json") for support in supports],
                theorem_candidate=self.candidate,
                lean_code="theorem target : True := by\n  trivial\n",
            )
        return calls

    async def test_outlined_supports_are_not_attested(self) -> None:
        calls = await self._attest(self.outlined, self.whole)

        self.assertEqual(len(calls), 1)
        attestation = calls[0]["usage_attestation"]
        self.assertEqual(attestation["usage_type"], "model_visible_context")
        self.assertFalse(attestation["entire_code_used"])
        self.assertEqual(
            attestation["used_proofs"],
            [
                {
                    "fingerprint": "sl4_whole",
                    "theorem_statement_hash": "whole_stmt",
                    "lean_code_hash": "whole_code",
                }
            ],
        )

    async def test_nothing_is_attested_when_every_support_was_outlined(self) -> None:
        self.assertEqual(await self._attest(self.outlined), [])
