"""Proof checks on one session's proof-library collection (`proof_set` sources).

The historical Proof Library can start a proof check whose only source is one
session's verified proofs in the selected novelty category, as
``{session_id}:{category}``. No brainstorm or paper text joins them, nothing is
appended to a source file, and the user prompt carries no proofs list.
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase, mock

from fastapi import HTTPException

from backend.api.routes import proofs as proofs_route
from backend.autonomous.agents.proof_pruning_agent import proof_run_role_suffix
from backend.shared.config import system_config
from backend.shared.master_proof_context import kind_for_source_type
from backend.shared.models import (
    ProofCheckRequest,
    ProofRecord,
    ProofRoleConfigSnapshot,
    ProofRunSnapshot,
    ProofRuntimeConfigSnapshot,
)


def _proof(proof_id: str, *, novel: bool, tier: str, **extra) -> ProofRecord:
    name = f"{proof_id}_thm"
    return ProofRecord(
        proof_id=proof_id,
        theorem_statement=f"Statement of {proof_id}",
        theorem_name=name,
        source_type="brainstorm",
        source_id="topic_001",
        source_title="Topic",
        lean_code=f"theorem {name} : True := by trivial",
        novel=novel,
        novelty_tier=tier,
        run_id="old_sess",
        user_prompt="Prompt recorded on the proof",
        **extra,
    )


def _pruned_for(run_id: str) -> dict:
    return {
        "live_context_status": "pruned",
        "live_context_owner_run_id": run_id,
        "live_context_pruned_at": datetime.now(),
        "live_context_pruned_by": "user",
    }


class ProofSetSourceIdTests(TestCase):
    def test_composite_ids_with_known_categories_are_accepted(self) -> None:
        for category in ("novel", "duplicate_novel", "not_novel", "all"):
            with self.subTest(category=category):
                self.assertEqual(
                    proofs_route._validate_proof_run_source_id("proof_set", f"sess:{category}"),
                    f"sess:{category}",
                )
        self.assertEqual(
            proofs_route._validate_proof_run_source_id("proof_set", "legacy:novel"),
            "legacy:novel",
        )

    def test_plain_unknown_or_unsafe_ids_are_rejected(self) -> None:
        for source_id in ("novel", "sess:bogus", "sess:", ":novel", "..:novel", "a/b:all"):
            with self.subTest(source_id=source_id):
                with self.assertRaises(ValueError):
                    proofs_route._validate_proof_run_source_id("proof_set", source_id)

    def test_request_and_snapshot_models_accept_proof_set(self) -> None:
        request = ProofCheckRequest(source_type="proof_set", source_id="sess:all")
        self.assertEqual(proofs_route._session_source_parts(request), ("sess", "all"))
        binding = proofs_route._session_binding_for_request(request)
        self.assertEqual(binding.pinned_session_id, "")
        self.assertEqual(binding.run_session_id, "sess")
        ProofRunSnapshot(
            proof_run_id="run",
            run_mode="one_round",
            scope="autonomous",
            source_type="proof_set",
            source_id="sess:all",
            proof_store_id="store",
            run_id="sess",
            lifecycle_generation=1,
            status="running",
        )

    def test_proof_set_source_is_proof_context(self) -> None:
        self.assertEqual(kind_for_source_type("proof_set"), "proofs")
        self.assertEqual(kind_for_source_type("paper"), "papers")
        self.assertEqual(kind_for_source_type("brainstorm"), "brainstorms")


class ProofSetSourceResolutionTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.sessions_root = Path(self._tmp.name) / "auto_sessions"
        self.session_dir = self.sessions_root / "old_sess"
        (self.session_dir / "proofs").mkdir(parents=True)
        (self.session_dir / "session_metadata.json").write_bytes(
            json.dumps({"session_id": "old_sess", "user_research_prompt": "Prompt of old_sess"}).encode(
                "utf-8"
            )
        )
        self._patches = [
            mock.patch.object(
                proofs_route.system_config, "auto_sessions_base_dir", str(self.sessions_root)
            ),
            mock.patch.object(
                proofs_route,
                "session_manager",
                mock.Mock(is_session_active=True, session_id="new_sess"),
            ),
        ]
        for patcher in self._patches:
            patcher.start()
        database = proofs_route._history_proof_database_for_session(
            "old_sess", run_session_id="old_sess"
        )
        await database.initialize()
        for record in (
            _proof("proof_novel", novel=True, tier="mathematical_discovery"),
            _proof("proof_known", novel=False, tier="not_novel"),
            _proof("proof_dup", novel=True, tier="duplicate_novel"),
            _proof(
                "proof_pruned",
                novel=True,
                tier="novel_variant",
                **_pruned_for("old_sess"),
            ),
        ):
            await database.add_proof_occurrence(record)
        self.database = database

    async def asyncTearDown(self) -> None:
        for patcher in reversed(self._patches):
            patcher.stop()
        self._tmp.cleanup()

    async def _resolve(self, source_id: str):
        request = ProofCheckRequest(source_type="proof_set", source_id=source_id)
        binding = proofs_route._session_binding_for_request(request)
        return await proofs_route._resolve_proof_source_adapter(request, binding=binding)

    async def test_novel_collection_holds_only_active_novel_proofs(self) -> None:
        adapter = await self._resolve("old_sess:novel")

        self.assertIn("Statement of proof_novel", adapter.source_content)
        for excluded in ("proof_known", "proof_dup", "proof_pruned"):
            self.assertNotIn(f"Statement of {excluded}", adapter.source_content)
        self.assertEqual(adapter.source_id, "novel")
        self.assertEqual(adapter.source_title, "Novel verified proofs")
        self.assertIs(adapter.proof_database, self.database)
        self.assertTrue(adapter.proof_store_id.startswith("autonomous:session:old_sess:"))
        self.assertEqual(adapter.scope, proofs_route.PROOF_SCOPE_AUTONOMOUS)
        self.assertTrue(adapter.writable)
        self.assertFalse(adapter.append_to_source)
        self.assertIsNone(adapter.append_proof_callback)
        self.assertIsNone(adapter.source_path)
        self.assertTrue(adapter.isolated_proof_context)

    async def test_categories_select_matching_proofs(self) -> None:
        expected = {
            "not_novel": {"proof_known"},
            "duplicate_novel": {"proof_dup"},
            "all": {"proof_novel", "proof_known", "proof_dup"},
        }
        for category, included in expected.items():
            with self.subTest(category=category):
                adapter = await self._resolve(f"old_sess:{category}")
                for proof_id in ("proof_novel", "proof_known", "proof_dup", "proof_pruned"):
                    shown = f"Statement of {proof_id}" in adapter.source_content
                    self.assertEqual(shown, proof_id in included, proof_id)

    async def test_user_prompt_is_the_session_prompt_without_proofs_list(self) -> None:
        adapter = await self._resolve("old_sess:not_novel")

        self.assertEqual(adapter.user_prompt, "Prompt of old_sess")
        self.assertEqual(adapter.canonical_user_prompt, "Prompt of old_sess")
        self.assertNotIn("VERIFIED NOVEL MATHEMATICAL PROOFS", adapter.user_prompt)

    async def test_unknown_session_or_category_is_404(self) -> None:
        for source_id, detail in (
            ("missing_sess:novel", "Research session not found"),
            ("old_sess:bogus", "Proof collection not found"),
        ):
            with self.subTest(source_id=source_id):
                with self.assertRaises(HTTPException) as caught:
                    await self._resolve(source_id)
                self.assertEqual(caught.exception.status_code, 404)
                self.assertEqual(caught.exception.detail, detail)

    async def test_collection_with_only_pruned_proofs_is_404(self) -> None:
        (self.sessions_root / "empty_sess" / "proofs").mkdir(parents=True)
        database = proofs_route._history_proof_database_for_session(
            "empty_sess", run_session_id="empty_sess"
        )
        await database.initialize()
        await database.add_proof_occurrence(
            _proof(
                "proof_only_pruned",
                novel=True,
                tier="novel_variant",
                **_pruned_for("empty_sess"),
            )
        )
        with self.assertRaises(HTTPException) as caught:
            await self._resolve("empty_sess:novel")
        self.assertEqual(caught.exception.status_code, 404)
        self.assertEqual(caught.exception.detail, "No verified proofs in this collection")

    async def test_plain_proof_set_id_is_rejected(self) -> None:
        with self.assertRaises(HTTPException) as caught:
            await self._resolve("novel")
        self.assertEqual(caught.exception.status_code, 404)

    async def test_check_runs_without_assistant_memory_or_proofs_list(self) -> None:
        stage_calls = []
        assistant_targets = []

        class FakeAssistantCoordinator:
            def submit_target(self, snapshot):
                assistant_targets.append(snapshot)
                return snapshot.stable_hash()

            async def stop_all(self, **_kwargs):
                return None

        manual_role_ids = proofs_route._manual_proof_role_ids(
            "proof_set", "legacy-manual-proof-check"
        )
        router = proofs_route.api_client_manager
        identification_role = f"{manual_role_ids[0]}_attempt_1"
        prune_proposer_role = (
            "autonomous_proof_prune_proposer_"
            f"{proof_run_role_suffix('manual', 'legacy-manual-proof-check')}"
        )
        router_blocked_during_run = []

        class FakeStage:
            async def run_manual(self, **kwargs):
                stage_calls.append(kwargs)
                router_blocked_during_run.extend(
                    router._assistant_memory_blocked_for_role(
                        role_id, "proof_task_001", "Prove something."
                    )
                    for role_id in (identification_role, prune_proposer_role)
                )
                raise RuntimeError("stop after the first stage call")

        role = ProofRoleConfigSnapshot(
            provider="openrouter",
            model_id="proof-model",
            context_window=4096,
            max_output_tokens=512,
        )
        runtime_snapshot = ProofRuntimeConfigSnapshot(
            brainstorm=role, paper=role, validator=role, assistant=role
        )

        async def fake_runtime_snapshot(request=None):
            return runtime_snapshot

        async def fake_broadcast(_event, _payload):
            return None

        with (
            mock.patch.object(system_config, "agent_conversation_memory_enabled", True),
            mock.patch.object(
                proofs_route, "assistant_proof_search_coordinator", FakeAssistantCoordinator()
            ),
            mock.patch.object(proofs_route, "_get_runtime_snapshot", new=fake_runtime_snapshot),
            mock.patch.object(proofs_route, "websocket") as websocket_mock,
            mock.patch.object(
                proofs_route.autonomous_coordinator, "_proof_verification_stage", FakeStage()
            ),
            mock.patch.object(
                proofs_route.ProofVerificationStage, "release_source", new=mock.AsyncMock()
            ),
        ):
            websocket_mock.broadcast_event = fake_broadcast
            await proofs_route._run_manual_proof_check(
                ProofCheckRequest(source_type="proof_set", source_id="old_sess:novel"),
                ("manual_proof_check", "proof-set"),
            )

        self.assertEqual(assistant_targets, [])
        # The router keeps Assistant memory out of this run's own calls, then
        # lets those role IDs receive it again once the run ends.
        self.assertEqual(router_blocked_during_run, [True, True])
        for role_id in (identification_role, prune_proposer_role):
            self.assertFalse(
                router._assistant_memory_blocked_for_role(
                    role_id, "proof_task_001", "Prove something."
                )
            )
        self.assertEqual(len(stage_calls), 1)
        call = stage_calls[0]
        self.assertFalse(call["inject_proof_library"])
        self.assertFalse(call["append_to_source"])
        self.assertIsNone(call["append_proof_callback"])
        self.assertEqual(call["source_type"], "proof_set")
        self.assertEqual(call["source_id"], "novel")
        self.assertIn("Statement of proof_novel", call["content"])
        self.assertEqual(call["user_prompt"], "Prompt of old_sess")
