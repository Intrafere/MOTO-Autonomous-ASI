"""Proof checks on an Autonomous session keep that session after a new one starts.

A 24/7 Director episode retires the old session and starts a new one whose topic
and paper IDs restart at ``topic_001`` / ``paper_001``. Checks on the old
episode's brainstorms use ``{session_id}:{topic_id}``; a check queued on a plain
current-session source is pinned to the session active when it was queued.
"""

import asyncio
import json
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase, mock

from fastapi import HTTPException

from backend.api.routes import proofs as proofs_route
from backend.autonomous.memory.brainstorm_memory import BrainstormMemory
from backend.shared.models import ProofCheckRequest, ProofRecord


async def _make_session_brainstorm(
    sessions_root: Path,
    session_id: str,
    topic_id: str,
    body: str,
    *,
    prompt: str = "",
) -> Path:
    session_dir = sessions_root / session_id
    brainstorms_dir = session_dir / "brainstorms"
    brainstorms_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "session_metadata.json").write_bytes(
        json.dumps(
            {"session_id": session_id, "user_research_prompt": prompt or f"Prompt of {session_id}"}
        ).encode("utf-8")
    )
    memory = BrainstormMemory()
    memory._base_dir = brainstorms_dir
    await memory.create_brainstorm(topic_id, f"Topic {topic_id} of {session_id}")
    await memory.add_submission(topic_id, body, 1)
    return Path(memory.get_database_path(topic_id))


def _active_session_manager(session_id: str) -> mock.Mock:
    return mock.Mock(is_session_active=bool(session_id), session_id=session_id)


class ValidateSourceIdTests(TestCase):
    def test_brainstorm_composite_is_accepted(self) -> None:
        self.assertEqual(
            proofs_route._validate_proof_run_source_id("brainstorm", "sess:topic_001"),
            "sess:topic_001",
        )

    def test_paper_composite_still_accepted(self) -> None:
        self.assertEqual(
            proofs_route._validate_proof_run_source_id("paper", "sess:paper_001"),
            "sess:paper_001",
        )

    def test_path_unsafe_parts_are_rejected(self) -> None:
        for source_id in ("..:topic_001", "sess:..", "sess:a/b", "a\\b:topic_001", ":topic_001", "sess:"):
            with self.subTest(source_id=source_id):
                with self.assertRaises(ValueError):
                    proofs_route._validate_proof_run_source_id("brainstorm", source_id)


class PinnedSessionForRequestTests(TestCase):
    def test_composite_and_manual_sources_are_not_pinned(self) -> None:
        requests = (
            ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001"),
            ProofCheckRequest(source_type="paper", source_id="old_sess:paper_001"),
            ProofCheckRequest(
                source_type="brainstorm",
                source_id=proofs_route.MANUAL_AGGREGATOR_SOURCE_ID,
            ),
            ProofCheckRequest(
                source_type="paper",
                source_id=proofs_route.MANUAL_COMPILER_CURRENT_SOURCE_ID,
            ),
        )
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            for request in requests:
                with self.subTest(source_id=request.source_id):
                    binding = proofs_route._session_binding_for_request(request)
                    self.assertEqual(binding.pinned_session_id, "")

    def test_plain_autonomous_source_is_pinned_to_active_session(self) -> None:
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            for source_type, source_id in (("brainstorm", "topic_001"), ("paper", "paper_001")):
                request = ProofCheckRequest(source_type=source_type, source_id=source_id)
                binding = proofs_route._session_binding_for_request(request)
                self.assertEqual(binding.pinned_session_id, "new_sess")
                self.assertEqual(binding.run_session_id, "new_sess")

    def test_no_active_session_means_no_pin(self) -> None:
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("")):
            request = ProofCheckRequest(source_type="brainstorm", source_id="topic_001")
            binding = proofs_route._session_binding_for_request(request)
            self.assertEqual(binding.pinned_session_id, "")
            self.assertIsNone(binding.run_session_id)

    def test_composite_source_run_is_its_session_active_or_not(self) -> None:
        """The check shares its session's run, as that session's proof routes use."""
        for source_type, source_id in (
            ("brainstorm", "old_sess:topic_001"),
            ("paper", "old_sess:paper_001"),
        ):
            request = ProofCheckRequest(source_type=source_type, source_id=source_id)
            for active in ("old_sess", "new_sess", ""):
                with self.subTest(source_id=source_id, active=active):
                    with mock.patch.object(
                        proofs_route, "session_manager", _active_session_manager(active)
                    ):
                        binding = proofs_route._session_binding_for_request(request)
                    self.assertEqual(binding.run_session_id, "old_sess")
                    self.assertEqual(binding.pinned_session_id, "")
        legacy = ProofCheckRequest(source_type="brainstorm", source_id="legacy:topic_001")
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            self.assertEqual(proofs_route._session_binding_for_request(legacy).run_session_id, "")

    def test_only_checks_on_the_active_session_read_its_solution_path(self) -> None:
        old = ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001")
        plain = ProofCheckRequest(source_type="brainstorm", source_id="topic_001")
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("old_sess")):
            plain_binding = proofs_route._session_binding_for_request(plain)
            self.assertTrue(proofs_route._check_uses_active_solution_path(old, plain_binding))
            self.assertTrue(proofs_route._check_uses_active_solution_path(plain, plain_binding))
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            self.assertFalse(proofs_route._check_uses_active_solution_path(old, plain_binding))
            self.assertFalse(proofs_route._check_uses_active_solution_path(plain, plain_binding))
        manual = ProofCheckRequest(
            source_type="brainstorm", source_id=proofs_route.MANUAL_AGGREGATOR_SOURCE_ID
        )
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            self.assertTrue(
                proofs_route._check_uses_active_solution_path(
                    manual, proofs_route.ProofSourceSessionBinding()
                )
            )


class SessionBrainstormSourceTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.sessions_root = Path(self._tmp.name) / "auto_sessions"
        self.sessions_root.mkdir()
        self._patches = [
            mock.patch.object(
                proofs_route.system_config,
                "auto_sessions_base_dir",
                str(self.sessions_root),
            ),
        ]
        for patcher in self._patches:
            patcher.start()

    async def asyncTearDown(self) -> None:
        for patcher in reversed(self._patches):
            patcher.stop()
        self._tmp.cleanup()

    async def test_composite_brainstorm_binds_to_that_session(self) -> None:
        old_file = await _make_session_brainstorm(
            self.sessions_root, "old_sess", "topic_001", "Old episode brainstorm idea."
        )
        new_file = await _make_session_brainstorm(
            self.sessions_root, "new_sess", "topic_001", "New episode brainstorm idea."
        )
        request = ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001")

        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            adapter = await proofs_route._resolve_proof_source_adapter(request)

        old_proofs = self.sessions_root / "old_sess" / "proofs"
        self.assertEqual(adapter.source_id, "topic_001")
        self.assertEqual(adapter.proof_database._base_dir, old_proofs)
        self.assertEqual(adapter.source_path, old_file)
        self.assertIn("Old episode brainstorm idea.", adapter.source_content)
        self.assertNotIn("New episode brainstorm idea.", adapter.source_content)
        self.assertEqual(adapter.canonical_user_prompt, "Prompt of old_sess")
        self.assertTrue(adapter.proof_store_id.startswith("autonomous:session:old_sess:"))
        self.assertTrue(adapter.writable)
        self.assertFalse(adapter.append_to_source)
        self.assertIsNotNone(adapter.append_proof_callback)

        proof = ProofRecord(
            proof_id="proof_old_episode",
            theorem_statement="True",
            theorem_name="old_episode_true",
            source_type="brainstorm",
            source_id=adapter.source_id,
            source_title="Old",
            lean_code="theorem old_episode_true : True := by trivial",
            novel=True,
            novelty_tier="novel_variant",
        )
        await adapter.proof_database.add_proof_occurrence(proof)
        self.assertTrue(await adapter.append_proof_callback(proof))

        self.assertTrue((old_proofs / "proof_proof_old_episode.json").exists())
        self.assertIn("old_episode_true", old_file.read_text(encoding="utf-8"))
        self.assertNotIn("old_episode_true", new_file.read_text(encoding="utf-8"))
        self.assertFalse((self.sessions_root / "new_sess" / "proofs").exists())

    async def test_unknown_session_or_topic_is_404(self) -> None:
        await _make_session_brainstorm(self.sessions_root, "old_sess", "topic_001", "Idea.")
        for source_id in ("missing_sess:topic_001", "old_sess:topic_999"):
            with self.subTest(source_id=source_id):
                request = ProofCheckRequest(source_type="brainstorm", source_id=source_id)
                with self.assertRaises(HTTPException) as caught:
                    await proofs_route._resolve_proof_source_adapter(request)
                self.assertEqual(caught.exception.status_code, 404)

    async def test_pinned_plain_request_keeps_its_session_after_a_switch(self) -> None:
        old_file = await _make_session_brainstorm(
            self.sessions_root, "old_sess", "topic_001", "Old episode brainstorm idea."
        )
        await _make_session_brainstorm(
            self.sessions_root, "new_sess", "topic_001", "New episode brainstorm idea."
        )
        request = ProofCheckRequest(source_type="brainstorm", source_id="topic_001")

        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("old_sess")):
            binding = proofs_route._session_binding_for_request(request)
            first = await proofs_route._resolve_proof_source_adapter(request, binding=binding)
        self.assertEqual(binding.pinned_session_id, "old_sess")

        # A new Director episode becomes active; topic_001 exists there too.
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            second = await proofs_route._resolve_proof_source_adapter(request, binding=binding)

        old_proofs = self.sessions_root / "old_sess" / "proofs"
        for adapter in (first, second):
            self.assertEqual(adapter.source_id, "topic_001")
            self.assertEqual(adapter.source_path, old_file)
            self.assertEqual(adapter.proof_database._base_dir, old_proofs)
            self.assertIn("Old episode brainstorm idea.", adapter.source_content)
            self.assertNotIn("New episode brainstorm idea.", adapter.source_content)
            self.assertEqual(await adapter.proof_database.get_live_context_run_id(), "old_sess")
        self.assertEqual(first.proof_store_id, second.proof_store_id)
        self.assertTrue(first.proof_store_id.startswith("autonomous:session:old_sess:"))

    async def test_composite_check_keeps_its_run_after_a_switch(self) -> None:
        """A check on S1:topic_001 started while S1 is active keeps run S1 in later rounds."""
        await _make_session_brainstorm(
            self.sessions_root, "old_sess", "topic_001", "Old episode brainstorm idea."
        )
        request = ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001")

        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("old_sess")):
            binding = proofs_route._session_binding_for_request(request)
            first = await proofs_route._resolve_proof_source_adapter(request, binding=binding)
        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            second = await proofs_route._resolve_proof_source_adapter(request, binding=binding)

        self.assertIs(first.proof_database, second.proof_database)
        self.assertEqual(await second.proof_database.get_live_context_run_id(), "old_sess")
        self.assertEqual(first.proof_store_id, second.proof_store_id)

    async def test_retired_session_check_shares_that_sessions_route_store_and_prunes(self) -> None:
        """A prune made in an earlier episode's proof view applies to checks on that episode."""
        await _make_session_brainstorm(
            self.sessions_root, "old_sess", "topic_001", "Old episode brainstorm idea."
        )
        (self.sessions_root / "new_sess").mkdir()
        request = ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001")

        with mock.patch.object(proofs_route, "session_manager", _active_session_manager("new_sess")):
            route_db = proofs_route._proof_database_for_scope("autonomous", "old_sess")
            await route_db.initialize()
            proof = ProofRecord(
                proof_id="proof_001",
                theorem_statement="True",
                theorem_name="old_episode_true",
                source_type="brainstorm",
                source_id="topic_001",
                source_title="Old",
                lean_code="theorem old_episode_true : True := by trivial",
                novel=True,
                novelty_tier="novel_variant",
                run_id="old_sess",
            )
            await route_db.add_proof_occurrence(proof)
            revision = await route_db.get_proof_set_revision()
            with mock.patch.object(
                proofs_route.websocket, "broadcast_event", mock.AsyncMock()
            ), mock.patch.object(
                proofs_route.proof_search_service, "rebuild_index", mock.AsyncMock()
            ), mock.patch.object(
                proofs_route.assistant_proof_search_coordinator,
                "invalidate_live_context_occurrence",
                mock.Mock(),
            ):
                await proofs_route.update_proof_live_context(
                    "proof_001",
                    proofs_route.ProofLiveContextMutationRequest(
                        status="pruned",
                        expected_run_id="old_sess",
                        expected_proof_set_revision=revision,
                    ),
                    scope="autonomous",
                    session_id="old_sess",
                )
                # Let the scheduled proof-search refresh run while it is mocked.
                for _ in range(3):
                    await asyncio.sleep(0)
            binding = proofs_route._session_binding_for_request(request)
            adapter = await proofs_route._resolve_proof_source_adapter(request, binding=binding)

        # The same pinned store object the session's own proof routes use.
        self.assertIs(adapter.proof_database, route_db)
        run_id = await adapter.proof_database.get_live_context_run_id()
        self.assertEqual(run_id, "old_sess")
        visible = await adapter.proof_database.get_all_proofs_for_live_context(run_id)
        self.assertNotIn("proof_001", [record.proof_id for record in visible])
        index = json.loads(
            (self.sessions_root / "old_sess" / "proofs" / "proofs_index.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertFalse(str(index.get("active_run_id") or "").startswith("manual-"))


class SessionBoundEventTests(IsolatedAsyncioTestCase):
    async def test_composite_check_events_name_their_session_and_source(self) -> None:
        request = ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001")
        prepare = proofs_route._session_bound_event_payload(
            request, proofs_route.ProofSourceSessionBinding(run_session_id="old_sess")
        )
        self.assertEqual(
            prepare({"source_type": "brainstorm", "source_id": "topic_001"}),
            {"source_type": "brainstorm", "source_id": "old_sess:topic_001", "session_id": "old_sess"},
        )
        # Another source's identity is never rewritten.
        other = prepare({"source_type": "paper", "source_id": "topic_001"})
        self.assertEqual(other["source_id"], "topic_001")
        self.assertEqual(other["session_id"], "old_sess")

    async def test_pinned_plain_check_events_carry_the_pinned_session(self) -> None:
        request = ProofCheckRequest(source_type="brainstorm", source_id="topic_001")
        prepare = proofs_route._session_bound_event_payload(
            request,
            proofs_route.ProofSourceSessionBinding(
                pinned_session_id="sess_a", run_session_id="sess_a"
            ),
        )
        self.assertEqual(
            prepare({"source_type": "brainstorm", "source_id": "topic_001"}),
            {"source_type": "brainstorm", "source_id": "topic_001", "session_id": "sess_a"},
        )

    async def test_unbound_check_events_are_unchanged(self) -> None:
        request = ProofCheckRequest(
            source_type="brainstorm", source_id=proofs_route.MANUAL_AGGREGATOR_SOURCE_ID
        )
        self.assertIsNone(
            proofs_route._session_bound_event_payload(
                request, proofs_route.ProofSourceSessionBinding()
            )
        )
        self.assertIsNone(proofs_route._session_bound_event_payload(request, None))

    async def test_replayed_activity_equals_the_live_event(self) -> None:
        from backend.autonomous.core.proof_run_manager import ProofRunControl, ProofRunManager
        from backend.shared.models import ProofRunSnapshot

        manager = ProofRunManager()
        control = ProofRunControl(
            snapshot=ProofRunSnapshot(
                proof_run_id="proof-run-replay",
                run_mode="one_round",
                scope="autonomous",
                source_type="brainstorm",
                source_id="old_sess:topic_001",
                proof_store_id="store",
                run_id="old_sess",
                lifecycle_generation=1,
                status="running",
            ),
        )
        manager._runs["proof-run-replay"] = control
        live = []

        async def send(event_type, data):
            live.append((event_type, data))

        request = ProofCheckRequest(source_type="brainstorm", source_id="old_sess:topic_001")
        broadcast = manager.activity_broadcaster(
            control,
            send,
            prepare=proofs_route._session_bound_event_payload(
                request, proofs_route._session_binding_for_request(request)
            ),
        )
        await broadcast(
            "novel_proof_discovered",
            {"source_type": "brainstorm", "source_id": "topic_001", "proof_id": "proof_001"},
        )

        replay = await manager.get_activity("proof-run-replay")
        self.assertEqual(len(replay.events), 1)
        live_type, live_payload = live[0]
        self.assertEqual(live_payload["session_id"], "old_sess")
        self.assertEqual(live_payload["source_id"], "old_sess:topic_001")
        replayed = replay.events[0]
        self.assertEqual(replayed.type, live_type)
        self.assertEqual(replayed.data["session_id"], "old_sess")
        self.assertEqual(replayed.data["source_id"], "old_sess:topic_001")
        for key, value in live_payload.items():
            self.assertEqual(replayed.data.get(key), value, key)
