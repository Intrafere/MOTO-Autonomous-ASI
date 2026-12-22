"""Current-store proof routes reach an earlier Autonomous session with ``session_id``.

A 24/7 Director episode retires its session and starts a new one whose proof IDs
restart at ``proof_001``. The proof tab of an earlier episode uses the same routes
as the current one, bound to that episode's session, and must never read or
change the active session's store.
"""

import asyncio
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.middleware import _is_desktop_public_export
from backend.api.routes import proofs as proofs_route
from backend.autonomous.memory.proof_database import ProofDatabase
from backend.shared.models import ProofRecord

OLD = "old_sess"
NEW = "new_sess"


def _record(proof_id: str, name: str, run_id: str, *, source_id: str = "topic_001") -> ProofRecord:
    return ProofRecord(
        proof_id=proof_id,
        theorem_statement="True",
        theorem_name=name,
        source_type="brainstorm",
        source_id=source_id,
        source_title=f"Source {name}",
        run_id=run_id,
        lean_code=f"theorem {name} : True := by trivial",
        novel=True,
        novelty_tier="novel_variant",
        novelty_reasoning=f"Reasoning for {name}",
    )


def _store(proofs_dir: Path, session_id: str) -> ProofDatabase:
    database = ProofDatabase()
    database.set_base_dir(proofs_dir, session_id=session_id)
    return database


class _SessionsTestCase(TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.sessions_root = Path(self._tmp.name) / "auto_sessions"
        for session_id in (OLD, NEW):
            (self.sessions_root / session_id).mkdir(parents=True)
        self.old_proofs = self.sessions_root / OLD / "proofs"
        self.new_proofs = self.sessions_root / NEW / "proofs"
        self.active_store = _store(self.new_proofs, NEW)
        self.broadcast = mock.AsyncMock()
        self._patches = [
            mock.patch.object(
                proofs_route.system_config, "auto_sessions_base_dir", str(self.sessions_root)
            ),
            mock.patch.object(proofs_route.system_config, "lean4_enabled", True),
            mock.patch.object(
                proofs_route,
                "session_manager",
                mock.Mock(is_session_active=True, session_id=NEW),
            ),
            mock.patch.object(proofs_route, "proof_database", self.active_store),
            mock.patch.object(proofs_route.websocket, "broadcast_event", self.broadcast),
            mock.patch.object(proofs_route.proof_search_service, "rebuild_index", mock.AsyncMock()),
        ]
        for patcher in self._patches:
            patcher.start()
        app = FastAPI()
        app.include_router(proofs_route.router)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()
        for patcher in reversed(self._patches):
            patcher.stop()
        self._tmp.cleanup()

    def _add(self, database: ProofDatabase, record: ProofRecord) -> None:
        asyncio.run(database.add_proof_occurrence(record))


class RetiredSessionProofRouteTests(_SessionsTestCase):
    def setUp(self) -> None:
        super().setUp()
        old_store = _store(self.old_proofs, OLD)
        self._add(old_store, _record("proof_001", "old_first", OLD))
        self._add(old_store, _record("proof_002", "old_second", OLD))
        self._add(self.active_store, _record("proof_001", "new_first", NEW))

    def test_list_reads_the_retired_session_and_default_reads_the_active_one(self) -> None:
        retired = self.client.get(f"/api/proofs?session_id={OLD}")
        self.assertEqual(retired.status_code, 200)
        self.assertEqual(
            sorted(proof["theorem_name"] for proof in retired.json()["proofs"]),
            ["old_first", "old_second"],
        )
        novel = self.client.get(f"/api/proofs/novel?session_id={OLD}")
        self.assertEqual(len(novel.json()["proofs"]), 2)

        for query in ("", "?session_id=", f"?session_id={NEW}"):
            with self.subTest(query=query):
                active = self.client.get(f"/api/proofs{query}")
                self.assertEqual(
                    [proof["theorem_name"] for proof in active.json()["proofs"]],
                    ["new_first"],
                )

    def test_detail_certificate_and_lean_come_from_the_retired_session(self) -> None:
        detail = self.client.get(f"/api/proofs/proof_001?session_id={OLD}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["theorem_name"], "old_first")
        self.assertIn("theorem old_first", detail.json()["lean_code"])

        certificate = self.client.get(f"/api/proofs/proof_001/certificate?session_id={OLD}")
        self.assertEqual(certificate.status_code, 200)
        self.assertIn("theorem old_first", certificate.json()["lean_code"])

        lean = self.client.get(f"/api/proofs/proof_001/certificate.lean?session_id={OLD}")
        self.assertEqual(lean.status_code, 200)
        self.assertIn("theorem old_first", lean.text)

        # The certificate exports stay direct local downloads with the query.
        self.assertTrue(_is_desktop_public_export("GET", "/api/proofs/proof_001/certificate"))
        self.assertTrue(_is_desktop_public_export("GET", "/api/proofs/proof_001/certificate.lean"))

    def test_graph_and_dependencies_read_the_retired_session(self) -> None:
        graph = self.client.get(f"/api/proofs/graph?session_id={OLD}")
        self.assertEqual(graph.status_code, 200)
        self.assertEqual(graph.json()["proof_counts"]["total"], 2)

        dependencies = self.client.get(f"/api/proofs/proof_002/dependencies?session_id={OLD}")
        self.assertEqual(dependencies.status_code, 200)
        self.assertEqual(dependencies.json()["proof_id"], "proof_002")

        # proof_002 exists only in the retired session.
        missing = self.client.get("/api/proofs/proof_002/dependencies")
        self.assertEqual(missing.status_code, 404)

    def test_prune_and_restore_write_to_the_retired_session_only(self) -> None:
        listing = self.client.get(f"/api/proofs?session_id={OLD}").json()
        revision = listing["proof_set_revision"]

        pruned = self.client.patch(
            f"/api/proofs/proof_001/live-context?session_id={OLD}",
            json={
                "status": "pruned",
                "expected_run_id": OLD,
                "expected_proof_set_revision": revision,
                "reason": "Earlier episode cleanup.",
            },
        )
        self.assertEqual(pruned.status_code, 200, pruned.text)
        self.assertEqual(pruned.json()["live_context_status"], "pruned")
        event_type, payload = self.broadcast.await_args.args
        self.assertEqual(event_type, "proof_live_context_updated")
        self.assertEqual(payload["session_id"], OLD)
        self.assertEqual(payload["proof_id"], "proof_001")

        old_record = asyncio.run(_store(self.old_proofs, OLD).get_proof("proof_001"))
        self.assertEqual(old_record.live_context_status, "pruned")
        self.assertEqual(old_record.live_context_owner_run_id, OLD)
        new_record = asyncio.run(self.active_store.get_proof("proof_001"))
        self.assertEqual(new_record.live_context_status, "active")
        self.assertFalse(
            asyncio.run(_store(self.old_proofs, OLD).peek_active_run_id()),
            "A retired session's store must never get a minted manual run.",
        )

        restored = self.client.patch(
            f"/api/proofs/live-context/bulk?session_id={OLD}",
            json={
                "expected_proof_set_revision": pruned.json()["proof_set_revision"],
                "items": [{"proof_id": "proof_001", "status": "active", "expected_run_id": OLD}],
            },
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        self.assertEqual(restored.json()["changed_proof_ids"], ["proof_001"])
        self.assertEqual(self.broadcast.await_args.args[1]["session_id"], OLD)
        self.assertEqual(
            asyncio.run(_store(self.old_proofs, OLD).get_proof("proof_001")).live_context_status,
            "active",
        )

    def test_active_store_mutation_reports_the_active_session(self) -> None:
        revision = self.client.get("/api/proofs").json()["proof_set_revision"]
        response = self.client.patch(
            "/api/proofs/proof_001/live-context",
            json={
                "status": "pruned",
                "expected_run_id": NEW,
                "expected_proof_set_revision": revision,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.broadcast.await_args.args[1]["session_id"], NEW)
        old_record = asyncio.run(_store(self.old_proofs, OLD).get_proof("proof_001"))
        self.assertEqual(old_record.live_context_status, "active")

    def test_manual_scope_with_session_is_400_and_bad_sessions_are_404(self) -> None:
        manual = self.client.get(f"/api/proofs?scope=manual&session_id={OLD}")
        self.assertEqual(manual.status_code, 400)
        manual_patch = self.client.patch(
            f"/api/proofs/live-context/bulk?scope=manual&session_id={OLD}",
            json={
                "expected_proof_set_revision": 0,
                "items": [{"proof_id": "proof_001", "status": "pruned", "expected_run_id": OLD}],
            },
        )
        self.assertEqual(manual_patch.status_code, 400)

        for session_id in ("missing_sess", "..", "legacy", "a%5Cb"):
            with self.subTest(session_id=session_id):
                response = self.client.get(f"/api/proofs/graph?session_id={session_id}")
                self.assertEqual(response.status_code, 404)


class LibraryProofDetailTests(_SessionsTestCase):
    def test_detail_returns_the_requested_sessions_full_record(self) -> None:
        sess_a = self.sessions_root / "sess_a" / "proofs"
        sess_b = self.sessions_root / "sess_b" / "proofs"
        record_a = _record("proof_001", "alpha_theorem", "shared_run")
        record_b = _record("proof_001", "beta_theorem", "shared_run")
        self._add(_store(sess_a, "sess_a"), record_a)
        self._add(_store(sess_b, "sess_b"), record_b)

        for session_id, name in (("sess_a", "alpha_theorem"), ("sess_b", "beta_theorem")):
            with self.subTest(session_id=session_id):
                response = self.client.get(f"/api/proofs/library/{session_id}/proof_001")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["session_id"], session_id)
                self.assertEqual(body["run_id"], "shared_run")
                self.assertEqual(body["theorem_name"], name)
                self.assertIn(f"theorem {name}", body["lean_code"])
                self.assertEqual(body["novelty_reasoning"], f"Reasoning for {name}")

    def test_unknown_or_unsafe_library_proof_is_404(self) -> None:
        for path in ("/api/proofs/library/nope/proof_001", "/api/proofs/library/legacy/..x"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
