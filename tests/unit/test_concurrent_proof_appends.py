"""Proof checks that share a source must not lose each other's writes."""

import asyncio
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, mock

from backend.api.routes import proofs as proofs_routes
from backend.shared.config import system_config


class ManualCompilerAppendTests(IsolatedAsyncioTestCase):
    async def test_concurrent_appends_keep_both_proofs(self):
        paper = {"text": "Paper body"}

        async def get_paper():
            text = paper["text"]
            await asyncio.sleep(0.01)  # another append could run here without the lock
            return text

        async def update_paper(text):
            paper["text"] = text

        def attach(content, record, _context):
            return f"{content}\n{record}"

        with mock.patch.object(proofs_routes.paper_memory, "get_paper", get_paper), \
                mock.patch.object(proofs_routes.paper_memory, "update_paper", update_paper), \
                mock.patch.object(
                    proofs_routes.paper_library, "attach_verified_proofs_to_content", attach
                ):
            await asyncio.gather(
                proofs_routes._append_manual_compiler_current_proof("proof-A"),
                proofs_routes._append_manual_compiler_current_proof("proof-B"),
            )
        self.assertIn("proof-A", paper["text"])
        self.assertIn("proof-B", paper["text"])


class HistoryProofDatabaseSharingTests(IsolatedAsyncioTestCase):
    async def test_checks_on_one_history_session_share_one_database(self):
        session_id = "history_session_for_sharing_test"
        proofs_dir = Path(system_config.auto_sessions_base_dir) / session_id / "proofs"
        proofs_dir.mkdir(parents=True, exist_ok=True)
        first = proofs_routes._history_proof_database_for_session(session_id)
        second = proofs_routes._history_proof_database_for_session(session_id)
        self.assertIsNotNone(first)
        self.assertIs(first, second)
        self.assertEqual(first._base_dir, proofs_dir)
