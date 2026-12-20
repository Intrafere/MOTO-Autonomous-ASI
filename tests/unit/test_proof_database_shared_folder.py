"""Several ProofDatabase objects on one proof folder must not lose each other's writes."""

import asyncio
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from backend.autonomous.memory.proof_database import ProofDatabase
from backend.shared.models import ProofRecord


def _record(name: str, source_id: str = "topic_001") -> ProofRecord:
    return ProofRecord(
        proof_id=f"proof_{name}",
        theorem_statement=f"True ∧ True -- {name}",
        theorem_name=name,
        source_type="brainstorm",
        source_id=source_id,
        source_title="Shared folder test",
        lean_code=f"theorem {name} : True := by trivial",
        novel=True,
        novelty_tier="novel_variant",
    )


class SharedProofFolderTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proofs_dir = Path(self._tmp.name) / "sess_a" / "proofs"

    async def asyncTearDown(self) -> None:
        self._tmp.cleanup()

    def _store(self, session_id: str = "") -> ProofDatabase:
        database = ProofDatabase()
        database.set_base_dir(self.proofs_dir, session_id=session_id)
        return database

    async def test_sequential_adds_through_two_objects_keep_both_proofs(self) -> None:
        first = self._store()
        second = self._store()
        await first.initialize()
        await second.initialize()  # both now hold an index copy

        await first.add_proof_occurrence(_record("from_first"))
        # second's copy predates that write; it must reload instead of overwriting it.
        await second.add_proof_occurrence(_record("from_second"))

        for database in (first, second, self._store()):
            ids = {proof.proof_id for proof in await database.get_all_proofs()}
            self.assertEqual(ids, {"proof_from_first", "proof_from_second"})

    async def test_concurrent_adds_through_two_objects_keep_every_proof(self) -> None:
        first = self._store()
        second = self._store()
        await first.initialize()
        await second.initialize()

        await asyncio.gather(
            *(
                (first if index % 2 == 0 else second).add_proof_occurrence(
                    _record(f"concurrent_{index}")
                )
                for index in range(6)
            )
        )

        fresh = self._store()
        await fresh.initialize()
        ids = {proof.proof_id for proof in await fresh.get_all_proofs()}
        self.assertEqual(ids, {f"proof_concurrent_{index}" for index in range(6)})

    async def test_objects_on_one_folder_share_one_lock(self) -> None:
        first = self._store()
        second = self._store()
        other = ProofDatabase()
        other.set_base_dir(Path(self._tmp.name) / "sess_b" / "proofs")

        async with first._lock:
            # The folder's lock is held, so another object on it must wait...
            blocked = asyncio.ensure_future(second.get_all_proofs())
            await asyncio.sleep(0.05)
            self.assertFalse(blocked.done())
            # ...while a store on a different folder is not held up.
            await asyncio.wait_for(other.get_all_proofs(), timeout=5)
        await asyncio.wait_for(blocked, timeout=5)

    async def test_pinned_store_reports_its_session(self) -> None:
        pinned = self._store(session_id="sess_a")
        await pinned.initialize()
        self.assertEqual(await pinned.get_live_context_run_id(), "sess_a")
        self.assertEqual(pinned._logical_session_id(), "sess_a")
        self.assertEqual(pinned._store_kind(), "autonomous")

    async def test_unpinned_store_uses_its_own_durable_run(self) -> None:
        unpinned = self._store()
        await unpinned.initialize()
        run_id = await unpinned.get_live_context_run_id()
        self.assertTrue(run_id)
        self.assertNotEqual(run_id, "sess_a")
        self.assertEqual(unpinned._logical_session_id(), "")

    async def test_set_base_dir_without_session_clears_an_earlier_pin(self) -> None:
        database = self._store(session_id="sess_a")
        database.set_base_dir(self.proofs_dir)
        self.assertEqual(database._logical_session_id(), "")
