import asyncio
from unittest import IsolatedAsyncioTestCase

from backend.autonomous.core import proof_verification_stage as stage_module
from backend.autonomous.core.proof_verification_stage import ProofVerificationStage


class ProofSourceReservationTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        ProofVerificationStage._active_sources = {}
        ProofVerificationStage._active_sources_lock = None
        ProofVerificationStage._master_proof_locks = {}

    async def asyncTearDown(self) -> None:
        ProofVerificationStage._active_sources = {}
        ProofVerificationStage._active_sources_lock = None
        ProofVerificationStage._master_proof_locks = {}

    async def test_tokenless_and_stale_release_cannot_remove_owned_reservation(self):
        token = await ProofVerificationStage.reserve_source(
            "paper",
            "paper-one",
            owner_token="current-owner",
        )

        self.assertFalse(
            await ProofVerificationStage.release_source("paper", "paper-one")
        )
        self.assertFalse(
            await ProofVerificationStage.release_source(
                "paper",
                "paper-one",
                owner_token="stale-owner",
            )
        )
        self.assertTrue(
            await ProofVerificationStage.is_source_running("paper", "paper-one")
        )

        self.assertTrue(
            await ProofVerificationStage.release_source(
                "paper",
                "paper-one",
                owner_token=token,
            )
        )
        self.assertFalse(
            await ProofVerificationStage.is_source_running("paper", "paper-one")
        )

    async def test_several_checks_share_a_source_until_the_last_one_ends(self):
        manual = await ProofVerificationStage.reserve_source("brainstorm", "topic_006")
        autonomous = await ProofVerificationStage.reserve_source("brainstorm", "topic_006")
        self.assertNotEqual(manual, autonomous)
        self.assertIn("brainstorm:topic_006", await ProofVerificationStage.active_source_keys())

        self.assertTrue(
            await ProofVerificationStage.release_source("brainstorm", "topic_006", manual)
        )
        self.assertTrue(
            await ProofVerificationStage.is_source_running("brainstorm", "topic_006")
        )
        self.assertFalse(
            await ProofVerificationStage.release_source("brainstorm", "topic_006", manual)
        )
        self.assertTrue(
            await ProofVerificationStage.release_source("brainstorm", "topic_006", autonomous)
        )
        self.assertEqual(await ProofVerificationStage.active_source_keys(), set())


    async def test_reserve_if_free_skips_a_source_already_in_use(self):
        running = await ProofVerificationStage.reserve_source("paper", "compiler_manual_x")
        self.assertEqual(
            await ProofVerificationStage.reserve_source_if_free("paper", "compiler_manual_x"),
            "",
        )
        await ProofVerificationStage.release_source("paper", "compiler_manual_x", running)
        token = await ProofVerificationStage.reserve_source_if_free("paper", "compiler_manual_x")
        self.assertTrue(token)
        self.assertTrue(
            await ProofVerificationStage.release_source("paper", "compiler_manual_x", token)
        )


class MasterProofTurnTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        ProofVerificationStage._master_proof_locks = {}
        self._poll = stage_module.MASTER_PROOF_WAIT_POLL_SECONDS
        stage_module.MASTER_PROOF_WAIT_POLL_SECONDS = 0.01

    async def asyncTearDown(self) -> None:
        stage_module.MASTER_PROOF_WAIT_POLL_SECONDS = self._poll
        ProofVerificationStage._master_proof_locks = {}

    async def test_a_second_check_waits_its_turn_and_announces_it_once(self):
        notes: list[str] = []

        async def note() -> None:
            notes.append("waiting")

        first = await ProofVerificationStage._acquire_master_proof_turn(
            "key", should_stop=lambda: False, on_wait=note
        )
        self.assertEqual(notes, [])
        second = asyncio.create_task(
            ProofVerificationStage._acquire_master_proof_turn(
                "key", should_stop=lambda: False, on_wait=note
            )
        )
        await asyncio.sleep(0.05)
        self.assertFalse(second.done())
        self.assertEqual(notes, ["waiting"])

        first.release()
        turn = await asyncio.wait_for(second, timeout=2)
        self.assertTrue(turn.locked())
        self.assertEqual(notes, ["waiting"])
        turn.release()

    async def test_different_master_proofs_do_not_wait_for_each_other(self):
        async def never() -> None:
            raise AssertionError("no wait expected")

        one = await ProofVerificationStage._acquire_master_proof_turn(
            "one", should_stop=lambda: False, on_wait=never
        )
        two = await ProofVerificationStage._acquire_master_proof_turn(
            "two", should_stop=lambda: False, on_wait=never
        )
        one.release()
        two.release()

    async def test_stop_ends_the_wait_without_taking_the_turn(self):
        async def ignore() -> None:
            return None

        holder = await ProofVerificationStage._acquire_master_proof_turn(
            "key", should_stop=lambda: False, on_wait=ignore
        )
        stop = {"value": False}
        waiter = asyncio.create_task(
            ProofVerificationStage._acquire_master_proof_turn(
                "key", should_stop=lambda: stop["value"], on_wait=ignore
            )
        )
        await asyncio.sleep(0.03)
        stop["value"] = True
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, timeout=2)
        self.assertTrue(holder.locked())
        holder.release()
        self.assertFalse(holder.locked())
