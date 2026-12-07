import asyncio
from datetime import datetime
from pathlib import Path
import tempfile
from unittest import IsolatedAsyncioTestCase

import pytest

from backend.autonomous.core.proof_pruning_coordinator import (
    ProofPruningCoordinator,
)
from backend.autonomous.memory.proof_database import ProofDatabase
from backend.shared.models import (
    ProofPruneContextPressure,
    ProofPruneProposal,
    ProofPruneReviewResult,
    ProofRecord,
    ProofRoleConfigSnapshot,
    ProofRuntimeConfigSnapshot,
)


def runtime_snapshot() -> ProofRuntimeConfigSnapshot:
    role = ProofRoleConfigSnapshot(
        provider="lm_studio",
        model_id="test-model",
        context_window=8192,
        max_output_tokens=1024,
    )
    return ProofRuntimeConfigSnapshot(
        brainstorm=role,
        paper=role,
        validator=role,
        assistant=role,
    )


class HeldReviewService:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def review(self, snapshot, *, event_callback=None):
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return ProofPruneReviewResult(
            outcome="no_prune",
            proposal=ProofPruneProposal(
                action="no_prune",
                proof_id=None,
                expected_theorem_hash=None,
                expected_lean_hash=None,
                reasoning="Every active proof remains useful.",
            ),
        )


class FailingReviewService:
    async def review(self, snapshot, *, event_callback=None):
        raise RuntimeError("reproduced pruning failure")


class SecretFailingReviewService:
    async def review(self, snapshot, *, event_callback=None):
        raise RuntimeError("Bearer sk-secret-value")


class ProofPruningCoordinatorTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.database = ProofDatabase()
        self.database.set_base_dir(Path(self.tempdir.name))
        await self.database.initialize()
        self.events = []
        self.persisted = None
        self.service = HeldReviewService()
        self.stored_proof_count = 0
        self.coordinator = ProofPruningCoordinator(
            proof_database=self.database,
            runtime_snapshot=runtime_snapshot(),
            proof_run_id="proof-run-1",
            run_mode="one_round",
            run_id="owning-run",
            lifecycle_generation=1,
            scope="manual",
            source_type="paper",
            source_id="paper-one",
            canonical_user_prompt="Prove the objective.",
            proof_store_id="manual:active",
            broadcast_fn=self._broadcast,
            persist_fn=self._persist,
            review_service=self.service,
        )

    async def asyncTearDown(self) -> None:
        await self.coordinator.drain(preserve_pending=False)
        self.tempdir.cleanup()

    async def _broadcast(self, event, payload):
        self.events.append((event, payload))

    async def _persist(self, payload):
        self.persisted = payload
        return True

    @staticmethod
    def proof(proof_id: str, novelty_tier: str = "mathematical_discovery"):
        return ProofRecord(
            proof_id=proof_id,
            theorem_statement="True",
            theorem_name=proof_id,
            source_type="paper",
            source_id="paper-one",
            run_id="owning-run",
            lean_code=f"theorem {proof_id.replace('-', '_')} : True := by trivial",
            novel=novelty_tier != "not_novel",
            novelty_tier=novelty_tier,
        )

    async def _store_active_proofs(self, count: int) -> None:
        for _index in range(count):
            self.stored_proof_count += 1
            await self.database.add_proof_occurrence(
                self.proof(f"stored-{self.stored_proof_count}")
            )

    @pytest.mark.asserts_law("proof_pruning.no_prune_is_valid")
    async def test_third_eligible_registration_schedules_without_blocking(self):
        await self.coordinator.on_proof_registered(self.proof("p1"))
        await self.coordinator.on_proof_registered(self.proof("p2"))
        self.assertIsNone(self.coordinator.active_task)

        await asyncio.wait_for(
            self.coordinator.on_proof_registered(self.proof("p3")),
            timeout=0.2,
        )
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        self.assertEqual(self.service.calls, 1)
        self.assertFalse(self.coordinator.active_task.done())
        revision_before = await self.database.get_proof_set_revision()
        proofs_before = await self.database.get_all_proofs()

        self.service.release.set()
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)
        self.assertEqual(
            self.coordinator.state.last_scheduled_acceptance_baseline,
            3,
        )
        self.assertIn(
            "proof_prune_no_change",
            [event for event, _payload in self.events],
        )
        self.assertEqual(
            await self.database.get_proof_set_revision(),
            revision_before,
        )
        self.assertEqual(await self.database.get_all_proofs(), proofs_before)

    async def test_known_duplicate_and_replayed_ids_do_not_count(self):
        await self.coordinator.on_proof_registered(
            self.proof("known", "not_novel")
        )
        await self.coordinator.on_proof_registered(
            self.proof("duplicate", "duplicate_novel")
        )
        await self.coordinator.on_proof_registered(self.proof("p1"))
        await self.coordinator.on_proof_registered(self.proof("p1"))
        self.assertEqual(self.coordinator.state.accepted_prompt_novel_total, 1)
        self.assertIsNone(self.coordinator.active_task)

    async def test_failure_event_exposes_safe_diagnostic(self):
        self.coordinator.review_service = FailingReviewService()
        await self._store_active_proofs(3)
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            prompt_tokens=9000,
            available_input_tokens=8000,
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
            configured_context_window=9000,
            proof_set_revision=0,
        )
        await self.coordinator.on_context_pressure(
            pressure,
            urgent=True,
            proof_set_revision=0,
        )
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)
        event, payload = next(
            item for item in self.events if item[0] == "proof_prune_error"
        )
        self.assertEqual(event, "proof_prune_error")
        self.assertEqual(payload["error_type"], "RuntimeError")
        self.assertEqual(payload["error_summary"], "reproduced pruning failure")
        self.assertIn("RuntimeError: reproduced pruning failure", payload["message"])

    async def test_failed_cadence_review_restores_threshold(self):
        self.coordinator.review_service = FailingReviewService()
        for proof_id in ("p1", "p2", "p3"):
            await self.coordinator.on_proof_registered(self.proof(proof_id))
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)

        self.assertEqual(
            self.coordinator.state.last_scheduled_acceptance_baseline,
            0,
        )
        self.assertTrue(self.coordinator.state.follow_up_required)

    async def test_failure_event_redacts_secret_like_exception_text(self):
        self.coordinator.review_service = SecretFailingReviewService()
        await self._store_active_proofs(3)
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
        )
        await self.coordinator.on_context_pressure(
            pressure,
            urgent=True,
            proof_set_revision=0,
        )
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)
        _event, payload = next(
            item for item in self.events if item[0] == "proof_prune_error"
        )
        self.assertNotIn("sk-secret-value", payload["error_summary"])

    async def test_triggers_during_active_review_coalesce_one_follow_up(self):
        for proof_id in ("p1", "p2", "p3"):
            await self.coordinator.on_proof_registered(self.proof(proof_id))
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        for proof_id in ("p4", "p5", "p6"):
            await self.coordinator.on_proof_registered(self.proof(proof_id))
        self.assertTrue(self.coordinator.state.follow_up_required)

        self.service.release.set()
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)
        self.assertEqual(self.service.calls, 2)
        self.assertEqual(
            self.coordinator.state.last_scheduled_acceptance_baseline,
            6,
        )

    async def test_drain_cancels_held_review_and_prevents_late_work(self):
        for proof_id in ("p1", "p2", "p3"):
            await self.coordinator.on_proof_registered(self.proof(proof_id))
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        self.assertEqual(
            self.coordinator.state.active_trigger_reasons,
            ["three_novel_proofs"],
        )
        await asyncio.wait_for(
            self.coordinator.drain(preserve_pending=True),
            timeout=1,
        )
        self.assertTrue(self.coordinator.active_task.done())
        self.assertEqual(self.coordinator.state.status, "queued")
        self.assertEqual(
            self.coordinator.state.queued_trigger_reasons,
            ["three_novel_proofs"],
        )
        self.assertEqual(self.coordinator.state.active_trigger_reasons, [])
        self.assertEqual(
            self.persisted["queued_trigger_reasons"],
            ["three_novel_proofs"],
        )

    async def test_drain_requeues_active_trigger_for_next_round_rebind(self):
        for proof_id in ("p1", "p2", "p3"):
            await self.coordinator.on_proof_registered(self.proof(proof_id))
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        await self.coordinator.drain(preserve_pending=True)
        payload = dict(self.persisted)

        rebound_service = HeldReviewService()
        rebound = ProofPruningCoordinator(
            proof_database=self.database,
            runtime_snapshot=runtime_snapshot(),
            proof_run_id="proof-run-1",
            run_mode="one_round",
            run_id="owning-run",
            lifecycle_generation=2,
            scope="manual",
            source_type="paper",
            source_id="paper-one",
            canonical_user_prompt="Prove the objective.",
            proof_store_id="manual:active",
            round_index=2,
            load_fn=lambda: asyncio.sleep(0, result=payload),
            persist_fn=self._persist,
            review_service=rebound_service,
        )
        await rebound.restore()
        await asyncio.wait_for(rebound_service.started.wait(), timeout=1)
        self.assertEqual(rebound.state.round_index, 2)
        self.assertEqual(
            rebound.state.active_trigger_reasons,
            ["three_novel_proofs"],
        )
        await rebound.drain(preserve_pending=False)

    async def test_unchanged_pressure_same_revision_is_not_rescheduled(self):
        await self._store_active_proofs(3)
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            prompt_tokens=7900,
            available_input_tokens=8000,
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
            configured_context_window=9000,
            route_config_fingerprint="route-a",
            proof_set_revision=3,
        )
        await self.coordinator.on_context_pressure(
            pressure,
            proof_set_revision=3,
        )
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        self.service.release.set()
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)
        calls_after_first = self.service.calls

        await self.coordinator.on_context_pressure(
            pressure.model_copy(deep=True),
            proof_set_revision=3,
        )
        await asyncio.sleep(0)
        self.assertEqual(self.service.calls, calls_after_first)

    async def test_context_pressure_requires_three_active_novel_proofs(self):
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
        )
        await self._store_active_proofs(2)

        await self.coordinator.on_context_pressure(
            pressure,
            urgent=True,
            proof_set_revision=2,
        )
        await asyncio.sleep(0)

        self.assertIsNone(self.coordinator.active_task)
        self.assertEqual(self.service.calls, 0)
        self.assertEqual(self.coordinator.state.queued_trigger_reasons, [])

        await self._store_active_proofs(3 - 2)
        await self.coordinator.on_context_pressure(
            pressure,
            urgent=True,
            proof_set_revision=3,
        )
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        self.assertEqual(self.service.calls, 1)

    async def test_context_pressure_counts_cross_run_visible_proofs(self):
        for index in range(3):
            await self.database.add_proof_occurrence(
                self.proof(f"cross-run-{index}").model_copy(
                    update={
                        "live_context_status": "pruned",
                        "live_context_owner_run_id": "earlier-run",
                        "live_context_pruned_at": datetime.now(),
                        "live_context_pruned_by": "user",
                        "live_context_prune_reason": "Earlier-run context cleanup.",
                    }
                )
            )
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
        )

        await self.coordinator.on_context_pressure(pressure, urgent=True)
        await asyncio.wait_for(self.service.started.wait(), timeout=1)

        self.assertEqual(self.service.calls, 1)

    async def test_context_pressure_counts_legacy_blank_tier_novel_proofs(self):
        for index in range(3):
            await self.database.add_proof_occurrence(
                self.proof(f"legacy-{index}", "")
            )
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
        )

        await self.coordinator.on_context_pressure(pressure, urgent=True)
        await asyncio.wait_for(self.service.started.wait(), timeout=1)

        self.assertEqual(self.service.calls, 1)

    async def test_restore_discards_pressure_only_review_below_threshold(self):
        await self._store_active_proofs(2)
        payload = self.coordinator.state.model_copy(
            update={
                "status": "queued",
                "queued_trigger_reasons": ["proof_stage_context_maximum"],
                "context_pressure": ProofPruneContextPressure(
                    trigger="context_pressure",
                    active_proof_tokens=1200,
                    active_proof_context_tokens=1200,
                ),
            }
        ).model_dump(mode="json")
        restored = ProofPruningCoordinator(
            proof_database=self.database,
            runtime_snapshot=runtime_snapshot(),
            proof_run_id="proof-run-1",
            run_mode="one_round",
            run_id="owning-run",
            lifecycle_generation=2,
            scope="manual",
            source_type="paper",
            source_id="paper-one",
            canonical_user_prompt="Prove the objective.",
            proof_store_id="manual:active",
            load_fn=lambda: asyncio.sleep(0, result=payload),
            persist_fn=self._persist,
            review_service=self.service,
        )

        await restored.restore()
        await asyncio.wait_for(restored.active_task, timeout=1)

        self.assertEqual(self.service.calls, 0)
        self.assertEqual(restored.state.status, "idle")
        self.assertEqual(restored.state.queued_trigger_reasons, [])
        await restored.drain(preserve_pending=False)

    async def test_pressure_review_rechecks_threshold_during_snapshot_capture(self):
        await self._store_active_proofs(2)
        original_get_live = self.database.get_all_proofs_for_live_context

        async def stale_visible_read(requesting_run_id, novel_only=None):
            stored = await original_get_live(requesting_run_id, novel_only)
            return [*stored, self.proof("already-removed")]

        self.database.get_all_proofs_for_live_context = stale_visible_read
        pressure = ProofPruneContextPressure(
            trigger="context_pressure",
            active_proof_tokens=1200,
            active_proof_context_tokens=1200,
        )

        await self.coordinator.on_context_pressure(pressure, urgent=True)
        await asyncio.wait_for(self.coordinator.active_task, timeout=1)

        self.assertEqual(self.service.calls, 0)
        self.assertEqual(self.coordinator.state.status, "idle")
        self.assertNotIn(
            "proof_prune_review_started",
            [event for event, _payload in self.events],
        )

    @pytest.mark.asserts_law("proof_pruning.review_non_blocking")
    async def test_notify_registration_is_immediate_and_owned(self):
        for proof_id in ("p1", "p2"):
            await self.coordinator.notify_proof_registered(self.proof(proof_id))
        await asyncio.wait_for(
            self.coordinator.notify_proof_registered(self.proof("p3")),
            timeout=0.05,
        )
        await asyncio.wait_for(self.service.started.wait(), timeout=1)
        self.assertFalse(self.coordinator.active_task.done())

    async def test_restore_rebinds_compatible_state_to_new_lifecycle(self):
        payload = self.coordinator.state.model_copy(
            update={
                "lifecycle_generation": 1,
                "status": "queued",
                "queued_trigger_reasons": ["three_novel_proofs"],
            }
        ).model_dump(mode="json")
        restored = ProofPruningCoordinator(
            proof_database=self.database,
            runtime_snapshot=runtime_snapshot(),
            proof_run_id="proof-run-1",
            run_mode="one_round",
            run_id="owning-run",
            lifecycle_generation=2,
            scope="manual",
            source_type="paper",
            source_id="paper-one",
            canonical_user_prompt="Prove the objective.",
            proof_store_id="manual:active",
            load_fn=lambda: asyncio.sleep(0, result=payload),
            persist_fn=self._persist,
            review_service=self.service,
        )
        await restored.restore()
        self.assertEqual(restored.state.lifecycle_generation, 2)
        await restored.drain(preserve_pending=False)

    async def test_restore_rejects_source_identity_mismatch(self):
        payload = self.coordinator.state.model_copy(
            update={"source_id": "different-paper"}
        ).model_dump(mode="json")
        restored = ProofPruningCoordinator(
            proof_database=self.database,
            runtime_snapshot=runtime_snapshot(),
            proof_run_id="proof-run-1",
            run_mode="one_round",
            run_id="owning-run",
            lifecycle_generation=1,
            scope="manual",
            source_type="paper",
            source_id="paper-one",
            canonical_user_prompt="Prove the objective.",
            proof_store_id="manual:active",
            load_fn=lambda: asyncio.sleep(0, result=payload),
            persist_fn=self._persist,
            review_service=self.service,
        )
        await restored.restore()
        self.assertEqual(restored.state.source_id, "paper-one")
