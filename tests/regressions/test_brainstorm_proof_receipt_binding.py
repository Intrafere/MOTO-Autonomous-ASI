"""Accepted brainstorm Lean proofs must register with their exact checked source.

The Lean checker always checks (and its compile receipt hashes) source that ends
with a newline. The Aggregator and LeanOJ brainstorm paths used to strip that
source before registration, so the receipt never matched and every accepted
brainstorm proof was dropped from the proofs database with "Compile receipt does
not bind the Lean source being registered".
"""
import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from backend.aggregator.core import coordinator as coordinator_module
from backend.aggregator.core.coordinator import Coordinator
from backend.autonomous.core import proof_registration
from backend.autonomous.core.proof_registration import ensure_compile_receipt_binds_source
from backend.leanoj.core.leanoj_coordinator import LeanOJCoordinator
from backend.shared.build_info import BuildInfo
from backend.shared.lean4_client import Lean4Client
from backend.shared.openrouter_client import FreeModelExhaustedError
from backend.shared.models import (
    LeanCompileReceipt,
    LeanOJRoleConfig,
    LeanOJStartRequest,
    ProofAttemptFeedback,
)


async def _checked_source_and_receipt(tmp_path) -> tuple[str, LeanCompileReceipt]:
    """Prepare and receipt a source exactly as the Lean checker does on success."""
    client = Lean4Client(lean_path="lean", workspace_dir=str(tmp_path))
    original = "theorem brainstorm_true : True := by trivial"
    checked = client._prepare_lean_code(original)
    with mock.patch.object(
        client, "get_version", mock.AsyncMock(return_value="Lean (version 4.0.0)")
    ), mock.patch.object(
        client, "get_mathlib_commit", return_value="a" * 40
    ), mock.patch(
        "backend.shared.lean4_client.get_build_info",
        return_value=BuildInfo(
            version="1.1.09",
            build_commit="fixture_commit",
            update_channel="main",
            api_contract_version="fixture_contract",
        ),
    ):
        receipt = await client._build_compile_receipt(
            original_source=original,
            checked_source=checked,
            checker_mode="subprocess",
            timeout=60,
            verification_profile="brainstorm_proof_gate",
        )
    return checked, receipt


def _proof_payload(checked: str, receipt: LeanCompileReceipt) -> dict:
    attempt = ProofAttemptFeedback(
        attempt=1,
        theorem_id="brainstorm_inline_proof",
        lean_code=checked,
        success=True,
        compile_receipt=receipt,
    )
    return {
        "theorem_statement": "True is true.",
        "theorem_name": "brainstorm_true",
        "formal_sketch": "trivial",
        "lean_code": checked,
        "attempts": [attempt.model_dump(mode="json")],
        "attempt_count": 1,
        "compile_receipt": receipt.model_dump(mode="json"),
    }


@pytest.mark.asyncio
async def test_checked_source_keeps_trailing_newline_and_stripping_breaks_the_receipt(tmp_path):
    checked, receipt = await _checked_source_and_receipt(tmp_path)

    assert checked.endswith("\n")
    ensure_compile_receipt_binds_source(checked, receipt)
    with pytest.raises(ValueError, match="does not bind"):
        ensure_compile_receipt_binds_source(checked.strip(), receipt)


@pytest.mark.asyncio
async def test_aggregator_registers_accepted_brainstorm_proof_with_exact_checked_source(
    tmp_path, monkeypatch
):
    checked, receipt = await _checked_source_and_receipt(tmp_path)
    registered: dict = {}

    async def fake_register(**kwargs):
        ensure_compile_receipt_binds_source(kwargs["lean_code"], kwargs["compile_receipt"])
        registered.update(kwargs)
        return SimpleNamespace(record=SimpleNamespace(proof_id="proof_brainstorm_1"))

    monkeypatch.setattr(proof_registration, "register_verified_lean_proof", fake_register)
    coordinator = Coordinator()
    coordinator.total_acceptances = 1
    submission = SimpleNamespace(
        submission_id="submission-1",
        submitter_id=1,
        metadata={"brainstorm_lean_proof": _proof_payload(checked, receipt)},
    )

    await coordinator._register_brainstorm_proof(submission, accepted=True)

    assert registered["lean_code"] == checked
    assert registered["compile_receipt"] == receipt
    assert submission.metadata["proof_id"] == "proof_brainstorm_1"


def _leanoj_role() -> LeanOJRoleConfig:
    return LeanOJRoleConfig(model_id="test-model", context_window=8192, max_output_tokens=1024)


@pytest.mark.asyncio
async def test_leanoj_registers_accepted_brainstorm_proof_with_exact_checked_source(tmp_path):
    checked, receipt = await _checked_source_and_receipt(tmp_path)
    registered: dict = {}
    coordinator = LeanOJCoordinator()

    async def fake_register(_request, **kwargs):
        ensure_compile_receipt_binds_source(kwargs["lean_code"], kwargs["compile_receipt"])
        registered.update(kwargs)
        return None

    async def noop(*_args, **_kwargs):
        return None

    coordinator._register_verified_leanoj_proof = fake_register  # type: ignore[method-assign]
    coordinator._persist_and_broadcast = noop  # type: ignore[method-assign]
    request = LeanOJStartRequest(
        user_prompt="Prove True.",
        lean_template="import Mathlib\n\nexample : True := by\n  sorry",
        topic_generator=_leanoj_role(),
        topic_validator=_leanoj_role(),
        brainstorm_submitters=[_leanoj_role()],
        brainstorm_validator=_leanoj_role(),
        path_decider=_leanoj_role(),
        final_solver=_leanoj_role(),
    )

    await coordinator._record_accepted_brainstorm_proof(
        request,
        1,
        {"brainstorm_lean_proof": _proof_payload(checked, receipt)},
    )

    assert registered["lean_code"] == checked
    assert registered["compile_receipt"] == receipt
    assert coordinator.get_state().verified_subproofs[-1].lean_code == checked


@pytest.mark.asyncio
async def test_validator_can_reject_a_lean_proof_and_it_is_still_registered(tmp_path, monkeypatch):
    checked, receipt = await _checked_source_and_receipt(tmp_path)
    registered: dict = {}

    async def fake_register(**kwargs):
        registered.update(kwargs)
        return SimpleNamespace(record=SimpleNamespace(proof_id="proof_1"))

    monkeypatch.setattr(proof_registration, "register_verified_lean_proof", fake_register)
    coordinator = Coordinator()
    submission = SimpleNamespace(
        submission_id="submission-1",
        submitter_id=1,
        content="proof",
        metadata={"brainstorm_lean_proof": _proof_payload(checked, receipt)},
    )
    coordinator.is_running = True
    coordinator._check_and_update_pause_state = mock.AsyncMock()
    coordinator._handle_acceptance = mock.AsyncMock()
    rejected = []

    async def reject(item, result):
        rejected.append((item, result.decision))
        coordinator.is_running = False

    coordinator._handle_rejection = reject
    coordinator.validator = SimpleNamespace(
        user_prompt="Prove True.",
        validate_batch=mock.AsyncMock(return_value=[SimpleNamespace(decision="reject")])
    )
    monkeypatch.setattr(
        coordinator_module.queue_manager, "dequeue_batch", mock.AsyncMock(return_value=[submission])
    )

    await coordinator._validator_loop()

    assert rejected == [(submission, "reject")]
    coordinator._handle_acceptance.assert_not_awaited()

    await coordinator._register_brainstorm_proof(submission, accepted=False)

    assert registered["lean_code"] == checked
    # Not a brainstorm entry, so it must not look like submission number N.
    assert registered["theorem_id"] == "brainstorm_rejected_submission-1"
    assert coordinator.total_acceptances == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["provider", "overflow", "stop"])
async def test_rejected_proof_survives_an_unfinished_novelty_review(
    tmp_path, monkeypatch, interruption
):
    checked, receipt = await _checked_source_and_receipt(tmp_path)
    calls: list[dict] = []
    reviewing = asyncio.Event()

    async def fake_register(**kwargs):
        calls.append(kwargs)
        if "novelty_classification" not in kwargs:
            if interruption == "provider":
                raise FreeModelExhaustedError("All free model options exhausted.")
            if interruption == "overflow":
                raise ValueError("Proof novelty classification context overflow: too large")
            reviewing.set()
            await asyncio.sleep(60)
        return SimpleNamespace(record=SimpleNamespace(proof_id="proof_1"))

    monkeypatch.setattr(proof_registration, "register_verified_lean_proof", fake_register)
    monkeypatch.setattr(
        "backend.autonomous.memory.proof_database.manual_proof_database.get_all_proofs",
        mock.AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "backend.autonomous.memory.proof_database.proof_database.get_all_proofs",
        mock.AsyncMock(return_value=[]),
    )
    batch = [
        SimpleNamespace(
            submission_id=f"submission-{index}",
            submitter_id=1,
            metadata={"brainstorm_lean_proof": _proof_payload(checked, receipt)},
        )
        for index in range(2)
    ]
    coordinator = Coordinator()

    async def handle_rejection(submission, _result):
        await coordinator._register_brainstorm_proof(submission, accepted=False)

    coordinator._handle_rejection = handle_rejection
    task = asyncio.create_task(
        coordinator._process_validation_results(
            batch, [SimpleNamespace(decision="reject")] * 2
        )
    )
    if interruption == "stop":
        await asyncio.wait_for(reviewing.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task

    # Both proofs of the batch are kept, also the one a stop never reached.
    stored = [call for call in calls if "novelty_classification" in call]
    assert [call["theorem_id"] for call in stored] == [
        "brainstorm_rejected_submission-0",
        "brainstorm_rejected_submission-1",
    ]
    assert all(call["novelty_classification"][0] == "not_novel" for call in stored)
    assert all(call["lean_code"] == checked for call in stored)


@pytest.mark.asyncio
async def test_acceptance_cap_keeps_verified_proofs_later_in_the_batch():
    coordinator = Coordinator()
    coordinator._store_unreviewed_proofs = mock.AsyncMock()
    coordinator._brainstorm_proof_source_id = lambda: "brainstorm_at_stop"
    coordinator._handle_rejection = mock.AsyncMock()

    async def accept(_submission, _result):
        coordinator._acceptance_cap_reached = True

    coordinator._handle_acceptance = accept
    first = SimpleNamespace(metadata={})
    proof = SimpleNamespace(metadata={"brainstorm_lean_proof": {"lean_code": "x"}})
    plain = SimpleNamespace(metadata=None)

    await coordinator._process_validation_results(
        [first, proof, plain],
        [SimpleNamespace(decision="accept")] + [SimpleNamespace(decision="reject")] * 2,
    )

    coordinator._store_unreviewed_proofs.assert_awaited_once_with([proof], "brainstorm_at_stop")


@pytest.mark.asyncio
async def test_accepted_proof_survives_a_stop_during_its_novelty_review(tmp_path, monkeypatch):
    checked, receipt = await _checked_source_and_receipt(tmp_path)
    calls: list[dict] = []
    reviewing = asyncio.Event()

    async def fake_register(**kwargs):
        calls.append(kwargs)
        if "novelty_classification" not in kwargs:
            reviewing.set()
            await asyncio.sleep(60)
        return SimpleNamespace(record=SimpleNamespace(proof_id="proof_1"))

    monkeypatch.setattr(proof_registration, "register_verified_lean_proof", fake_register)
    for database in ("manual_proof_database", "proof_database"):
        monkeypatch.setattr(
            f"backend.autonomous.memory.proof_database.{database}.get_all_proofs",
            mock.AsyncMock(return_value=[]),
        )
    submission = SimpleNamespace(
        submission_id="submission-1",
        submitter_id=1,
        metadata={"brainstorm_lean_proof": _proof_payload(checked, receipt)},
    )
    coordinator = Coordinator()

    async def handle_acceptance(accepted, _result):
        # The entry reaches the brainstorm database before its proof is registered.
        coordinator.total_acceptances += 1
        accepted.metadata[coordinator_module._BRAINSTORM_ENTRY_ADDED] = True
        await coordinator._register_brainstorm_proof(accepted, accepted=True)

    coordinator._handle_acceptance = handle_acceptance
    task = asyncio.create_task(
        coordinator._process_validation_results([submission], [SimpleNamespace(decision="accept")])
    )
    await asyncio.wait_for(reviewing.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Stored without a review, and still linked to its brainstorm entry.
    stored = [call for call in calls if "novelty_classification" in call]
    assert [call["theorem_id"] for call in stored] == ["brainstorm_submission_1"]
    assert stored[0]["novelty_classification"][0] == "not_novel"
    assert stored[0]["lean_code"] == checked
    assert submission.metadata["proof_id"] == "proof_1"


@pytest.mark.asyncio
async def test_acceptance_cap_keeps_the_verified_proof_it_turned_away():
    coordinator = Coordinator()
    coordinator._store_unreviewed_proofs = mock.AsyncMock()
    coordinator._brainstorm_proof_source_id = lambda: "brainstorm_at_stop"

    async def accept(_submission, _result):
        coordinator._acceptance_cap_reached = True

    coordinator._handle_acceptance = accept
    proof = SimpleNamespace(metadata={"brainstorm_lean_proof": {"lean_code": "x"}})

    await coordinator._process_validation_results([proof], [SimpleNamespace(decision="accept")])

    coordinator._store_unreviewed_proofs.assert_awaited_once_with([proof], "brainstorm_at_stop")
