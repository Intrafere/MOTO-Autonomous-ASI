"""Per-run proof-check options: different proof/Validator models, the empty-round limit, and concurrency."""

import asyncio

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.api.routes import proofs as proofs_route
from backend.autonomous.core import proof_run_manager as manager_module
from backend.autonomous.core.proof_run_manager import (
    CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT,
    NO_DISCOVERY_LIMIT_TERMINAL_REASON,
    ProofRunManager,
)
from backend.shared.models import (
    ProofCheckRequest,
    ProofRoleConfigSnapshot,
    ProofRuntimeConfigSnapshot,
)


def _role(model_id: str, **overrides) -> ProofRoleConfigSnapshot:
    values = {
        "provider": "openrouter",
        "model_id": model_id,
        "context_window": 200_000,
        "max_output_tokens": 40_000,
    }
    values.update(overrides)
    return ProofRoleConfigSnapshot(**values)


def _snapshot() -> ProofRuntimeConfigSnapshot:
    return ProofRuntimeConfigSnapshot(
        brainstorm=_role("saved/proof-model"),
        paper=_role("saved/proof-model"),
        validator=_role("saved/validator"),
        assistant=_role("saved/assistant"),
    )


def _request(**fields) -> ProofCheckRequest:
    return ProofCheckRequest(source_type="paper", source_id="paper-1", **fields)


def test_override_replaces_only_the_proof_solving_slots():
    override = {
        "provider": "openrouter",
        "model_id": "other/prover",
        "context_window": 128_000,
        "max_output_tokens": 32_000,
        "supercharge_enabled": True,
        "supercharge_acceptance_depth": 2,
        "temperature": 0.4,
    }
    snapshot = proofs_route._apply_proof_model_override(
        _snapshot(),
        _request(proof_model_override=override),
    )

    for slot in (snapshot.brainstorm, snapshot.paper):
        assert slot.model_id == "other/prover"
        assert slot.context_window == 128_000
        assert slot.max_output_tokens == 32_000
        assert slot.supercharge_enabled is True
        assert slot.supercharge_acceptance_depth == 2
        assert slot.temperature == 0.4
    assert snapshot.brainstorm is not snapshot.paper
    assert snapshot.validator.model_id == "saved/validator"
    assert snapshot.assistant.model_id == "saved/assistant"


def test_override_model_id_is_trimmed():
    snapshot = proofs_route._apply_proof_model_override(
        _snapshot(),
        _request(proof_model_override={
            "provider": "openrouter",
            "model_id": "  other/prover ",
            "context_window": 128_000,
            "max_output_tokens": 32_000,
        }),
    )
    assert snapshot.brainstorm.model_id == snapshot.paper.model_id == "other/prover"


def test_no_override_keeps_the_resolved_snapshot():
    snapshot = _snapshot()
    assert proofs_route._apply_proof_model_override(snapshot, _request()) is snapshot


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model_id": "  "}, "Choose a model for this proof run."),
        ({"model_id": "\t"}, "Choose a model for this proof run."),
        (
            {"model_id": "other/prover", "context_window": 8_000, "max_output_tokens": 8_000},
            "This proof run's model max output tokens must be smaller than its context window.",
        ),
    ],
)
def test_unusable_override_is_rejected_with_a_clear_message(override, message):
    with pytest.raises(HTTPException) as caught:
        proofs_route._apply_proof_model_override(
            _snapshot(),
            _request(proof_model_override=override),
        )
    assert caught.value.status_code == 400
    assert caught.value.detail == message


def test_validator_override_replaces_only_the_validator_slot():
    snapshot = proofs_route._apply_proof_model_override(
        _snapshot(),
        _request(validator_model_override={
            "provider": "openrouter",
            "model_id": " other/validator ",
            "context_window": 100_000,
            "max_output_tokens": 20_000,
            "temperature": 0.2,
        }),
    )
    assert snapshot.validator.model_id == "other/validator"
    assert snapshot.validator.context_window == 100_000
    assert snapshot.validator.temperature == 0.2
    assert snapshot.brainstorm.model_id == snapshot.paper.model_id == "saved/proof-model"
    assert snapshot.assistant.model_id == "saved/assistant"


def test_both_overrides_apply_together():
    snapshot = proofs_route._apply_proof_model_override(
        _snapshot(),
        _request(
            proof_model_override={"model_id": "other/prover", "context_window": 128_000, "max_output_tokens": 32_000},
            validator_model_override={"model_id": "other/validator", "context_window": 100_000, "max_output_tokens": 20_000},
        ),
    )
    assert snapshot.paper.model_id == "other/prover"
    assert snapshot.validator.model_id == "other/validator"


def test_validator_override_keeps_an_unset_assistant_on_the_usual_validator():
    base = _snapshot().model_copy(update={"assistant": ProofRoleConfigSnapshot()})
    snapshot = proofs_route._apply_proof_model_override(
        base,
        _request(validator_model_override={"model_id": "other/validator", "context_window": 100_000, "max_output_tokens": 20_000}),
    )
    assert snapshot.validator.model_id == "other/validator"
    assert snapshot.assistant.model_id == "saved/validator"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model_id": " "}, "Choose a Validator model for this proof run."),
        (
            {"model_id": "other/validator", "context_window": 0, "max_output_tokens": 0},
            "This proof run's Validator model context window and max output tokens must be configured as positive integers.",
        ),
    ],
)
def test_unusable_validator_override_is_rejected(override, message):
    with pytest.raises(HTTPException) as caught:
        proofs_route._apply_proof_model_override(
            _snapshot(),
            _request(validator_model_override=override),
        )
    assert caught.value.status_code == 400
    assert caught.value.detail == message


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT), (0, None), (1, 1), (25, 25)],
)
def test_request_limit_maps_zero_to_unlimited(requested, expected):
    request = _request(run_mode="loop_with_pruning", no_discovery_round_limit=requested)
    assert proofs_route._request_no_discovery_round_limit(request) == expected


def test_negative_limit_is_rejected_by_the_request_model():
    with pytest.raises(ValidationError):
        _request(no_discovery_round_limit=-1)


@pytest.mark.parametrize("value", [-1, 1001])
def test_out_of_range_concurrency_is_rejected_by_the_request_model(value):
    with pytest.raises(ValidationError):
        _request(max_parallel_candidates=value)


def test_concurrency_defaults_to_the_saved_setting():
    assert _request().max_parallel_candidates is None


@pytest.mark.parametrize(
    ("override", "saved", "expected"),
    [(None, 6, 6), (None, 0, 0), (2, 6, 2), (0, 6, 0), (12, 3, 12)],
)
def test_run_concurrency_override_wins_over_the_saved_setting(monkeypatch, override, saved, expected):
    from backend.autonomous.core import proof_verification_stage as stage_module

    monkeypatch.setattr(stage_module.system_config, "proof_max_parallel_candidates", saved)
    assert stage_module.effective_max_parallel_candidates(override) == expected


@pytest.mark.asyncio
async def test_run_manual_forwards_the_run_concurrency(monkeypatch):
    from backend.autonomous.core.proof_verification_stage import ProofVerificationStage

    captured = {}

    async def _run(self, **kwargs):
        captured.update(kwargs)
        return "result"

    monkeypatch.setattr(ProofVerificationStage, "run", _run)
    stage = ProofVerificationStage.__new__(ProofVerificationStage)
    result = await stage.run_manual(
        content="text",
        source_type="paper",
        source_id="paper-1",
        user_prompt="prompt",
        submitter_model="m",
        submitter_context=1000,
        submitter_max_tokens=100,
        validator_model="v",
        validator_context=1000,
        validator_max_tokens=100,
        broadcast_fn=None,
        novel_proofs_db=None,
        max_parallel_candidates=3,
    )
    assert result == "result"
    assert captured["max_parallel_candidates"] == 3


async def _queue(manager: ProofRunManager, monkeypatch, run_mode: str, **kwargs):
    async def _reserve(*_args, **_kwargs):
        return None

    monkeypatch.setattr(manager_module.ProofVerificationStage, "reserve_source", _reserve)
    monkeypatch.setattr(manager_module.ProofVerificationStage, "release_source", _reserve)
    monkeypatch.setattr(manager_module.sleep_inhibitor, "acquire", lambda *_: None)
    monkeypatch.setattr(manager_module.sleep_inhibitor, "release", lambda *_: None)
    blocker = asyncio.Event()

    async def _worker(_control):
        await blocker.wait()

    response = await manager.queue(
        scope="manual",
        source_type="paper",
        source_id="paper-1",
        proof_store_id="manual:active",
        run_id="manual-run",
        worker=_worker,
        run_mode=run_mode,
        journal_activity=False,
        **kwargs,
    )
    return response, blocker


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_mode", "kwargs", "expected"),
    [
        ("loop_with_pruning", {}, CONTINUOUS_NO_DISCOVERY_ROUND_LIMIT),
        ("loop_with_pruning", {"no_discovery_round_limit": 3}, 3),
        ("loop_with_pruning", {"no_discovery_round_limit": None}, None),
        ("one_round", {"no_discovery_round_limit": 3}, None),
    ],
)
async def test_queue_records_the_requested_limit(monkeypatch, run_mode, kwargs, expected):
    manager = ProofRunManager()
    response, blocker = await _queue(manager, monkeypatch, run_mode, **kwargs)
    try:
        assert response.no_discovery_round_limit == expected
    finally:
        blocker.set()
        control = manager._runs[response.proof_run_id]
        await control.task


@pytest.mark.asyncio
async def test_queue_rejects_a_zero_limit_value(monkeypatch):
    manager = ProofRunManager()
    with pytest.raises(ValueError):
        await _queue(manager, monkeypatch, "loop_with_pruning", no_discovery_round_limit=0)


@pytest.mark.asyncio
async def test_unlimited_loop_never_ends_on_empty_rounds(monkeypatch):
    manager = ProofRunManager()
    response, blocker = await _queue(
        manager, monkeypatch, "loop_with_pruning", no_discovery_round_limit=None
    )
    control = manager._runs[response.proof_run_id]
    try:
        for round_number in range(1, 51):
            snapshot = await manager.complete_round(
                control,
                round_number=round_number,
                valid_candidate_count=0,
            )
        assert snapshot.consecutive_no_discovery_rounds == 50
        assert snapshot.terminal_reason != NO_DISCOVERY_LIMIT_TERMINAL_REASON
    finally:
        blocker.set()
        await control.task


@pytest.mark.asyncio
async def test_check_route_runs_the_chosen_model_and_forwards_the_limit(monkeypatch):
    captured = {}

    class _Database:
        async def get_live_context_run_id(self):
            return "manual-run"

        async def get_proof_set_revision(self):
            return 0

    class _Source:
        scope = "manual"
        proof_store_id = "manual:active"
        source_title = "Paper 1"
        proof_database = _Database()

        async def fingerprint(self):
            return "fingerprint"

    async def _snapshot_for(_request):
        return _snapshot()

    async def _source_for(_request, **_kwargs):
        return _Source()

    async def _queue(**kwargs):
        captured.update(kwargs)
        return "queued"

    async def _worker(request, control, snapshot, **_kwargs):
        captured["worker_snapshot"] = snapshot

    class _Lean:
        def start_workspace_bootstrap(self):
            captured["bootstrap"] = True

    monkeypatch.setattr(proofs_route.system_config, "lean4_enabled", True)
    monkeypatch.setattr(proofs_route, "_get_runtime_snapshot", _snapshot_for)
    monkeypatch.setattr(proofs_route, "_resolve_proof_source_adapter", _source_for)
    monkeypatch.setattr(proofs_route.proof_run_manager, "queue", _queue)
    monkeypatch.setattr(proofs_route, "_run_manual_proof_check", _worker)
    monkeypatch.setattr(proofs_route, "get_lean4_client", lambda: _Lean())

    result = await proofs_route.run_manual_proof_check(
        _request(
            run_mode="loop_with_pruning",
            no_discovery_round_limit=0,
            proof_model_override={
                "provider": "openrouter",
                "model_id": "other/prover",
                "context_window": 128_000,
                "max_output_tokens": 32_000,
            },
        )
    )

    assert result == "queued"
    assert captured["no_discovery_round_limit"] is None
    assert captured["run_mode"] == "loop_with_pruning"
    await captured["worker"](None)
    snapshot = captured["worker_snapshot"]
    assert snapshot.paper.model_id == "other/prover"
    assert snapshot.validator.model_id == "saved/validator"
