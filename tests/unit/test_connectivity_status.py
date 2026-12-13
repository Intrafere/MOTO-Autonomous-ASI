import asyncio
from pathlib import Path
from unittest import mock

import pytest

from backend.api.routes import connectivity
from backend.api.routes.connectivity import (
    ConnectivityToggleRequest,
    _BackgroundStatus,
    _syntheticlib4_is_outdated,
)
from backend.shared.config import system_config
from backend.shared.proof_search.indexer import ProofSearchIndexer
from backend.shared.proof_search.models import UnifiedProofSearchRecord
from backend.shared.proof_search.search_service import ProofSearchService


def _manual_record(index: int) -> UnifiedProofSearchRecord:
    return UnifiedProofSearchRecord(
        search_id=f"manual:proof_{index}",
        corpus="manual",
        corpus_scope="history",
        source_kind="verified_proof",
        proof_id=f"proof_{index}",
        source_title=f"Proof Source {index}",
        display_title=f"Helper {index}",
        theorem_name=f"Helper{index}",
        theorem_statement=f"theorem helper_{index} : True",
        lean_code="import Mathlib\n\ntheorem helper : True := by\n  trivial\n",
        lean_code_hash=f"code_hash_{index}",
        theorem_statement_hash=f"stmt_hash_{index}",
        imports=["Mathlib"],
        verified=True,
        canonical_uri=f"moto://proofs/proof_{index}",
    )


async def _settle_background_tasks() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_connectivity_status_answers_from_memory_and_refreshes_in_background(
    tmp_path: Path,
) -> None:
    """The status route never waits on LM Studio, vLLM, or a proof-store walk/index rebuild."""
    release = asyncio.Event()
    lm_studio_probe = {"status": "ACTIVE", "active": True, "available": True, "models": ["m"]}
    vllm_probe = {"status": "inactive", "active": False, "configured": True, "available": False}

    async def slow_lm_studio() -> dict:
        await release.wait()
        return lm_studio_probe

    async def slow_vllm() -> dict:
        await release.wait()
        return vllm_probe

    service = ProofSearchService(index_path=tmp_path / "proof_search.sqlite")
    ensure_index_calls = 0

    async def slow_ensure_index() -> None:
        nonlocal ensure_index_calls
        ensure_index_calls += 1
        await release.wait()
        await asyncio.to_thread(
            ProofSearchIndexer(service.index_path).rebuild,
            [_manual_record(1), _manual_record(2)],
        )

    previous = (system_config.generic_mode, system_config.agent_conversation_memory_enabled)
    system_config.generic_mode = False
    system_config.agent_conversation_memory_enabled = True
    try:
        with (
            mock.patch.object(connectivity, "_lm_studio_status", slow_lm_studio),
            mock.patch.object(connectivity, "_vllm_status", slow_vllm),
            mock.patch.object(
                connectivity,
                "_lm_studio_snapshot",
                _BackgroundStatus("LM Studio", lambda: connectivity._lm_studio_status(), {"status": "starting"}),
            ),
            mock.patch.object(
                connectivity,
                "_vllm_snapshot",
                _BackgroundStatus("vLLM", lambda: connectivity._vllm_status(), {"status": "starting"}),
            ),
            mock.patch.object(connectivity, "proof_search_service", service),
            mock.patch.object(service, "_ensure_index", slow_ensure_index),
            mock.patch.object(
                service,
                "overview",
                side_effect=AssertionError("status must not build a proof-search overview"),
            ),
            mock.patch.object(
                connectivity,
                "_openrouter_oauth_status",
                mock.AsyncMock(return_value={"status": "inactive"}),
            ),
        ):
            # The probes are still blocked, so a route that awaited them would hang here.
            first = await asyncio.wait_for(connectivity.get_connectivity_status(), timeout=5)
            assert first["inference"]["lm_studio"]["status"] == "starting"
            assert first["inference"]["vllm"]["status"] == "starting"
            memory = first["skills"]["agent_conversation_memory"]
            assert memory["ready"] is True
            assert "local_records" not in memory

            # A second poll while the refreshes run starts no duplicate work.
            await asyncio.wait_for(connectivity.get_connectivity_status(), timeout=5)
            await _settle_background_tasks()
            assert ensure_index_calls == 1

            release.set()
            await _settle_background_tasks()
            task = service._corpus_counts_task
            assert task is not None
            await asyncio.wait_for(task, timeout=5)

            second = await asyncio.wait_for(connectivity.get_connectivity_status(), timeout=5)
            # Let the refreshes the second poll started finish while the probes are still faked.
            await _settle_background_tasks()
            await asyncio.wait_for(service._corpus_counts_task, timeout=5)
    finally:
        system_config.generic_mode, system_config.agent_conversation_memory_enabled = previous

    assert second["inference"]["lm_studio"] == lm_studio_probe
    assert second["inference"]["vllm"] == vllm_probe
    memory = second["skills"]["agent_conversation_memory"]
    assert memory["local_records"] == 2
    assert memory["local_corpora"] == {"manual": 2}


@pytest.mark.asyncio
async def test_proof_search_corpus_counts_follow_the_active_index_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = ProofSearchService()
    with monkeypatch.context() as patch:
        patch.setattr(system_config, "data_dir", str(tmp_path / "first"))
        assert service.cached_corpus_counts() is None
        index_path = service.index_path
        index_path.parent.mkdir(parents=True)
        await asyncio.to_thread(ProofSearchIndexer(index_path).rebuild, [_manual_record(1)])
        with mock.patch.object(service, "_ensure_index", mock.AsyncMock()):
            service.refresh_corpus_counts_in_background()
            await service._corpus_counts_task
        assert service.cached_corpus_counts() == {"manual": 1}

        # A different data root has not been counted yet.
        patch.setattr(system_config, "data_dir", str(tmp_path / "second"))
        assert service.cached_corpus_counts() is None


@pytest.mark.asyncio
async def test_failed_corpus_count_refresh_keeps_previous_counts(tmp_path: Path) -> None:
    service = ProofSearchService(index_path=tmp_path / "proof_search.sqlite")
    await asyncio.to_thread(ProofSearchIndexer(service.index_path).rebuild, [_manual_record(1)])
    with mock.patch.object(service, "_ensure_index", mock.AsyncMock()):
        service.refresh_corpus_counts_in_background()
        await service._corpus_counts_task
    with mock.patch.object(service, "_ensure_index", mock.AsyncMock(side_effect=OSError("busy"))):
        service.refresh_corpus_counts_in_background()
        await service._corpus_counts_task
    assert service.cached_corpus_counts() == {"manual": 1}
    assert service.corpus_count_refresh_failure() == "OSError"

    previous = (system_config.generic_mode, system_config.agent_conversation_memory_enabled)
    system_config.generic_mode = False
    system_config.agent_conversation_memory_enabled = True
    try:
        with (
            mock.patch.object(connectivity, "proof_search_service", service),
            mock.patch.object(service, "refresh_corpus_counts_in_background"),
        ):
            memory = await connectivity._agent_conversation_memory_status()
    finally:
        system_config.generic_mode, system_config.agent_conversation_memory_enabled = previous
    # A failing index stays visible rather than reporting ready from stale counts.
    assert memory["status"] == "error"
    assert memory["ready"] is False
    assert "busy" not in memory["message"]

    with mock.patch.object(service, "_ensure_index", mock.AsyncMock()):
        service.refresh_corpus_counts_in_background()
        await service._corpus_counts_task
    assert service.corpus_count_refresh_failure() is None


def test_syntheticlib4_outdated_when_cached_snapshot_has_expired_membership() -> None:
    assert _syntheticlib4_is_outdated(
        {
            "credential_configured": True,
            "auth_mode": "api_key",
            "authenticated": True,
            "membership_active": False,
        },
        ready=True,
    )


def test_syntheticlib4_inactive_runtime_is_not_outdated_without_a_ready_snapshot() -> None:
    assert not _syntheticlib4_is_outdated(
        {
            "credential_configured": False,
            "auth_mode": "inactive",
            "authenticated": False,
            "membership_active": False,
        },
        ready=False,
    )


def test_syntheticlib4_local_snapshot_with_explicit_membership_failure_is_outdated() -> None:
    assert _syntheticlib4_is_outdated(
        {
            "credential_configured": False,
            "auth_mode": "local_snapshot",
            "authenticated": True,
            "membership_active": False,
        },
        ready=True,
    )


def test_syntheticlib4_expired_access_timestamp_is_outdated() -> None:
    assert _syntheticlib4_is_outdated(
        {
            "credential_configured": True,
            "auth_mode": "api_key",
            "authenticated": True,
            "membership_active": True,
            "access_expires_at": "2000-01-01T00:00:00Z",
        },
        ready=True,
    )


def test_syntheticlib4_future_access_timestamp_is_not_outdated() -> None:
    assert not _syntheticlib4_is_outdated(
        {
            "credential_configured": True,
            "auth_mode": "api_key",
            "authenticated": True,
            "membership_active": True,
            "access_expires_at": "2999-01-01T00:00:00Z",
        },
        ready=True,
    )


@pytest.mark.asyncio
async def test_prelaunch_connectivity_status_does_not_read_credentials() -> None:
    previous = (
        system_config.syntheticlib_product_state,
        system_config.syntheticlib_developer_preview_authorized,
        system_config.generic_mode,
    )
    system_config.syntheticlib_product_state = "coming_soon"
    system_config.syntheticlib_developer_preview_authorized = False
    system_config.generic_mode = False
    try:
        with mock.patch.object(
            connectivity.syntheticlib4_client,
            "get_status",
            side_effect=AssertionError("credential status must not be read"),
        ) as get_status:
            result = await connectivity._syntheticlib4_status()
    finally:
        (
            system_config.syntheticlib_product_state,
            system_config.syntheticlib_developer_preview_authorized,
            system_config.generic_mode,
        ) = previous

    assert result["status"] == "coming soon"
    assert result["runtime_available"] is False
    get_status.assert_not_called()


@pytest.mark.asserts_law("assistant.disable_clears_live_pack")
@pytest.mark.asyncio
async def test_disabling_session_history_clears_live_and_durable_assistant_state() -> None:
    old_enabled = system_config.agent_conversation_memory_enabled
    try:
        with (
            mock.patch.object(connectivity, "_workflow_is_active", return_value=False),
            mock.patch.object(connectivity, "save_connectivity_runtime_settings"),
            mock.patch.object(
                connectivity.assistant_proof_search_coordinator,
                "stop_all",
                new=mock.AsyncMock(),
            ) as stop_all,
            mock.patch.object(
                connectivity.assistant_proof_search_coordinator,
                "clear_cooldown_state",
                new=mock.AsyncMock(),
            ) as clear_cooldown_state,
            mock.patch.object(
                connectivity,
                "get_connectivity_status",
                new=mock.AsyncMock(return_value={"success": True}),
            ),
        ):
            result = await connectivity.update_connectivity_toggles(
                ConnectivityToggleRequest(agent_conversation_memory_enabled=False)
            )
    finally:
        system_config.agent_conversation_memory_enabled = old_enabled

    assert result == {"success": True}
    stop_all.assert_awaited_once_with(
        clear_packs=True,
        broadcast=True,
        reason="agent_conversation_memory_disabled",
    )
    clear_cooldown_state.assert_awaited_once_with()

