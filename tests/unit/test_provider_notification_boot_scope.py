"""Retry-wait provider notifications are scoped to the backend process that recorded them."""
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.api.routes import cloud_access as cloud_access_route
from backend.shared import provider_notification_store as store
from backend.shared.config import system_config


@pytest.fixture
def temp_data_dir(tmp_path):
    old_data_dir = system_config.data_dir
    system_config.data_dir = str(tmp_path)
    try:
        yield tmp_path
    finally:
        system_config.data_dir = old_data_dir


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _retry_payload(attempt: int = 1) -> dict:
    return {
        "provider": "openrouter",
        "provider_label": "OpenRouter",
        "role_id": "autonomous_proof_candidate_list_validator_manual",
        "model": "vendor/test-model",
        "reason": "rate_limited",
        "recoverable": True,
        "message": "OpenRouter API call will retry after a 2-second cooldown.",
        "notification_kind": "provider_retry",
        "workflow_mode": "manual_proof_check",
        "source_type": "paper",
        "source_id": "session-a:paper-1",
        "event_id": f"provider_retry_cooldown:corr-1:{attempt}",
        "retry_attempt": attempt,
    }


def _repair_payload() -> dict:
    return {
        "provider": "xai_grok_oauth",
        "provider_label": "xAI Grok",
        "role_id": "autonomous_writer",
        "model": "grok-test",
        "reason": "auth_failed",
        "message": "Reconnect xAI Grok in OpenRouter/OAuth.",
        "workflow_mode": "autonomous",
    }


def _stored_rows(data_dir: Path) -> list:
    path = Path(data_dir, store.PROVIDER_NOTIFICATIONS_FILENAME)
    return json.loads(path.read_text(encoding="utf-8"))["notifications"]


def _simulate_backend_restart(monkeypatch) -> None:
    monkeypatch.setattr(store, "_PROCESS_BOOT_ID", "a-later-process")


def test_current_process_retry_rows_are_listed_without_boot_id(temp_data_dir):
    returned = store.record_provider_notification("provider_retry_cooldown", _retry_payload())

    assert "_process_boot_id" not in returned
    [listed] = store.list_provider_notifications()
    assert listed["event_id"] == "provider_retry_cooldown:corr-1:1"
    assert "_process_boot_id" not in listed
    # The stamp lives only in storage.
    [row] = _stored_rows(temp_data_dir)
    assert row["_process_boot_id"] == store._PROCESS_BOOT_ID


def test_earlier_process_retry_rows_are_omitted_and_pruned(temp_data_dir, monkeypatch):
    store.record_provider_notification("provider_retry_cooldown", _retry_payload(1))
    store.record_provider_notification("oauth_provider_error", _repair_payload())

    _simulate_backend_restart(monkeypatch)
    listed = store.list_provider_notifications()

    assert [item["event_type"] for item in listed] == ["oauth_provider_error"]
    assert [row["event_type"] for row in _stored_rows(temp_data_dir)] == ["oauth_provider_error"]

    # A retry wait in the new process is listed again.
    store.record_provider_notification("provider_retry_cooldown", _retry_payload(2))
    listed = store.list_provider_notifications()
    assert [item.get("retry_attempt") for item in listed] == [None, 2]


def test_legacy_retry_rows_without_boot_id_are_omitted(temp_data_dir):
    legacy_retry = {
        "id": "provider_retry_cooldown:old:1",
        "notification_key": "provider_retry_cooldown:old:1",
        "event_type": "provider_retry_cooldown",
        "legacy_event_type": "provider_retry_cooldown",
        "created_at": _now_iso(),
        "provider": "openrouter",
        "role_id": "autonomous_writer",
        "reason": "rate_limited",
        "workflow_mode": "manual_proof_check",
    }
    legacy_usage_limit = {
        "id": "openai_codex:writer:usage_limit_reached:*",
        "notification_key": "openai_codex:writer:usage_limit_reached:*",
        "event_type": "oauth_provider_usage_limited",
        "created_at": _now_iso(),
        "provider": "openai_codex_oauth",
        "role_id": "autonomous_writer",
        "reason": "usage_limit_reached",
        "cooldown_until": 4_102_444_800,
        "workflow_mode": "autonomous",
    }
    Path(temp_data_dir, store.PROVIDER_NOTIFICATIONS_FILENAME).write_text(
        json.dumps({"notifications": [legacy_retry, legacy_usage_limit]}),
        encoding="utf-8",
    )

    assert store.list_provider_notifications() == [legacy_usage_limit]


def test_recovery_routes_omit_earlier_process_retry_rows(temp_data_dir, monkeypatch):
    store.record_provider_notification("provider_retry_cooldown", _retry_payload())
    store.record_provider_notification("oauth_provider_error", _repair_payload())
    _simulate_backend_restart(monkeypatch)

    for route in (
        cloud_access_route.get_provider_recovery_events,
        cloud_access_route.get_provider_notifications,
    ):
        response = cloud_access_route.ProviderNotificationsResponse.model_validate(
            asyncio.run(route())
        )
        assert [record.event_type for record in response.notifications] == ["oauth_provider_error"]
        assert all(
            "_process_boot_id" not in record.model_dump() for record in response.notifications
        )


def test_earlier_process_retry_rows_free_capacity_for_new_rows(temp_data_dir, monkeypatch):
    for attempt in range(1, store.MAX_PROVIDER_NOTIFICATIONS + 1):
        store.record_provider_notification("provider_retry_cooldown", _retry_payload(attempt))
    _simulate_backend_restart(monkeypatch)

    store.record_provider_notification("oauth_provider_error", _repair_payload())

    assert [row["event_type"] for row in _stored_rows(temp_data_dir)] == ["oauth_provider_error"]
