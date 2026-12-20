"""Durable non-secret provider/OAuth notifications for frontend recovery."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.shared.config import system_config
from backend.shared.log_redaction import redact_log_text

logger = logging.getLogger(__name__)

PROVIDER_NOTIFICATIONS_FILENAME = "provider_notifications.json"
MAX_PROVIDER_NOTIFICATIONS = 20
PROVIDER_NOTIFICATION_TTL_SECONDS = 7 * 24 * 60 * 60
PROVIDER_NOTIFICATION_WORKFLOW_MODES = frozenset(
    {"autonomous", "aggregator", "compiler", "leanoj", "manual_proof_check", "translation"}
)
# Auto Top-p Translate runs beside the workflows and retries without a cap, so
# its notifications are capped separately and are evicted first, keeping room
# for the workflow notifications that page reloads recover.
BACKGROUND_NOTIFICATION_WORKFLOW_MODE = "translation"
MAX_BACKGROUND_PROVIDER_NOTIFICATIONS = 5
# A retry wait belongs to the backend process that ran it: once that process is
# gone the wait, and any process-local manual proof run it served, has nothing
# to recover. Retry rows are stamped with this process's boot id in storage
# only, and rows from an earlier process (or legacy rows without a stamp) are
# dropped instead of being replayed into Live Activity on reconnect.
RETRY_WAIT_EVENT_TYPE = "provider_retry_cooldown"
_PROCESS_BOOT_ID_FIELD = "_process_boot_id"
_PROCESS_BOOT_ID = uuid.uuid4().hex
# Route identity fields stored right after ``model``. ``route_identity`` holds
# the composed display prefix and must fit it byte-for-byte (composer cap 480).
_ROUTE_IDENTITY_TEXT_LIMITS = (
    ("model_role_id", 160),
    ("role_label", 160),
    ("route_kind", 40),
    ("configured_host_provider", 80),
    ("effective_host_provider", 120),
    ("host_routing", 20),
    ("provider_request_id", 80),
    ("route_identity", 600),
)

_store_lock = threading.Lock()


def _notifications_path() -> Path:
    return Path(system_config.data_dir) / PROVIDER_NOTIFICATIONS_FILENAME


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _coerce_created_at(value: Any) -> str:
    raw = str(value or "").strip()
    return raw or _now_iso()


def _notification_age_seconds(notification: dict[str, Any], now: float) -> float:
    raw = str(notification.get("created_at") or notification.get("timestamp") or "").strip()
    if not raw:
        return 0.0
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, now - parsed.timestamp())


def _read_payload() -> dict[str, Any]:
    path = _notifications_path()
    try:
        if not path.exists():
            return {"notifications": []}
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Ignoring corrupt provider notifications file %s: %s", redact_log_text(path, 240), exc)
        return {"notifications": []}
    except OSError as exc:
        logger.warning("Failed to read provider notifications file %s: %s", redact_log_text(path, 240), exc)
        return {"notifications": []}
    return payload if isinstance(payload, dict) else {"notifications": []}


def _write_payload(payload: dict[str, Any]) -> bool:
    path = _notifications_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.tmp")
        temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp_path.replace(path)
        return True
    except OSError as exc:
        logger.warning("Failed to persist provider notifications file %s: %s", redact_log_text(path, 240), exc)
        return False


def _is_retry_wait_notification(notification: dict[str, Any]) -> bool:
    return RETRY_WAIT_EVENT_TYPE in (
        notification.get("event_type"),
        notification.get("legacy_event_type"),
    )


def _is_earlier_process_retry_wait(notification: dict[str, Any]) -> bool:
    return (
        _is_retry_wait_notification(notification)
        and notification.get(_PROCESS_BOOT_ID_FIELD) != _PROCESS_BOOT_ID
    )


def _public_notification(notification: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in notification.items() if key != _PROCESS_BOOT_ID_FIELD}


def _clean_notifications(notifications: list[Any]) -> list[dict[str, Any]]:
    now = time.time()
    cleaned: list[dict[str, Any]] = []
    for item in notifications:
        if not isinstance(item, dict):
            continue
        if _notification_age_seconds(item, now) > PROVIDER_NOTIFICATION_TTL_SECONDS:
            continue
        if _is_earlier_process_retry_wait(item):
            continue
        if item.get("reason") == "usage_limit_reached":
            raw_cooldown_until = item.get("cooldown_until") or item.get("resets_at")
            try:
                cooldown_until = int(raw_cooldown_until)
            except (TypeError, ValueError):
                cooldown_until = 0
            if cooldown_until and cooldown_until <= int(now):
                continue
        cleaned.append(item)
    return _trim_notifications(cleaned)


def _is_background_notification(notification: dict[str, Any]) -> bool:
    return notification.get("workflow_mode") == BACKGROUND_NOTIFICATION_WORKFLOW_MODE


def _trim_notifications(notifications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the newest background notifications within their own cap, then fit the total.

    Over the total cap, background (translation) notifications are evicted
    before any workflow notification, oldest first.
    """
    background = [index for index, item in enumerate(notifications) if _is_background_notification(item)]
    dropped = set(background[:-MAX_BACKGROUND_PROVIDER_NOTIFICATIONS])
    kept = [item for index, item in enumerate(notifications) if index not in dropped]
    while len(kept) > MAX_PROVIDER_NOTIFICATIONS:
        oldest_background = next(
            (index for index, item in enumerate(kept) if _is_background_notification(item)),
            0,
        )
        del kept[oldest_background]
    return kept


def _safe_string(value: Any, max_chars: int = 700) -> str:
    text = redact_log_text(str(value or "")).strip()
    if max_chars is not None and max_chars >= 0 and len(text) > max_chars:
        if max_chars <= 3:
            return text[:max_chars]
        return text[: max_chars - 3] + "..."
    return text


def _stable_notification_key(provider: str, role_id: str, reason: str, model: str) -> str:
    parts = [provider, role_id, reason, model or "*"]
    return ":".join(part.replace(":", "_") for part in parts)


def record_provider_notification(event_type: str, payload: Dict[str, Any]) -> dict[str, Any]:
    """Persist a recoverable provider/OAuth notification and return the stored payload."""
    provider = _safe_string(payload.get("provider"), 120) or "oauth"
    role_id = _safe_string(payload.get("role_id"), 160) or provider
    reason = _safe_string(payload.get("reason"), 160) or "provider_error"
    model = _safe_string(payload.get("model"), 240)
    created_at = _coerce_created_at(payload.get("created_at") or payload.get("_serverTimestamp"))
    key_model = model
    if reason == "usage_limit_reached" and payload.get("cooldown_until") is not None:
        key_model = f"{model or '*'}@{payload.get('cooldown_until')}"
    explicit_key = _safe_string(
        payload.get("notification_key") or payload.get("event_id"),
        240,
    )
    notification_key = explicit_key or _stable_notification_key(provider, role_id, reason, key_model)
    notification_id = _safe_string(payload.get("id"), 240) or notification_key

    notification = {
        "id": notification_id,
        "notification_key": notification_key,
        "event_type": _safe_string(payload.get("event_type"), 120)
        or _safe_string(event_type, 120),
        "legacy_event_type": _safe_string(event_type, 120),
        "contract_version": max(1, int(payload.get("contract_version") or 1)),
        "created_at": created_at,
        "provider": provider,
        "provider_label": _safe_string(payload.get("provider_label"), 120),
        "role_id": role_id,
        "model": model,
    }
    for text_key, max_chars in _ROUTE_IDENTITY_TEXT_LIMITS:
        if payload.get(text_key) is not None:
            notification[text_key] = _safe_string(payload.get(text_key), max_chars)
    notification.update({
        "reason": reason,
        "recoverable": bool(payload.get("recoverable", False)),
        "message": _safe_string(payload.get("message"), 700),
        "error_summary": _safe_string(payload.get("error_summary"), 700),
        "oauth_error_message": _safe_string(payload.get("oauth_error_message"), 1800),
        "notification_kind": _safe_string(payload.get("notification_kind"), 80) or "oauth",
        "workflow_mode": (
            _safe_string(payload.get("workflow_mode"), 40)
            if _safe_string(payload.get("workflow_mode"), 40) in PROVIDER_NOTIFICATION_WORKFLOW_MODES
            else ""
        ),
        "run_id": _safe_string(payload.get("run_id"), 160),
        "title": _safe_string(payload.get("title"), 240),
        "terminal_guidance": _safe_string(payload.get("terminal_guidance"), 1800),
    })
    for text_key, max_chars in (
        ("event_id", 240),
        ("correlation_id", 240),
        ("task_id", 160),
        ("retry_layer", 40),
        ("recovery_action", 80),
        ("configured_provider", 120),
        ("configured_model", 240),
        ("effective_provider", 120),
        ("effective_model", 240),
        ("fallback_provider", 120),
        ("source_type", 40),
        ("source_id", 240),
        ("proof_run_id", 120),
    ):
        if text_key in payload:
            notification[text_key] = _safe_string(payload.get(text_key), max_chars)
    for numeric_key in (
        "retry_attempt",
        "max_attempts",
        "retry_after_seconds",
        "resets_at",
        "resets_in_seconds",
        "cooldown_until",
    ):
        raw_value = payload.get(numeric_key)
        if raw_value is None:
            continue
        try:
            notification[numeric_key] = int(raw_value)
        except (TypeError, ValueError):
            continue
    if "fallback_model" in payload:
        notification["fallback_model"] = _safe_string(payload.get("fallback_model"), 240)
    if "plan_type" in payload:
        notification["plan_type"] = _safe_string(payload.get("plan_type"), 120)

    stored_notification = dict(notification)
    if _is_retry_wait_notification(stored_notification):
        stored_notification[_PROCESS_BOOT_ID_FIELD] = _PROCESS_BOOT_ID

    with _store_lock:
        stored_payload = _read_payload()
        notifications = _clean_notifications(stored_payload.get("notifications") or [])
        notifications = [
            item for item in notifications
            if item.get("notification_key") != notification_key and item.get("id") != notification_id
        ]
        notifications.append(stored_notification)
        trimmed = _trim_notifications(notifications)
        # A background notification can be trimmed in the same write that adds it.
        retained = any(item is stored_notification for item in trimmed)
        stored_payload["notifications"] = trimmed
        written = _write_payload(stored_payload)
        persisted = written and retained

    notification["persistence_status"] = "durable" if persisted else "degraded"
    notification["persistence_degraded"] = not persisted
    if not persisted:
        persistence_detail = (
            "Live activity was delivered, but recovery storage keeps workflow notifications "
            "first, so this background notification was not stored."
            if written
            else "Live activity was delivered, but durable recovery storage was unavailable."
        )
        notification["persistence_detail"] = persistence_detail
        notification["activity_detail"] = persistence_detail
        notification["message"] = " ".join(
            part for part in (notification.get("message", ""), persistence_detail) if part
        )
    return notification


def clear_usage_limit_notifications() -> int:
    """Drop stored usage-limit notifications once their cooldowns were cleared.

    A user's Start, Stop or Clear forgets every provider cooldown, so a page
    reload must not bring those usage-limit popups back. Returns rows removed.
    """
    with _store_lock:
        payload = _read_payload()
        notifications = [
            item for item in payload.get("notifications") or [] if isinstance(item, dict)
        ]
        kept = [item for item in notifications if item.get("reason") != "usage_limit_reached"]
        removed = len(notifications) - len(kept)
        if removed:
            payload["notifications"] = kept
            _write_payload(payload)
        return removed


def list_provider_notifications() -> List[dict[str, Any]]:
    """Return recent provider/OAuth notifications, newest last.

    Retry-wait rows recorded by an earlier backend process are omitted (and
    pruned from storage); every other notification is unchanged.
    """
    with _store_lock:
        payload = _read_payload()
        notifications = _clean_notifications(payload.get("notifications") or [])
        if len(notifications) != len(payload.get("notifications") or []):
            payload["notifications"] = notifications
            _write_payload(payload)
        return [_public_notification(item) for item in notifications]
