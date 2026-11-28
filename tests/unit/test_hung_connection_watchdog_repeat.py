"""The hung-call watchdog repeats its alert while a call runs and never cancels it."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Tuple

import pytest

from backend.shared.activity import normalize_activity_payload
from backend.shared.api_client_manager import APIClientManager

ROLE = "compiler_writer"
MODEL = "vendor/test-model"


def _manager() -> Tuple[APIClientManager, List[Tuple[str, Dict[str, Any]]]]:
    manager = APIClientManager()
    events: List[Tuple[str, Dict[str, Any]]] = []

    async def record(event: str, data: Dict[str, Any]) -> None:
        events.append((event, data))

    manager.set_broadcast_callback(record)
    return manager, events


def _alerts(events: List[Tuple[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    return [data for event, data in events if event == "hung_connection_alert"]


async def _wait_for_alerts(events, count: int) -> None:
    while len(_alerts(events)) < count:
        await asyncio.sleep(0.005)


def test_alert_repeats_with_distinct_identity_and_stops_after_completion():
    async def scenario():
        manager, events = _manager()
        release = asyncio.Event()

        async def slow_call() -> str:
            await release.wait()
            return "done"

        call = asyncio.create_task(manager._with_hung_connection_watchdog(
            slow_call(), role_id=ROLE, model=MODEL, provider="Test", timeout_seconds=0.02,
        ))
        await asyncio.wait_for(_wait_for_alerts(events, 3), timeout=5)
        assert not call.done()
        release.set()
        assert await call == "done"
        settled = len(_alerts(events))
        await asyncio.sleep(0.1)
        return _alerts(events), settled

    alerts, settled = asyncio.run(scenario())

    assert len(alerts) == settled, "the watchdog kept alerting after the call finished"
    assert [alert["alert_index"] for alert in alerts] == list(range(1, len(alerts) + 1))
    first = alerts[0]
    assert first["role_id"] == ROLE
    assert first["model"] == MODEL
    assert first["provider"] == "Test"
    assert "elapsed_minutes" in first and "message" in first
    event_ids = {alert["event_id"] for alert in alerts}
    assert len(event_ids) == len(alerts)
    activity_ids = {
        normalize_activity_payload("hung_connection_alert", alert)["activity_id"] for alert in alerts
    }
    assert len(activity_ids) == len(alerts)


def test_elapsed_minutes_follow_the_alert_schedule():
    async def scenario():
        manager, events = _manager()
        release = asyncio.Event()

        async def slow_call() -> str:
            await release.wait()
            return "done"

        real_sleep = asyncio.sleep

        async def fast_sleep(_delay: float) -> None:
            await real_sleep(0)

        asyncio.sleep = fast_sleep
        try:
            call = asyncio.create_task(manager._with_hung_connection_watchdog(
                slow_call(), role_id=ROLE, model=MODEL, provider="Test",
            ))
            while len(_alerts(events)) < 3:
                await real_sleep(0)
            release.set()
            await call
        finally:
            asyncio.sleep = real_sleep
        return _alerts(events)

    alerts = asyncio.run(scenario())

    assert [alert["elapsed_minutes"] for alert in alerts[:3]] == [25, 50, 75]
    assert "running for 50+ minutes" in alerts[1]["message"]


def test_watchdog_never_cancels_the_call_and_is_cleaned_up_on_cancel():
    async def scenario():
        manager, events = _manager()
        started = asyncio.Event()
        finished_normally = asyncio.Event()

        async def call_body() -> str:
            started.set()
            await asyncio.sleep(0.15)
            finished_normally.set()
            return "ok"

        result = await manager._with_hung_connection_watchdog(
            call_body(), role_id=ROLE, model=MODEL, provider="Test", timeout_seconds=0.01,
        )
        assert result == "ok" and finished_normally.is_set()
        completed_alerts = len(_alerts(events))

        before = set(asyncio.all_tasks())
        never = asyncio.Event()
        outer = asyncio.create_task(manager._with_hung_connection_watchdog(
            never.wait(), role_id=ROLE, model=MODEL, provider="Test", timeout_seconds=0.01,
        ))
        await asyncio.wait_for(_wait_for_alerts(events, completed_alerts + 2), timeout=5)
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        after_cancel = len(_alerts(events))
        await asyncio.sleep(0.05)
        leftover = {
            task for task in asyncio.all_tasks()
            if task not in before and task is not asyncio.current_task() and not task.done()
        }
        return completed_alerts, after_cancel, len(_alerts(events)), leftover

    completed_alerts, after_cancel, final_count, leftover = asyncio.run(scenario())

    assert completed_alerts >= 2
    assert final_count == after_cancel
    assert not leftover


def test_non_positive_interval_alerts_once():
    async def scenario():
        manager, events = _manager()

        async def slow_call() -> str:
            await asyncio.wait_for(_wait_for_alerts(events, 1), timeout=5)
            for _ in range(20):
                await asyncio.sleep(0)
            return "done"

        await manager._with_hung_connection_watchdog(
            slow_call(), role_id=ROLE, model=MODEL, provider="Test", timeout_seconds=0,
        )
        return _alerts(events)

    alerts = asyncio.run(scenario())

    assert len(alerts) == 1
    assert alerts[0]["elapsed_minutes"] == 0


def test_a_failed_alert_does_not_stop_later_repeats():
    async def scenario():
        manager = APIClientManager()
        attempts: List[Dict[str, Any]] = []

        async def flaky(event: str, data: Dict[str, Any]) -> None:
            if event != "hung_connection_alert":
                return
            attempts.append(data)
            if len(attempts) == 1:
                raise RuntimeError("socket closed")

        manager.set_broadcast_callback(flaky)

        async def slow_call() -> str:
            while len(attempts) < 3:
                await asyncio.sleep(0.005)
            return "done"

        result = await asyncio.wait_for(manager._with_hung_connection_watchdog(
            slow_call(), role_id=ROLE, model=MODEL, provider="Test", timeout_seconds=0.01,
        ), timeout=5)
        return result, attempts

    result, attempts = asyncio.run(scenario())

    assert result == "done"
    assert [alert["alert_index"] for alert in attempts[:3]] == [1, 2, 3]


def test_translation_role_alert_keeps_translation_workflow_mode():
    async def scenario():
        manager, events = _manager()

        async def slow_call() -> str:
            await asyncio.wait_for(_wait_for_alerts(events, 2), timeout=5)
            return "done"

        await manager._with_hung_connection_watchdog(
            slow_call(), role_id="translation_submitter", model=MODEL, provider="Test",
            timeout_seconds=0.01,
        )
        return _alerts(events)

    alerts = asyncio.run(scenario())

    assert len(alerts) >= 2
    assert all(alert.get("workflow_mode") == "translation" for alert in alerts)
