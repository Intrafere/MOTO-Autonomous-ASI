"""OpenRouter sends every call for one model at once; MOTO adds no client-side cap."""
import asyncio

import pytest

from backend.shared.config import system_config
from backend.shared.openrouter_client import OpenRouterClient


@pytest.mark.asyncio
async def test_more_same_model_calls_than_the_old_cap_are_in_flight_together(monkeypatch):
    monkeypatch.setattr(system_config, "max_model_concurrency_per_model", 3)
    client = OpenRouterClient("test-key")
    gate = asyncio.Event()
    in_flight = 0
    peak = 0

    async def fake_request(*_args, **_kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await gate.wait()
        in_flight -= 1
        return {"choices": [{"message": {"content": "OK"}}]}

    monkeypatch.setattr(client, "_execute_completion_request", fake_request)
    calls = [
        asyncio.create_task(client.generate_completion("some/model", [{"role": "user", "content": "hi"}]))
        for _ in range(8)
    ]
    for _ in range(100):
        if peak == 8:
            break
        await asyncio.sleep(0)
    assert peak == 8
    gate.set()
    await asyncio.gather(*calls)
    await client.close()
