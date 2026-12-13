"""Spend meter: per-model costs from user or endpoint prices, persistence, and the daily target."""

from __future__ import annotations

import json

import pytest

from backend.shared.config import system_config
from backend.shared.spend_meter import SPEND_METER_FILENAME, SpendMeter


@pytest.fixture
def meter(tmp_path, monkeypatch):
    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    return SpendMeter()


def test_costs_follow_user_prices_and_list_unpriced_models(meter) -> None:
    meter.record("model-a", 1_000_000, 500_000)
    meter.record("model-b", 10, 10)
    meter.update_settings(prices={"model-a": {"input_per_million": 2, "output_per_million": 8}})
    snap = meter.snapshot()
    assert snap["total_cost_usd"] == pytest.approx(6.0)
    assert snap["today_cost_usd"] == pytest.approx(6.0)
    assert snap["unpriced_models"] == ["model-b"]
    by_model = {item["model"]: item for item in snap["models"]}
    assert by_model["model-a"]["price"]["source"] == "user"
    assert by_model["model-b"]["cost_usd"] is None


def test_endpoint_prices_apply_unless_the_user_set_one(meter) -> None:
    meter.register_price_source(lambda model: (1.0, 1.0) if model == "ep::m" else None)
    meter.record("ep::m", 1_000_000, 0)
    assert meter.price_for("ep::m")["source"] == "endpoint"
    assert meter.snapshot()["total_cost_usd"] == pytest.approx(1.0)
    meter.update_settings(prices={"ep::m": {"input_per_million": 3, "output_per_million": 3}})
    assert meter.price_for("ep::m")["source"] == "user"
    meter.update_settings(prices={"ep::m": None})
    assert meter.price_for("ep::m")["source"] == "endpoint"


def test_daily_target_reports_pace_only(meter) -> None:
    meter.update_settings(daily_target_usd=10)
    meter.update_settings(prices={"m": {"input_per_million": 1, "output_per_million": 1}})
    meter.record("m", 2_000_000, 0)
    snap = meter.snapshot()
    assert snap["daily_target_usd"] == 10
    assert snap["target_progress"] == pytest.approx(0.2)
    assert 0 <= snap["expected_by_now_usd"] <= 10
    meter.update_settings(daily_target_usd=None)
    assert meter.snapshot()["target_progress"] is None
    with pytest.raises(ValueError):
        meter.update_settings(daily_target_usd=0)
    with pytest.raises(ValueError):
        meter.update_settings(prices={"m": {"input_per_million": -1, "output_per_million": 1}})


@pytest.mark.asyncio
async def test_counts_persist_and_reset_keeps_prices(meter, tmp_path) -> None:
    meter.update_settings(prices={"m": {"input_per_million": 1, "output_per_million": 1}})
    meter.record("m", 100, 50)
    await meter.save()
    saved = json.loads((tmp_path / SPEND_METER_FILENAME).read_text(encoding="utf-8"))
    assert saved["totals"]["m"] == {"input": 100, "output": 50}

    reloaded = SpendMeter()
    assert reloaded.snapshot()["models"][0]["input_tokens"] == 100
    reloaded.reset_counts()
    assert reloaded.snapshot()["models"] == []
    assert reloaded.price_for("m")["source"] == "user"


def test_empty_calls_are_ignored(meter) -> None:
    meter.record("", 10, 10)
    meter.record("m", 0, 0)
    assert meter.snapshot()["models"] == []
