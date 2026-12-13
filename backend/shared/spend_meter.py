"""Running spend estimate: tokens times the user's price for each model.

Every completed model call already reports its input and output tokens. This
module keeps those counts per model, both all-time and per local calendar day,
and multiplies them by a price the user enters for that model (US dollars per
million tokens). A model without a price is counted but not costed, and is
listed so the user can see what the total leaves out. Prices may also come from
an OpenAI-compatible endpoint's model settings (see ``register_price_source``);
a price the user enters for the model wins.

Unlike the per-Start token counter, these totals survive Starts, episodes, and
backend restarts. The optional daily spend target is only a pace indicator: it
never stops or slows a workflow.

Everything here is non-secret (model ids, token counts, prices) and lives in
``spend_meter.json`` under the active data root.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.shared.atomic_json import atomic_write_json
from backend.shared.log_redaction import redact_log_text

logger = logging.getLogger(__name__)

SPEND_METER_FILENAME = "spend_meter.json"
_FILE_VERSION = 1
# Daily buckets kept on disk; older days still count in the all-time totals.
MAX_DAYS_KEPT = 120
# Counts are written at most this often while calls complete.
SAVE_INTERVAL_SECONDS = 15.0
MAX_PRICE_PER_MILLION = 1_000_000.0
MAX_MODEL_ID_CHARS = 400

PriceSource = Callable[[str], Optional[Tuple[float, float]]]


def _today() -> str:
    return date.today().isoformat()


def _valid_price(value: Any) -> Optional[float]:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price < 0 or price > MAX_PRICE_PER_MILLION:
        return None
    return price


def _tokens(value: Any) -> int:
    try:
        number = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, number)


class SpendMeter:
    """Persistent per-model token totals and their cost at the user's prices."""

    def __init__(self) -> None:
        self._loaded_path: Optional[Path] = None
        self._prices: Dict[str, Dict[str, Any]] = {}
        self._daily_target_usd: Optional[float] = None
        self._totals: Dict[str, Dict[str, int]] = {}
        self._days: Dict[str, Dict[str, Dict[str, int]]] = {}
        self._tracking_since: str = ""
        self._dirty = False
        self._last_save = 0.0
        self._save_task: Optional[asyncio.Task] = None
        self._price_sources: List[PriceSource] = []

    # ------------------------------------------------------------------ storage

    @staticmethod
    def _path() -> Path:
        from backend.shared.config import system_config

        return Path(system_config.data_dir) / SPEND_METER_FILENAME

    def _reset_memory(self) -> None:
        self._prices = {}
        self._daily_target_usd = None
        self._totals = {}
        self._days = {}
        self._tracking_since = ""
        self._dirty = False

    def _ensure_loaded(self) -> None:
        """Load the active data root's ledger once (and again after a root change)."""
        try:
            path = self._path()
        except Exception:
            return
        if path == self._loaded_path:
            return
        self._loaded_path = path
        self._reset_memory()
        try:
            if not path.exists():
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Ignoring unreadable spend meter file %s: %s",
                redact_log_text(path, 240),
                redact_log_text(exc, 240),
            )
            return
        if not isinstance(payload, dict) or payload.get("version") != _FILE_VERSION:
            return
        for model, price in (payload.get("prices") or {}).items():
            if not isinstance(model, str) or not isinstance(price, dict):
                continue
            input_price = _valid_price(price.get("input_per_million"))
            output_price = _valid_price(price.get("output_per_million"))
            if input_price is None or output_price is None:
                continue
            self._prices[model] = {"input_per_million": input_price, "output_per_million": output_price}
        self._daily_target_usd = _valid_price(payload.get("daily_target_usd"))
        for model, counts in (payload.get("totals") or {}).items():
            if isinstance(model, str) and isinstance(counts, dict):
                self._totals[model] = {"input": _tokens(counts.get("input")), "output": _tokens(counts.get("output"))}
        for day, models in (payload.get("days") or {}).items():
            if not isinstance(day, str) or not isinstance(models, dict):
                continue
            bucket: Dict[str, Dict[str, int]] = {}
            for model, counts in models.items():
                if isinstance(model, str) and isinstance(counts, dict):
                    bucket[model] = {"input": _tokens(counts.get("input")), "output": _tokens(counts.get("output"))}
            self._days[day] = bucket
        since = payload.get("tracking_since")
        self._tracking_since = since if isinstance(since, str) else ""

    def _payload(self) -> Dict[str, Any]:
        days = dict(sorted(self._days.items())[-MAX_DAYS_KEPT:])
        return {
            "version": _FILE_VERSION,
            "tracking_since": self._tracking_since,
            "daily_target_usd": self._daily_target_usd,
            "prices": dict(sorted(self._prices.items())),
            "totals": dict(sorted(self._totals.items())),
            "days": days,
        }

    async def save(self) -> None:
        """Persist the ledger without blocking the event loop."""
        self._ensure_loaded()
        path = self._loaded_path
        if path is None:
            return
        self._days = dict(sorted(self._days.items())[-MAX_DAYS_KEPT:])
        payload = self._payload()
        self._dirty = False
        self._last_save = time.monotonic()
        try:
            await asyncio.to_thread(atomic_write_json, path, payload)
        except OSError as exc:
            self._dirty = True
            logger.warning(
                "Failed to persist spend meter file %s: %s",
                redact_log_text(path, 240),
                redact_log_text(exc, 240),
            )

    def _schedule_save(self) -> None:
        if time.monotonic() - self._last_save < SAVE_INTERVAL_SECONDS:
            return
        if self._save_task is not None and not self._save_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._save_task = loop.create_task(self.save())

    async def flush(self) -> None:
        """Write any counts not yet saved (backend shutdown)."""
        if self._dirty:
            await self.save()

    # ---------------------------------------------------------------- recording

    def register_price_source(self, source: PriceSource) -> None:
        """Add a lookup that returns (input, output) USD per million tokens for a model id."""
        if source not in self._price_sources:
            self._price_sources.append(source)

    def record(self, model_id: Any, prompt_tokens: Any, completion_tokens: Any) -> None:
        """Add one completed call's token counts."""
        model = str(model_id or "").strip()[:MAX_MODEL_ID_CHARS]
        input_tokens = _tokens(prompt_tokens)
        output_tokens = _tokens(completion_tokens)
        if not model or (input_tokens == 0 and output_tokens == 0):
            return
        self._ensure_loaded()
        if not self._tracking_since:
            self._tracking_since = datetime.now().isoformat(timespec="seconds")
        total = self._totals.setdefault(model, {"input": 0, "output": 0})
        total["input"] += input_tokens
        total["output"] += output_tokens
        day = self._days.setdefault(_today(), {}).setdefault(model, {"input": 0, "output": 0})
        day["input"] += input_tokens
        day["output"] += output_tokens
        self._dirty = True
        self._schedule_save()

    # ------------------------------------------------------------------ pricing

    def price_for(self, model: str) -> Optional[Dict[str, Any]]:
        """Return the price used for a model and where it came from, or None."""
        self._ensure_loaded()
        price = self._prices.get(model)
        if price is not None:
            return {**price, "source": "user"}
        for source in self._price_sources:
            try:
                found = source(model)
            except Exception:
                logger.debug("Spend price source failed", exc_info=True)
                continue
            if found is None:
                continue
            input_price, output_price = _valid_price(found[0]), _valid_price(found[1])
            if input_price is not None and output_price is not None:
                return {"input_per_million": input_price, "output_per_million": output_price, "source": "endpoint"}
        return None

    @staticmethod
    def _cost(counts: Dict[str, int], price: Optional[Dict[str, Any]]) -> Optional[float]:
        if price is None:
            return None
        return (
            counts.get("input", 0) * float(price["input_per_million"])
            + counts.get("output", 0) * float(price["output_per_million"])
        ) / 1_000_000

    def update_settings(
        self,
        *,
        prices: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        daily_target_usd: Any = ...,
    ) -> None:
        """Set or remove model prices (None removes) and the optional daily target."""
        self._ensure_loaded()
        for model, price in (prices or {}).items():
            key = str(model or "").strip()[:MAX_MODEL_ID_CHARS]
            if not key:
                continue
            if price is None:
                self._prices.pop(key, None)
                continue
            input_price = _valid_price(price.get("input_per_million"))
            output_price = _valid_price(price.get("output_per_million"))
            if input_price is None or output_price is None:
                raise ValueError(f"Enter non-negative prices (USD per million tokens) for {key}.")
            self._prices[key] = {"input_per_million": input_price, "output_per_million": output_price}
        if daily_target_usd is not ...:
            if daily_target_usd in (None, ""):
                self._daily_target_usd = None
            else:
                target = _valid_price(daily_target_usd)
                if target is None or target <= 0:
                    raise ValueError("The daily spend target must be a positive amount in US dollars.")
                self._daily_target_usd = target
        self._dirty = True

    def reset_counts(self) -> None:
        """Forget token counts (prices and the daily target are kept)."""
        self._ensure_loaded()
        self._totals = {}
        self._days = {}
        self._tracking_since = ""
        self._dirty = True

    # ----------------------------------------------------------------- snapshot

    def _sum_costs(self, counts_by_model: Dict[str, Dict[str, int]]) -> Tuple[float, List[str]]:
        cost = 0.0
        unpriced: List[str] = []
        for model, counts in counts_by_model.items():
            value = self._cost(counts, self.price_for(model))
            if value is None:
                unpriced.append(model)
            else:
                cost += value
        return cost, sorted(unpriced)

    def snapshot(self) -> Dict[str, Any]:
        """Return totals, today's spend, and pace against the daily target."""
        self._ensure_loaded()
        today_key = _today()
        today_counts = self._days.get(today_key, {})
        models = []
        for model in sorted(set(self._totals) | set(today_counts)):
            price = self.price_for(model)
            total = self._totals.get(model, {"input": 0, "output": 0})
            today = today_counts.get(model, {"input": 0, "output": 0})
            models.append({
                "model": model,
                "input_tokens": total["input"],
                "output_tokens": total["output"],
                "today_input_tokens": today["input"],
                "today_output_tokens": today["output"],
                "price": price,
                "cost_usd": self._round(self._cost(total, price)),
                "today_cost_usd": self._round(self._cost(today, price)),
            })
        total_cost, unpriced = self._sum_costs(self._totals)
        today_cost, _ = self._sum_costs(today_counts)
        now = datetime.now()
        day_fraction = (now.hour * 3600 + now.minute * 60 + now.second) / 86400
        target = self._daily_target_usd
        days = []
        for day, counts in sorted(self._days.items())[-14:]:
            cost, day_unpriced = self._sum_costs(counts)
            days.append({"date": day, "cost_usd": self._round(cost), "has_unpriced": bool(day_unpriced)})
        return {
            "tracking_since": self._tracking_since or None,
            "total_cost_usd": self._round(total_cost),
            "today": today_key,
            "today_cost_usd": self._round(today_cost),
            "daily_target_usd": target,
            "target_progress": self._round(today_cost / target) if target else None,
            "expected_by_now_usd": self._round(target * day_fraction) if target else None,
            "unpriced_models": unpriced,
            "models": models,
            "recent_days": days,
        }

    @staticmethod
    def _round(value: Optional[float]) -> Optional[float]:
        return None if value is None else round(value, 4)


spend_meter = SpendMeter()
