"""Per-role sampling temperature.

A role with no temperature sends none, so the provider applies the model's own
default. Only extra copies of the same model running side by side (duplicate
submitters) are spread, from an anchor: the role's own temperature, else the
model's published default, else 1.0 (the standard default of the major
providers). Spread values alternate +0.1, -0.1, +0.2, -0.2, ...; a value below 0
is skipped, so the spread goes up instead, and no value exceeds 2.0.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Hashable, Iterable, Optional, Tuple

from backend.shared.config import system_config
from backend.shared.models import DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH

TEMPERATURE_STEP = 0.1
UNIVERSAL_TEMPERATURE_ANCHOR = 1.0
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0

# LM Studio lists each loaded same-base instance as `model`, `model:2`, ...
# (same rule as LMStudioClient.normalize_instance_base).
_LM_STUDIO_INSTANCE_SUFFIX_RE = re.compile(r"^(?P<base>.+):(?P<instance>\d+)$")


def spread_temperature(anchor: float, variant: int) -> float:
    """Return the temperature for spread copy ``variant`` (1 is the first extra copy)."""
    base = min(max(float(anchor), MIN_TEMPERATURE), MAX_TEMPERATURE)
    if variant <= 0:
        return round(base, 2)
    found = 0
    last = base
    max_steps = int(round((MAX_TEMPERATURE - MIN_TEMPERATURE) / TEMPERATURE_STEP))
    for step in range(1, max_steps + 1):
        for sign in (1, -1):
            value = round(base + sign * step * TEMPERATURE_STEP, 2)
            if MIN_TEMPERATURE <= value <= MAX_TEMPERATURE:
                found += 1
                last = value
                if found == variant:
                    return value
    return last


def without_blank_temperature(value: Any) -> Any:
    """Return ``value`` with every blank ``temperature`` key removed, at any depth.

    Route fingerprints hash role configs; leaving out a blank temperature keeps
    fingerprints saved before roles had a temperature matching after upgrade.
    ``max_call_seconds`` is always left out: a role's Max call time only bounds
    how long one call may run, so it never changes which route a checkpoint used.
    A default Supercharge Acceptance Depth is left out too, so fingerprints saved
    before roles had one still match.
    """
    if isinstance(value, dict):
        return {
            key: without_blank_temperature(item)
            for key, item in value.items()
            if not (key == "temperature" and item is None)
            and key != "max_call_seconds"
            and not (
                key == "supercharge_acceptance_depth"
                and item == DEFAULT_SUPERCHARGE_ACCEPTANCE_DEPTH
            )
        }
    if isinstance(value, list):
        return [without_blank_temperature(item) for item in value]
    return value


def duplicate_model_key(config: Any) -> Tuple[str, str, str, Optional[float]]:
    """Identify configs that run the same model with the same settings.

    The key follows the route actually called: generic mode runs every role on
    OpenRouter, an OpenRouter call uses ``openrouter_model_id`` when set, and LM
    Studio sibling instances (``model:2``) count as copies of the base model.
    """
    provider = str(getattr(config, "provider", "") or "")
    model = str(getattr(config, "model_id", "") or "").strip()
    if system_config.generic_mode:
        provider = "openrouter"
    if provider == "openrouter":
        model = str(getattr(config, "openrouter_model_id", "") or model).strip()
    elif provider == "lm_studio":
        match = _LM_STUDIO_INSTANCE_SUFFIX_RE.match(model)
        if match:
            model = match.group("base")
    host = str(getattr(config, "openrouter_provider", "") or "")
    return provider, model, host, getattr(config, "temperature", None)


def duplicate_variants(configs: Iterable[Tuple[Hashable, Any]]) -> Dict[Hashable, int]:
    """Map each ``(identifier, config)`` to its spread variant.

    The first copy of a model keeps variant 0 (its own setting, or none); each
    later copy of the same model gets 1, 2, 3, ... in the given order. Different
    models are never spread.
    """
    seen: Dict[Tuple[str, str, str, Optional[float]], int] = {}
    variants: Dict[Hashable, int] = {}
    for identifier, config in configs:
        key = duplicate_model_key(config)
        variants[identifier] = seen.get(key, 0)
        seen[key] = variants[identifier] + 1
    return variants
