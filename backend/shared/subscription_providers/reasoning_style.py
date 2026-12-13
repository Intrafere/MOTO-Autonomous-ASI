"""Per-model reasoning effort levels shared by user-configured providers.

The OpenAI-compatible and vLLM providers let the user list which effort levels
each model accepts. ``choose_effort`` maps a role's requested effort onto that
list: ``auto`` is the highest listed level and a chosen level is never raised.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

# Lowest to highest; the levels a model may accept.
EFFORT_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT_LEVELS = ("low", "medium", "high")
EFFORT_ALIASES = {"disabled": "none", "off": "none"}


def effort_rank(effort: str) -> int:
    return EFFORT_LEVELS.index(effort) if effort in EFFORT_LEVELS else -1


def normalize_efforts(raw: Any) -> Tuple[str, ...]:
    """Validate a user-chosen level list and return it lowest to highest."""
    if raw in (None, "", []):
        return DEFAULT_EFFORT_LEVELS
    values = [str(item or "").strip().lower() for item in (raw if isinstance(raw, (list, tuple)) else [raw])]
    unknown = [value for value in values if value and value not in EFFORT_LEVELS]
    if unknown:
        raise ValueError(
            f"Unknown reasoning effort level '{unknown[0]}'. Use any of: {', '.join(EFFORT_LEVELS)}."
        )
    chosen = tuple(level for level in EFFORT_LEVELS if level in values)
    if not chosen:
        raise ValueError("Choose at least one reasoning effort level, or set reasoning to none.")
    return chosen


def choose_effort(levels: Sequence[str], requested: Optional[str]) -> Optional[str]:
    """Return the listed level to send for ``requested``, or None to send nothing."""
    value = str(requested or "").strip().lower()
    value = EFFORT_ALIASES.get(value, value)
    if not value or value == "none":
        return None
    levels = tuple(levels) or DEFAULT_EFFORT_LEVELS
    if value == "auto":
        return levels[-1]
    if value in levels:
        return value
    rank = effort_rank(value)
    if rank < 0:
        return levels[-1]
    lower = [level for level in levels if effort_rank(level) <= rank]
    return lower[-1] if lower else levels[0]
