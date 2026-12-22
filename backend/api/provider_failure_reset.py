"""Forget earlier provider failures when the user starts, stops or clears work.

Cooldowns and retry backoff belong to a run's own activity (and survive an
explicit Save & Restart). A user's Start, Stop or Clear means "try again", so
the next call must reach the provider instead of assuming it is still limited.
Automatic starts and stops (auto-resume, the Director, Save & Restart at boot,
the runtime limit) reuse the same route functions and are left alone.

Start routes reset just before the run commits, so its first call is not blocked.
Stop and Clear routes defer the reset until they have answered with success:
resetting while a run is still stopping would wake its waits into a fresh call.
"""
from __future__ import annotations

import logging

from backend.shared.user_action_scope import current_user_request, in_user_request

logger = logging.getLogger(__name__)


def _automatic_start_in_progress() -> bool:
    try:
        from backend.api.autonomous_auto_resume import _AUTO_START_GENERATION

        if _AUTO_START_GENERATION.get() is not None:
            return True
    except Exception:
        pass
    try:
        from backend.autonomous.core.autonomous_director import autonomous_director

        if autonomous_director.is_director_start():
            return True
    except Exception:
        pass
    return False


async def _reset(action: str) -> bool:
    try:
        from backend.shared.api_client_manager import api_client_manager

        await api_client_manager.reset_provider_failure_memory(reason=action)
        return True
    except Exception:
        logger.exception("Could not clear provider cooldowns for %s", action)
        return False


async def reset_provider_failures_for_user_action(action: str) -> bool:
    """Clear provider cooldowns and backoff now if ``action`` came from the user.

    Never raises: a failed reset must not block the user's Start.
    """
    if not in_user_request() or _automatic_start_in_progress():
        return False
    return await _reset(action)


def defer_provider_failure_reset(action: str) -> bool:
    """Clear provider cooldowns once this user request has succeeded.

    The HTTP middleware runs it after the route answers with a 2xx/3xx status,
    so a refused request clears nothing and a stopping run is already stopped.
    """
    mark = current_user_request()
    if mark is None or _automatic_start_in_progress():
        return False
    if action not in mark.after_success:
        mark.after_success.append(action)
    return True


async def run_deferred_resets(actions: list[str], status_code: int) -> None:
    """Middleware hook: run the request's deferred resets when it succeeded."""
    if not actions or status_code >= 400:
        return
    await _reset(",".join(actions))
