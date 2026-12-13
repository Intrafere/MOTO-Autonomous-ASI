"""Opt-in automatic resume of Autonomous Research after recoverable stops.

Desktop only, off unless ``MOTO_AUTONOMOUS_AUTO_RESUME_ENABLED`` is set. When on,
an Autonomous run that ends for a reason Start can safely repeat (an unexpected
error, a proof-stage error, a Lean setup failure or memory shortage, an
unavailable local model, or a backend restart or crash) is started again from
its saved checkpoint with the user's last Autonomous start settings.

Waits between consecutive resumes grow (30 s doubling to 30 min) and are always
announced in Live Activity; there is no cap on attempts. A resumed run that stays
up for 30 minutes resets the wait. A user Stop or Clear, another workflow
starting, or any other ending (context overflow, provider repair, Tier 3 or a
direct answer finishing) leaves the run stopped.

The state lives in ``<data root>/autonomous_auto_resume.json``:
``running`` while a run is active (seen at boot it means the backend died),
``resume`` when a resume is due, ``idle`` otherwise.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from backend.shared.atomic_json import atomic_write_json
from backend.shared.config import system_config
from backend.shared.sleep_inhibitor import sleep_inhibitor

logger = logging.getLogger(__name__)

STATE_FILE_NAME = "autonomous_auto_resume.json"
STATE_SCHEMA = "moto-autonomous-auto-resume-v1"

STATE_IDLE = "idle"
STATE_RUNNING = "running"
STATE_RESUME = "resume"

REASON_BACKEND_RESTART = "backend_restart"
# Terminal reasons Start can repeat without any change by the user.
AUTO_RESUMABLE_TERMINAL_REASONS = frozenset({
    "internal_error",
    "proof_stage_error",
    "lean_workspace_repair_required",
    "local_model_unavailable",
})

# The Start route answers this status when an automatic start was cancelled.
AUTO_START_CANCELLED_STATUS = 409

BOOT_DELAY_SECONDS = 20.0
FIRST_RETRY_SECONDS = 30.0
MAX_RETRY_SECONDS = 1800.0
HEALTHY_RUN_SECONDS = 1800.0

START_MODES = ("autonomous", "think")
_AUTONOMOUS_OWNER = "autonomous"

# Set only inside the resume task while it calls the Start route: the cancel
# generation the attempt belongs to. User requests never see it.
_AUTO_START_GENERATION: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "autonomous_auto_start_generation", default=None
)


class AutonomousAutoResume:
    """Owns the decision to start a stopped Autonomous run again."""

    def __init__(self) -> None:
        self._task: Optional[asyncio.Task] = None
        self._consecutive_resumes = 0
        self._last_auto_start_at: Optional[float] = None
        # Bumped by every user Stop, Clear, other workflow, or shutdown, so an
        # attempt already waiting for the start lock can tell it was cancelled.
        self._cancel_generation = 0
        # A user Stop wins over any ending reported while the run tears down.
        self._user_stop_noted = False
        self._shutting_down = False
        self._sleep_owner = ("autonomous_auto_resume", id(self))
        self._sleep_held = False
        # Tests replace these; production uses the real route and clock.
        self._start_from_template: Optional[Callable[[Dict[str, Any]], Any]] = None
        self._monotonic: Callable[[], float] = time.monotonic
        self._sleep: Callable[[float], Any] = asyncio.sleep

    # -- settings and state ------------------------------------------------

    @property
    def enabled(self) -> bool:
        return bool(
            getattr(system_config, "autonomous_auto_resume_enabled", False)
            and not system_config.generic_mode
        )

    def _state_path(self) -> Path:
        return Path(system_config.data_dir) / STATE_FILE_NAME

    def read_state(self) -> Dict[str, Any]:
        try:
            payload = json.loads(self._state_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"state": STATE_IDLE}
        if not isinstance(payload, dict) or payload.get("schema") != STATE_SCHEMA:
            return {"state": STATE_IDLE}
        return payload

    def _write_state(
        self,
        state: str,
        *,
        reason: str = "",
        mode: Optional[str] = None,
        episode: Optional[int] = None,
    ) -> None:
        if system_config.generic_mode:
            return
        previous = self.read_state()
        payload = {
            "schema": STATE_SCHEMA,
            "state": state,
            "reason": reason,
            "mode": mode or previous.get("mode") or "autonomous",
            # Counts scheduled resumes across backend restarts, so each one has
            # its own Live Activity identity.
            "episode": episode if episode is not None else int(previous.get("episode") or 0),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            atomic_write_json(self._state_path(), payload)
        except Exception as exc:
            logger.warning("Could not save the Autonomous auto-resume state: %s", type(exc).__name__)

    # -- lifecycle notes from routes and the coordinator ---------------------

    def note_started(self, mode: str) -> None:
        """An Autonomous run committed; a death before it ends means a crash."""
        if mode not in START_MODES:
            mode = "autonomous"
        self._user_stop_noted = False
        if _AUTO_START_GENERATION.get() is None:
            self._cancel_pending()
            self._consecutive_resumes = 0
            self._last_auto_start_at = None
        self._write_state(STATE_RUNNING, mode=mode)

    def auto_start_cancelled(self) -> bool:
        """True when the Start in progress is an automatic one that was since cancelled."""
        generation = _AUTO_START_GENERATION.get()
        return generation is not None and (
            generation != self._cancel_generation or self._shutting_down
        )

    def note_terminal(self, terminal_event: Any) -> None:
        """The Autonomous run ended; schedule a resume only for a repeatable cause."""
        if self._shutting_down:
            return
        reason = str(getattr(terminal_event, "reason", "") or "")
        if self._user_stop_noted:
            self._write_state(STATE_IDLE, reason="user_stopped")
            return
        if not self.enabled or not self._is_auto_resumable(reason):
            self._write_state(STATE_IDLE, reason=reason)
            return
        if (
            self._last_auto_start_at is not None
            and self._monotonic() - self._last_auto_start_at >= HEALTHY_RUN_SECONDS
        ):
            self._consecutive_resumes = 0
        self._schedule(reason, self._retry_delay())

    def note_user_stopped(self) -> None:
        """A user Stop: cancel any due resume and ignore endings reported while it tears down."""
        self._user_stop_noted = True
        self._cancel_generation += 1
        self._cancel_pending()
        self._consecutive_resumes = 0
        self._write_state(STATE_IDLE, reason="user_stopped")

    def note_cleared(self) -> None:
        self._cancel_generation += 1
        self._cancel_pending()
        self._consecutive_resumes = 0
        self._write_state(STATE_IDLE, reason="cleared")

    def note_workflow_committed(self, owner: str) -> None:
        """Another top-level workflow took over, so the stopped run stays stopped."""
        if owner == _AUTONOMOUS_OWNER:
            return
        self._cancel_generation += 1
        if self._task is not None or self.read_state().get("state") != STATE_IDLE:
            self._cancel_pending()
            self._write_state(STATE_IDLE, reason="other_workflow_started")

    def note_backend_shutdown(self, autonomous_active: bool) -> None:
        """A clean backend exit: remember a run that was active so boot resumes it."""
        self._shutting_down = True
        self._cancel_generation += 1
        pending = self._task is not None
        self._cancel_pending()
        # A run the 24/7 Director owns is resumed by the Director at boot, never here.
        from backend.autonomous.core.autonomous_director import autonomous_director

        if autonomous_director.owns_run:
            return
        if autonomous_active or pending:
            self._write_state(STATE_RESUME, reason=REASON_BACKEND_RESTART)

    # -- boot ----------------------------------------------------------------

    def resume_at_boot(self) -> Optional[asyncio.Task]:
        """Schedule a resume when the last backend stopped during or before one."""
        if not self.enabled:
            return None
        saved = self.read_state()
        state = saved.get("state")
        if state not in {STATE_RUNNING, STATE_RESUME}:
            return None
        reason = (
            REASON_BACKEND_RESTART
            if state == STATE_RUNNING
            else str(saved.get("reason") or REASON_BACKEND_RESTART)
        )
        return self._schedule(reason, BOOT_DELAY_SECONDS)

    # -- internals -------------------------------------------------------------

    def _is_auto_resumable(self, reason: str) -> bool:
        if reason not in AUTO_RESUMABLE_TERMINAL_REASONS:
            return False
        if reason == "lean_workspace_repair_required":
            try:
                from backend.shared.lean4_client import get_lean4_client

                status = get_lean4_client().get_workspace_status()
            except Exception:
                return True
            # A too-long folder path is latched for the process; Start cannot fix it.
            if status.get("state") == "failed" and not status.get("retry_available", True):
                return False
        return True

    def _retry_delay(self) -> float:
        return min(FIRST_RETRY_SECONDS * (2 ** self._consecutive_resumes), MAX_RETRY_SECONDS)

    def _schedule(self, reason: str, delay: float) -> Optional[asyncio.Task]:
        self._cancel_pending()
        episode = int(self.read_state().get("episode") or 0) + 1
        self._write_state(STATE_RESUME, reason=reason, episode=episode)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        self._hold_sleep()
        self._task = loop.create_task(self._resume_after(reason, delay, episode))
        return self._task

    def _cancel_pending(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
        self._release_sleep()

    def _hold_sleep(self) -> None:
        # Keep a Windows PC awake while a resume is due, so the run is not lost to sleep.
        if self._sleep_held:
            return
        try:
            sleep_inhibitor.acquire(self._sleep_owner)
            self._sleep_held = True
        except Exception:
            logger.debug("Could not hold sleep inhibition for auto-resume", exc_info=True)

    def _release_sleep(self) -> None:
        if not self._sleep_held:
            return
        self._sleep_held = False
        try:
            sleep_inhibitor.release(self._sleep_owner)
        except Exception:
            logger.debug("Could not release sleep inhibition for auto-resume", exc_info=True)

    async def _broadcast(self, event: str, data: Dict[str, Any]) -> None:
        try:
            from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

            await autonomous_coordinator._broadcast(event, data)
        except Exception:
            logger.debug("Could not broadcast %s", event, exc_info=True)

    async def _resume_after(self, reason: str, delay: float, episode: int = 0) -> None:
        current = asyncio.current_task()
        try:
            while True:
                attempt = self._consecutive_resumes + 1
                await self._broadcast("autonomous_auto_resume_scheduled", {
                    "event_id": f"autonomous_auto_resume:{episode}:{attempt}:scheduled",
                    "resume_episode": episode,
                    "reason": reason,
                    "delay_seconds": int(delay),
                    "attempt": attempt,
                })
                logger.info(
                    "Autonomous auto-resume %s due in %.0f s (reason=%s)", attempt, delay, reason
                )
                await self._sleep(delay)
                outcome = await self._try_start(reason, attempt, episode)
                if outcome != "retry":
                    return
                self._consecutive_resumes += 1
                delay = self._retry_delay()
        except asyncio.CancelledError:
            raise
        finally:
            if self._task is current:
                self._task = None
                self._release_sleep()

    async def _try_start(self, reason: str, attempt: int, episode: int = 0) -> str:
        """Start the run again: ``started``, ``abandoned`` or ``retry``."""
        from backend.autonomous.memory.research_metadata import research_metadata

        try:
            await research_metadata.get_workflow_state()
        except Exception:
            pass
        if not research_metadata.has_interrupted_workflow():
            logger.info("Autonomous auto-resume skipped: no saved run to resume")
            self._write_state(STATE_IDLE, reason="nothing_to_resume")
            return "abandoned"
        mode = str(self.read_state().get("mode") or "autonomous")
        template = self._load_template(mode)
        if template is None:
            logger.warning("Autonomous auto-resume skipped: no saved %s start settings", mode)
            self._write_state(STATE_IDLE, reason="no_start_settings")
            return "abandoned"
        token = _AUTO_START_GENERATION.set(self._cancel_generation)
        try:
            result = await self._start(template)
        except Exception as exc:
            if getattr(exc, "status_code", None) == AUTO_START_CANCELLED_STATUS:
                logger.info("Autonomous auto-resume was cancelled before it started")
                return "abandoned"
            conflict = _start_conflict_message(exc)
            if conflict:
                logger.info("Autonomous auto-resume skipped: %s", conflict)
                self._write_state(STATE_IDLE, reason="other_workflow_active")
                return "abandoned"
            await self._broadcast("autonomous_auto_resume_failed", {
                "event_id": f"autonomous_auto_resume:{episode}:{attempt}:failed",
                "resume_episode": episode,
                "reason": reason,
                "attempt": attempt,
                "error_type": type(exc).__name__,
                "error_detail": _safe_error_detail(exc),
            })
            logger.warning(
                "Autonomous auto-resume attempt %s could not start: %s",
                attempt,
                type(exc).__name__,
            )
            return "retry"
        finally:
            _AUTO_START_GENERATION.reset(token)
        self._last_auto_start_at = self._monotonic()
        # A run that stops again soon waits longer next time; a healthy run resets this.
        self._consecutive_resumes += 1
        await self._broadcast("autonomous_auto_resume_started", {
            "event_id": f"autonomous_auto_resume:{episode}:{attempt}:started",
            "resume_episode": episode,
            "reason": reason,
            "attempt": attempt,
        })
        logger.info("Autonomous auto-resume attempt %s started the run (%s)", attempt, result)
        return "started"

    def _load_template(self, mode: str) -> Optional[Dict[str, Any]]:
        from backend.shared.cli_control import START_TEMPLATE_DIR_NAME

        path = Path(system_config.data_dir) / START_TEMPLATE_DIR_NAME / f"{mode}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        request = payload.get("request") if isinstance(payload, dict) else None
        return request if isinstance(request, dict) else None

    async def _start(self, template: Dict[str, Any]) -> Any:
        if self._start_from_template is not None:
            return await self._start_from_template(template)
        from backend.api.routes.autonomous import start_autonomous_research
        from backend.shared.models import AutonomousResearchStartRequest

        request = AutonomousResearchStartRequest(**template)
        return await start_autonomous_research(request)

    async def shutdown(self) -> None:
        self._shutting_down = True
        task = self._task
        self._cancel_pending()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)


def _start_conflict_message(exc: BaseException) -> str:
    """Return the conflict text when Start refused because another run is active."""
    detail = getattr(exc, "detail", None)
    if getattr(exc, "status_code", None) == 400 and isinstance(detail, str):
        lowered = detail.lower()
        if "already running" in lowered or "another workflow" in lowered or "stop " in lowered:
            return detail
    return ""


def _safe_error_detail(exc: BaseException) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, str):
        return detail[:300]
    if isinstance(detail, dict) and isinstance(detail.get("message"), str):
        return detail["message"][:300]
    return type(exc).__name__


autonomous_auto_resume = AutonomousAutoResume()
