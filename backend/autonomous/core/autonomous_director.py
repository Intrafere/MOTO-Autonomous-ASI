"""24/7 Director: runs Autonomous Research episodes until the goal is verified as solved.

Desktop only, opt-in per Start (``autonomous_director_enabled``). The Director wraps
ordinary Autonomous Research runs ("episodes"). At each topic-cycle boundary it may
review the research (after a no-progress period with no new verified proof or paper,
or when the user asks) and decide to continue, re-scope into a new episode with a new
prompt, start a fresh session, or claim the goal solved. A solved claim passes only when MOTO's deterministic solved
bar accepts an independent whole-goal verification and an adversarial check (with Lean
proofs for mathematical requirements when proofs are allowed).

When an episode run ends, the Director decides what happens next: a new episode, a
resume with growing waits (30 s doubling to 30 min, reset after 30 healthy minutes, never
capped), a consultation (context overflow, cut-off proofs, provider repair, a finished
Tier 3 answer), or the end of direction (solved, user Stop/Clear, another workflow).

State lives in ``<data root>/autonomous_director/director_state.json``; the verified
solution in ``solution.json`` beside it. Episodes start through the normal Start route.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.shared.atomic_json import atomic_write_json
from backend.shared.config import system_config
from backend.shared.log_redaction import redact_log_text
from backend.shared.provider_errors import ProviderContextLengthError
from backend.shared.sleep_inhibitor import sleep_inhibitor

logger = logging.getLogger(__name__)

STATE_DIR_NAME = "autonomous_director"
STATE_FILE_NAME = "director_state.json"
SOLUTION_FILE_NAME = "solution.json"
STATE_SCHEMA = "moto-autonomous-director-v1"

STATUS_IDLE = "idle"
STATUS_RUNNING = "running"          # an episode run is active
STATUS_CONSULTING = "consulting"    # deciding after an episode run ended
STATUS_WAITING = "waiting"          # the next start is scheduled
STATUS_SOLVED = "solved"
STATUS_STOPPED = "stopped"
# Saved by builds that held for repair instead of stopping; read only to migrate.
LEGACY_STATUS_REPAIR_WAIT = "repair_wait"
# Stop reason when the backend restarted and the user had not chosen resume-on-restart.
BACKEND_RESTART_STOP_REASON = "backend_restart"
# Stop reason when the research cannot continue until the user fixes something
# (a model that cannot be served, a rejected key, a proof route with no change left).
REPAIR_STOP_REASON = "repair_required"
ACTIVE_STATUSES = frozenset({STATUS_RUNNING, STATUS_CONSULTING, STATUS_WAITING})

NEW_EPISODE_STOP_REASON = "director_new_episode"
SOLVED_STOP_REASON = "director_solved"
STOPPED_AFTER_EPISODE_REASON = "director_stopped_after_episode"
DIRECTOR_STOP_REASONS = frozenset({NEW_EPISODE_STOP_REASON, SOLVED_STOP_REASON, STOPPED_AFTER_EPISODE_REASON})

CONTEXT_OVERFLOW_REASON = "context_overflow"
PROOF_TRUNCATION_REASON = "proof_output_truncation_recovery_exhausted"
PROVIDER_REPAIR_STOP_REASON = "provider_repair_required"
LEAN_WORKSPACE_REPAIR_REASON = "lean_workspace_repair_required"

DEFAULT_NO_PROGRESS_SECONDS = 3 * 3600
# Progress marker counts that reset the no-progress clock when they grow.
GOAL_PROGRESS_KEYS = ("proofs", "papers")
CARRY_FORWARD_MAX_WORDS = 900
HISTORY_LIMIT = 40
# Earlier episodes' verified proof statements kept for the solved bar. The newest are kept.
EARLIER_PROOFS_LIMIT = 2000
HISTORY_IN_PROMPT = 12
FEEDBACK_LIMIT = 5
EPISODE_START_DELAY_SECONDS = 5.0
BOOT_DELAY_SECONDS = 20.0
# A Save & Restart continues the run right after the backend is back.
SAVE_RESTART_DELAY_SECONDS = 3.0
FIRST_RETRY_SECONDS = 30.0
MAX_RETRY_SECONDS = 1800.0
HEALTHY_EPISODE_SECONDS = 1800.0
ASSESSMENT_EVENT_CHARS = 600
START_CONFLICT_STATUS = 400

REASONING_STEP_DOWN = {
    "auto": "high",
    "max": "xhigh",
    "xhigh": "high",
    "high": "medium",
    "medium": "low",
}
ROUTE_GROUP_FIELDS = {
    "validator": ("validator_openrouter_reasoning_effort", "assistant_openrouter_reasoning_effort"),
    "writer": ("writer_openrouter_reasoning_effort",),
    "rigor_proofs": ("high_param_openrouter_reasoning_effort",),
}

# Set while the Director calls the Start route, so the route knows the start is an
# episode of the running Director rather than a new user start.
_DIRECTOR_START: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "autonomous_director_start", default=False
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(value: Any) -> Optional[float]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _strip_credentials(body: Dict[str, Any]) -> Dict[str, Any]:
    from backend.shared import cli_control

    stripper = getattr(cli_control, "_strip_credentials", None)
    return stripper(body) if stripper else body


def lower_reasoning_effort(value: Any) -> Any:
    """One step lower; levels that cannot go lower stay unchanged."""
    return REASONING_STEP_DOWN.get(str(value or "auto"), value)


def apply_route_changes(
    request: Dict[str, Any],
    changes: List[str],
    *,
    user_allowed_proofs: bool,
) -> Dict[str, Any]:
    """Apply whitelisted route changes to a start request (a copy is returned)."""
    updated = json.loads(json.dumps(request))
    for change in changes:
        if change.startswith("lower_reasoning_effort:"):
            group = change.split(":", 1)[1]
            groups = ["brainstorm", *ROUTE_GROUP_FIELDS] if group == "all" else [group]
            for name in groups:
                if name == "brainstorm":
                    for config in updated.get("submitter_configs") or []:
                        if isinstance(config, dict):
                            config["openrouter_reasoning_effort"] = lower_reasoning_effort(
                                config.get("openrouter_reasoning_effort")
                            )
                    continue
                for field_name in ROUTE_GROUP_FIELDS.get(name, ()):
                    if field_name in updated:
                        updated[field_name] = lower_reasoning_effort(updated.get(field_name))
        elif change == "proofs_off_next_episode":
            if updated.get("allow_research_papers"):
                updated["allow_mathematical_proofs"] = False
        elif change == "proofs_on_next_episode":
            if user_allowed_proofs:
                updated["allow_mathematical_proofs"] = True
    return updated


class AutonomousDirector:
    """Owns the 24/7 Director's state and decisions."""

    def __init__(self) -> None:
        self._state: Dict[str, Any] = {}
        self._loaded_root: Optional[str] = None
        self._task: Optional[asyncio.Task] = None
        self._cancel_generation = 0
        self._shutting_down = False
        self._review_requested = False
        self._consulting = False
        self._sleep_owner = ("autonomous_director", id(self))
        self._sleep_held = False
        self._monotonic: Callable[[], float] = time.monotonic
        self._sleep: Callable[[float], Any] = asyncio.sleep
        # Tests replace these; production uses the real route.
        self._start_request: Optional[Callable[[Dict[str, Any]], Any]] = None
        self._episode_started_mono: Optional[float] = None
        self._consecutive_restarts = 0

    # -- settings and state -----------------------------------------------------

    @property
    def available(self) -> bool:
        return not system_config.generic_mode

    def _dir(self) -> Path:
        return Path(system_config.data_dir) / STATE_DIR_NAME

    def _ensure_loaded(self) -> Dict[str, Any]:
        root = str(system_config.data_dir)
        if self._loaded_root != root:
            self._loaded_root = root
            try:
                payload = json.loads((self._dir() / STATE_FILE_NAME).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if not isinstance(payload, dict) or payload.get("schema") != STATE_SCHEMA:
                payload = {}
            if payload.get("status") == LEGACY_STATUS_REPAIR_WAIT:
                if payload.get("waiting_until"):
                    # A timed retry, which is an ordinary scheduled start.
                    payload["status"] = STATUS_WAITING
                else:
                    payload.update({
                        "status": STATUS_STOPPED,
                        "enabled": False,
                        "stopped_reason": REPAIR_STOP_REASON,
                        "repair_reason": payload.pop("waiting_reason", None),
                    })
            self._state = payload
        return self._state

    def _save(self) -> None:
        if system_config.generic_mode:
            return
        state = self._ensure_loaded()
        state["schema"] = STATE_SCHEMA
        state["updated_at"] = _now_iso()
        try:
            atomic_write_json(self._dir() / STATE_FILE_NAME, state)
        except Exception as exc:
            logger.warning("Could not save the Director state: %s", type(exc).__name__)

    def _set_status(self, status: str, **fields: Any) -> None:
        state = self._ensure_loaded()
        state["status"] = status
        state.update(fields)
        self._save()

    @property
    def status(self) -> str:
        return str(self._ensure_loaded().get("status") or STATUS_IDLE)

    @property
    def owns_run(self) -> bool:
        return bool(self._ensure_loaded().get("enabled")) and self.status in ACTIVE_STATUSES

    @staticmethod
    def is_director_start() -> bool:
        return _DIRECTOR_START.get()

    # -- lifecycle notes from the Start route and the coordinator -----------------

    def note_episode_started(self, request: Any) -> None:
        """An episode run committed. A user start with the Director on begins a new goal."""
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

        state = self._ensure_loaded()
        if not self.is_director_start():
            self._cancel_generation += 1
            self._cancel_pending()
            body = request.model_dump(mode="json") if hasattr(request, "model_dump") else dict(request)
            base = _strip_credentials(body)
            base.pop("max_runtime_seconds", None)
            base["direct_answer_enabled"] = False
            if self._continues_after_repair(body):
                # The Director stopped because the user had to fix something; the user
                # fixed it and pressed Start on the same goal with the Director on:
                # direction continues (same episode, its history and focus) with the
                # repaired settings.
                state["enabled"] = True
                state.pop("stopped_reason", None)
                state.pop("repair_reason", None)
                # The new request is the repaired setup: route changes the Director
                # made to the old one must not be applied over it again.
                state["applied_route_changes"] = []
                state["pending_route_changes"] = []
                state["stop_after_episode"] = False
                state["base_request"] = base
                state["user_allowed_proofs"] = bool(body.get("allow_mathematical_proofs"))
                state["no_progress_seconds"] = int(
                    body.get("director_no_progress_seconds") or DEFAULT_NO_PROGRESS_SECONDS
                )
                state["resume_on_restart"] = bool(body.get("director_resume_on_restart"))
                # The time spent held is not research time: the no-progress clock
                # starts again, so the repaired run is not rescoped at once.
                state["last_review_at"] = _now_iso()
                state["last_progress_at"] = _now_iso()
                self._consecutive_restarts = 0
            else:
                self._remove_solution_file()
                state.clear()
                state.update({
                    "enabled": True,
                    "goal": str(body.get("user_research_prompt") or ""),
                    "base_request": base,
                    "user_allowed_proofs": bool(body.get("allow_mathematical_proofs")),
                    "no_progress_seconds": int(body.get("director_no_progress_seconds") or DEFAULT_NO_PROGRESS_SECONDS),
                    "resume_on_restart": bool(body.get("director_resume_on_restart")),
                    "episode": 1,
                    "sub_goal": "",
                    "carry_forward": "",
                    "pending_route_changes": [],
                    "applied_route_changes": [],
                    "next_episode": None,
                    "history": [],
                    "feedback": [],
                    "earlier_proofs": [],
                    "episode_sessions": [],
                    "started_at": _now_iso(),
                    "stop_after_episode": False,
                    "solution": None,
                })
                self._consecutive_restarts = 0
        now = _now_iso()
        episode = int(state.get("episode") or 1)
        # A start of an episode that already ran once resumes it (same session).
        resumed = state.get("run_started_episode") == episode
        state["run_started_episode"] = episode
        if not resumed or not state.get("episode_started_at"):
            state["episode_started_at"] = now
        state["last_review_at"] = state.get("last_review_at") or now
        if state.get("progress_episode") != episode:
            # A new goal or a new episode (and so a new session) starts its own clock.
            # A resume of the same episode keeps it, so frequent restarts cannot hide
            # a stall.
            state["last_progress_at"] = now
            state["progress_marker"] = None
            state["progress_episode"] = episode
        if self.is_director_start() and state.get("prompt_counted_episode") != episode:
            state["prompt_counted_episode"] = episode
            # Only an episode that runs a prompt the Director wrote counts; a fresh
            # session that reruns the unchanged goal does not.
            if str(state.get("sub_goal") or "").strip() or str(state.get("carry_forward") or "").strip():
                state["prompts_started"] = int(state.get("prompts_started") or 0) + 1
        state["status"] = STATUS_RUNNING
        state.pop("waiting_until", None)
        state.pop("waiting_reason", None)
        self._save()
        self._episode_started_mono = self._monotonic()
        autonomous_coordinator.director_boundary_callback = self.at_cycle_boundary
        self._spawn(self._broadcast("director_episode_started", {
            "event_id": f"director:{state.get('started_at')}:episode:{state.get('episode')}:{now}",
            "episode": int(state.get("episode") or 1),
            "sub_goal": bool(state.get("sub_goal")),
            "resumed": resumed,
        }))

    def _continues_after_repair(self, body: Dict[str, Any]) -> bool:
        """True when a user Start continues a Director run that stopped for the user's repair."""
        state = self._ensure_loaded()
        if not (
            state.get("status") == STATUS_STOPPED
            and state.get("stopped_reason") == REPAIR_STOP_REASON
        ):
            return False
        prompt = str(body.get("user_research_prompt") or "").strip()
        # The composer may hold the goal as typed, or the current episode's prompt
        # (what the session saved and the UI fills an empty composer with).
        return bool(prompt) and prompt in {
            str(state.get("goal") or "").strip(),
            str(self._build_episode_request().get("user_research_prompt") or "").strip(),
        }

    def note_plain_start(self) -> None:
        """A Start without the Director ends Director ownership."""
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

        autonomous_coordinator.director_boundary_callback = None
        if self.owns_run:
            self._stop("plain_start")
        else:
            self._end_repair_stop("plain_start")

    def _end_repair_stop(self, reason: str) -> None:
        """A stop for the user's repair can be continued only by the next Start;
        anything else the user does first ends that direction for good."""
        state = self._ensure_loaded()
        if state.get("status") == STATUS_STOPPED and state.get("stopped_reason") == REPAIR_STOP_REASON:
            state["stopped_reason"] = reason
            state.pop("repair_reason", None)
            self._save()

    def note_terminal(self, terminal_event: Any) -> bool:
        """The episode run ended. Returns True when the Director handles what happens next."""
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

        autonomous_coordinator.director_boundary_callback = None
        if self._shutting_down or not self.owns_run:
            return False
        if self.status != STATUS_RUNNING:
            # This episode's ending is already being handled (a run can report its
            # end twice, for example after a forced Tier 3); don't start over.
            return True
        reason = str(getattr(terminal_event, "reason", "") or "")
        if reason == SOLVED_STOP_REASON:
            self._set_status(STATUS_SOLVED)
            self._release_sleep()
            return True
        if reason == STOPPED_AFTER_EPISODE_REASON:
            self._stop("stopped_after_episode")
            return True
        self._set_status(STATUS_CONSULTING)
        # The run's own sleep owner ended with it; keep the PC awake while the
        # Director decides and waits, until the next episode starts.
        if self._task_replace(self._after_terminal(terminal_event, reason)) is not None:
            self._hold_sleep()
        return True

    def note_user_stopped(self) -> None:
        if self.owns_run:
            self._stop("user_stopped")
        else:
            self._end_repair_stop("user_stopped")

    def note_cleared(self) -> None:
        self._cancel_generation += 1
        self._cancel_pending()
        self._remove_solution_file()
        state = self._ensure_loaded()
        if state:
            state["enabled"] = False
            state["status"] = STATUS_STOPPED
            state["stopped_reason"] = "cleared"
            state["solution"] = None
            self._save()

    def note_workflow_committed(self, owner: str) -> None:
        if owner == "autonomous":
            return
        if self.owns_run:
            self._stop("other_workflow_started")
        else:
            self._end_repair_stop("other_workflow_started")

    def note_backend_shutdown(self) -> None:
        self._shutting_down = True
        self._cancel_generation += 1
        self._cancel_pending()

    def resume_at_boot(self, *, force: bool = False) -> Optional[asyncio.Task]:
        """After a backend restart, continue directing only when the user opted in.

        Otherwise the run stays stopped like a user Stop: its research checkpoint is
        kept and the next Start resumes it. ``force`` is a Save & Restart the user
        asked for: the run continues as it was whatever its restart option says.
        """
        if not self.available or not self.owns_run:
            return None
        if force:
            return self._resume_after_save_restart()
        if not self._ensure_loaded().get("resume_on_restart"):
            self._stop(BACKEND_RESTART_STOP_REASON)
            return None
        return self._schedule_start(BOOT_DELAY_SECONDS, reason="backend_restart")

    def _resume_after_save_restart(self) -> Optional[asyncio.Task]:
        """Continue the run as it was: a scheduled wait keeps the time it had left."""
        state = self._ensure_loaded()
        status = state.get("status")
        delay = SAVE_RESTART_DELAY_SECONDS
        if status == STATUS_WAITING:
            try:
                until = datetime.fromisoformat(str(state.get("waiting_until")))
                delay = max(delay, until.timestamp() - time.time())
            except (TypeError, ValueError):
                pass
        generation = self._cancel_generation
        reason = "save_restart"
        if status == STATUS_WAITING:
            reason = str(state.get("waiting_reason") or reason)
        return self._task_replace(self._start_next(delay, generation, reason))

    async def shutdown(self) -> None:
        # Read the task first: cancelling clears the handle, and the cancelled
        # task (possibly inside a Start) must finish before the backend tears down.
        task = self._task
        self.note_backend_shutdown()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    def _stop(self, reason: str) -> None:
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

        autonomous_coordinator.director_boundary_callback = None
        self._cancel_generation += 1
        self._cancel_pending()
        self._set_status(STATUS_STOPPED, enabled=False, stopped_reason=reason)

    # -- user controls -----------------------------------------------------------

    def set_options(
        self,
        *,
        no_progress_seconds: Optional[int],
        resume_on_restart: Optional[bool] = None,
    ) -> Dict[str, Any]:
        state = self._ensure_loaded()
        if no_progress_seconds is not None:
            state["no_progress_seconds"] = int(no_progress_seconds)
        if resume_on_restart is not None:
            state["resume_on_restart"] = bool(resume_on_restart)
        self._save()
        return self.status_payload()

    def control(self, action: str) -> Dict[str, Any]:
        state = self._ensure_loaded()
        if not self.owns_run:
            raise ValueError("The Director is not directing a run.")
        if action == "review_now":
            self._review_requested = True
        elif action == "stop_after_episode":
            state["stop_after_episode"] = True
            self._save()
        elif action == "cancel_stop_after_episode":
            state["stop_after_episode"] = False
            self._save()
        return self.status_payload()

    def status_payload(self) -> Optional[Dict[str, Any]]:
        if not self.available:
            return None
        state = self._ensure_loaded()
        if not state:
            return None
        history = list(state.get("history") or [])
        solution = state.get("solution") or None
        return {
            "enabled": bool(state.get("enabled")),
            "status": self.status,
            "goal": state.get("goal") or "",
            "episode": int(state.get("episode") or 1),
            # Episodes that started running from a prompt the Director wrote.
            "prompts_started": int(state.get("prompts_started") or 0),
            "sub_goal": state.get("sub_goal") or "",
            "started_at": state.get("started_at"),
            "episode_started_at": state.get("episode_started_at"),
            "last_review_at": state.get("last_review_at"),
            "last_progress_at": state.get("last_progress_at"),
            "no_progress_seconds": int(state.get("no_progress_seconds") or DEFAULT_NO_PROGRESS_SECONDS),
            "stop_after_episode": bool(state.get("stop_after_episode")),
            "resume_on_restart": bool(state.get("resume_on_restart")),
            "review_requested": self._review_requested,
            "waiting_until": state.get("waiting_until"),
            "waiting_reason": state.get("waiting_reason"),
            "stopped_reason": state.get("stopped_reason"),
            # Why the run needs the user's repair, when it stopped for one.
            "repair_reason": state.get("repair_reason"),
            "pending_route_changes": list(state.get("pending_route_changes") or []),
            "last_decision": history[-1] if history else None,
            "decisions": len(history),
            "solved": solution is not None,
            "solved_at": (solution or {}).get("solved_at"),
        }

    def solution_payload(self) -> Optional[Dict[str, Any]]:
        # Only the current goal's verified solution; a new goal leaves an older file behind.
        solved = self._ensure_loaded().get("solution")
        if not isinstance(solved, dict):
            return None
        try:
            payload = json.loads((self._dir() / SOLUTION_FILE_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict) or payload.get("solved_at") != solved.get("solved_at"):
            return None
        return payload

    def _remove_solution_file(self) -> None:
        try:
            (self._dir() / SOLUTION_FILE_NAME).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not remove the earlier Director solution: %s", type(exc).__name__)

    def history_payload(self) -> List[Dict[str, Any]]:
        return list(self._ensure_loaded().get("history") or [])

    # -- at the coordinator's topic-cycle boundary --------------------------------

    async def at_cycle_boundary(self) -> Optional[Dict[str, Any]]:
        """Called inside the episode run; returns a terminal action to end the run."""
        if not self.owns_run or self._consulting:
            return None
        try:
            kind = await self._consultation_due()
            if not kind:
                return None
            outcome = await self._consult(kind, in_run=True)
            return self._in_run_action(outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Director review failed; the research continues")
            await self._broadcast("director_review_failed", {
                "event_id": f"director:{self._ensure_loaded().get('started_at')}:review_failed:{_now_iso()}",
                "error_type": type(exc).__name__,
                "error_detail": redact_log_text(exc, 300),
            })
            self._ensure_loaded()["last_review_at"] = _now_iso()
            self._save()
            return None

    async def _progress_marker(self) -> Dict[str, int]:
        from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
        from backend.autonomous.memory.paper_library import paper_library
        from backend.autonomous.memory.proof_database import proof_database

        accepted = 0
        try:
            for item in await brainstorm_memory.get_all_brainstorms():
                accepted += int(getattr(item, "submission_count", 0) or 0)
        except Exception:
            pass
        papers = proofs = 0
        try:
            # Pruned papers stay counted, so a redundancy prune never hides a new paper.
            papers = len(await paper_library.get_all_papers(include_pruned=True))
        except Exception:
            pass
        try:
            # Prompt-novel proofs only: Lean-verified restatements and duplicates are
            # activity, not progress.
            proofs = len(await proof_database.get_all_proofs(novel_only=True))
        except Exception:
            pass
        return {"accepted_ideas": accepted, "papers": papers, "proofs": proofs}

    async def _consultation_due(self) -> Optional[str]:
        state = self._ensure_loaded()
        now = time.time()
        marker = await self._progress_marker()
        previous = state.get("progress_marker")
        if marker != previous:
            if isinstance(previous, dict):
                # Only new verified proofs or papers count as progress. Accepted
                # brainstorm ideas are activity, not progress: counting them kept the
                # clock at zero while a run circled. Counts that fall (pruning) keep
                # their highest value, so neither a drop nor a recovery counts.
                advanced = False
                for key in GOAL_PROGRESS_KEYS:
                    best = int(previous.get(key) or 0)
                    if int(marker.get(key) or 0) > best:
                        advanced = True
                    else:
                        marker[key] = best
                if advanced:
                    state["last_progress_at"] = _now_iso()
            state["progress_marker"] = marker
            self._save()
        if self._review_requested:
            self._review_requested = False
            return "user_requested"
        last_progress = _parse_iso(state.get("last_progress_at")) or now
        last_review = _parse_iso(state.get("last_review_at")) or now
        no_progress = int(state.get("no_progress_seconds") or DEFAULT_NO_PROGRESS_SECONDS)
        if now - last_progress >= no_progress and now - last_review >= no_progress:
            return "no_progress"
        # No scheduled reviews: the research itself works toward the solution. The
        # Director steps in only when it stalls, when asked, or when the run ends
        # (context overflow, cut-off proofs, provider repair, finished final answer).
        return None

    def _in_run_action(self, outcome: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not outcome:
            return None
        action = outcome.get("action")
        if action == "solved":
            return {
                "reason": SOLVED_STOP_REASON,
                "message": "The Director verified that the research goal is solved. The solution is saved.",
                "payload": {"title": "Goal solved", "recoverable": False, "fatal": False},
            }
        if action == "new_episode":
            if self._ensure_loaded().get("stop_after_episode"):
                return {
                    "reason": STOPPED_AFTER_EPISODE_REASON,
                    "message": "The Director ended this episode and stopped, as requested.",
                    "payload": {"title": "Director stopped", "recoverable": True, "fatal": False},
                }
            return {
                "reason": NEW_EPISODE_STOP_REASON,
                "message": "The Director ended this episode; the next research episode starts shortly.",
                "payload": {"title": "New research episode", "recoverable": True, "fatal": False},
            }
        return None

    # -- after an episode run ended ------------------------------------------------

    async def _after_terminal(self, terminal_event: Any, reason: str) -> None:
        generation = self._cancel_generation
        try:
            if reason == NEW_EPISODE_STOP_REASON:
                if self._ensure_loaded().get("stop_after_episode"):
                    self._stop("stopped_after_episode")
                    return
                # The decision was made inside the run; its session is retired only
                # now that the run has ended and saved its terminal event.
                await self._advance_to_next_episode()
                await self._start_next(EPISODE_START_DELAY_SECONDS, generation, reason)
                return
            kind = self._consult_kind_for(terminal_event, reason)
            if kind is None:
                await self._restart_with_backoff(reason, generation)
                return
            if kind == "provider_repair":
                # A model the run cannot continue without failed definitively (a
                # degraded or withdrawn model, a revoked key, no entitlement).
                # Restarting would only fail again, so direction ends here with no
                # consultation; the user repairs the settings and presses Start.
                await self._stop_for_user_repair(reason)
                return
            try:
                outcome = await self._consult(kind, in_run=False, detail=self._terminal_detail(terminal_event))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A failed consultation is no decision: what happens next follows the
                # ending itself (a context overflow still needs a fresh session, a
                # finished Tier 3 still retires its session, a repair still waits).
                logger.exception("Director consultation failed after the episode ended")
                await self._broadcast("director_review_failed", {
                    "event_id": f"director:{self._ensure_loaded().get('started_at')}:review_failed:{_now_iso()}",
                    "error_type": type(exc).__name__,
                    "error_detail": redact_log_text(exc, 300),
                })
                outcome = None
            if generation != self._cancel_generation:
                return
            await self._apply_after_terminal(outcome, kind, reason, generation)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Director could not decide after the episode ended; resuming")
            if generation == self._cancel_generation:
                await self._restart_with_backoff(reason or "director_error", generation)

    @staticmethod
    def _tier3_answer_complete() -> bool:
        try:
            from backend.autonomous.memory.final_answer_memory import final_answer_memory

            return final_answer_memory.get_state().status == "complete"
        except Exception:
            return False

    @staticmethod
    def _consult_kind_for(terminal_event: Any, reason: str) -> Optional[str]:
        if terminal_event is None:
            # A run ends without a terminal event only when Tier 3 finished its answer;
            # anything else without one is resumed like any other ending.
            return "final_answer_complete" if AutonomousDirector._tier3_answer_complete() else None
        if reason == CONTEXT_OVERFLOW_REASON:
            return "context_overflow"
        if reason == PROOF_TRUNCATION_REASON:
            return "proof_truncation"
        if reason == PROVIDER_REPAIR_STOP_REASON or (
            getattr(terminal_event, "notification_kind", None) == "model_error"
            # A missing local model and a Lean workspace stop (out of memory, a
            # broken cache) can clear on their own: those resume with waits.
            and reason not in {"local_model_unavailable", LEAN_WORKSPACE_REPAIR_REASON}
        ):
            return "provider_repair"
        return None

    @staticmethod
    def _terminal_detail(terminal_event: Any) -> Optional[str]:
        if terminal_event is None:
            return None
        message = str(getattr(terminal_event, "message", "") or "")
        return redact_log_text(message, 800) if message else None

    async def _apply_after_terminal(
        self, outcome: Optional[Dict[str, Any]], kind: str, reason: str, generation: int
    ) -> None:
        action = (outcome or {}).get("action")
        if action == "solved":
            self._set_status(STATUS_SOLVED)
            self._release_sleep()
            return
        if action == "new_episode":
            if self._ensure_loaded().get("stop_after_episode"):
                self._stop("stopped_after_episode")
                return
            await self._start_next(EPISODE_START_DELAY_SECONDS, generation, kind)
            return
        if kind == "context_overflow":
            # The session cannot simply continue: start a fresh one on the same focus.
            await self._begin_new_episode(
                sub_goal=str(self._ensure_loaded().get("sub_goal") or ""),
                carry_forward=str(self._ensure_loaded().get("carry_forward") or ""),
            )
            await self._start_next(EPISODE_START_DELAY_SECONDS, generation, kind)
            return
        if kind == "proof_truncation":
            # An unchanged proof route stays stopped after cut-off proofs (rule 12a), so a
            # resume needs a route change; make one if the Director did not. With no change
            # left to make, the run waits for the user to repair the proof route.
            if self._ensure_proof_route_change():
                await self._restart_with_backoff(reason, generation)
            else:
                await self._stop_for_user_repair(reason)
            return
        if action == "wait_for_repair":
            await self._stop_for_user_repair(reason)
            return
        if kind == "final_answer_complete":
            # The finished session is retired; research continues on the same focus.
            await self._begin_new_episode(
                sub_goal=str(self._ensure_loaded().get("sub_goal") or ""),
                carry_forward=str(self._ensure_loaded().get("carry_forward") or ""),
            )
            await self._start_next(EPISODE_START_DELAY_SECONDS, generation, kind)
            return
        await self._restart_with_backoff(reason, generation)

    async def _stop_for_user_repair(self, reason: str) -> None:
        """End direction: the research cannot go on until the user fixes something.

        Nothing is scheduled and nothing keeps running. The episode, its history and
        focus are kept, so a Start on the same goal with the Director on continues
        this episode with the repaired settings."""
        self._stop(REPAIR_STOP_REASON)
        state = self._ensure_loaded()
        state["repair_reason"] = reason
        self._save()
        self._release_sleep()
        await self._broadcast("director_stopped", {
            "event_id": f"director:{state.get('started_at')}:stopped:{_now_iso()}",
            "reason": REPAIR_STOP_REASON,
            "repair_reason": reason,
            "episode": int(state.get("episode") or 1),
        })

    def _ensure_proof_route_change(self) -> bool:
        """Queue one change to the proof route: lower Rigor & Proofs effort, else proofs off.

        Returns True when a proof route change is queued (now or already)."""
        state = self._ensure_loaded()
        pending = list(state.get("pending_route_changes") or [])
        if any(
            change in {"lower_reasoning_effort:rigor_proofs", "lower_reasoning_effort:all", "proofs_off_next_episode"}
            for change in pending
        ):
            return True
        current = self._build_episode_request()
        lowered = apply_route_changes(
            current, ["lower_reasoning_effort:rigor_proofs"], user_allowed_proofs=bool(state.get("user_allowed_proofs"))
        )
        field_name = ROUTE_GROUP_FIELDS["rigor_proofs"][0]
        if field_name in current and lowered.get(field_name) != current.get(field_name):
            pending.append("lower_reasoning_effort:rigor_proofs")
        elif current.get("allow_research_papers") and current.get("allow_mathematical_proofs"):
            pending.append("proofs_off_next_episode")
        else:
            logger.info("Director found no proof route change to make after cut-off proofs")
            return False
        state["pending_route_changes"] = pending
        self._save()
        return True

    async def _restart_with_backoff(self, reason: str, generation: int) -> None:
        if (
            self._episode_started_mono is not None
            and self._monotonic() - self._episode_started_mono >= HEALTHY_EPISODE_SECONDS
        ):
            self._consecutive_restarts = 0
        delay = min(FIRST_RETRY_SECONDS * (2 ** self._consecutive_restarts), MAX_RETRY_SECONDS)
        self._consecutive_restarts += 1
        await self._start_next(delay, generation, reason)

    async def _start_next(self, delay: float, generation: int, reason: str) -> None:
        if generation != self._cancel_generation:
            return
        until = datetime.fromtimestamp(time.time() + delay, tz=timezone.utc).isoformat()
        self._set_status(STATUS_WAITING, waiting_until=until, waiting_reason=reason)
        self._hold_sleep()
        state = self._ensure_loaded()
        episode = int(state.get("episode") or 1)
        await self._broadcast("director_waiting", {
            "event_id": f"director:{state.get('started_at')}:waiting:{until}",
            "reason": reason,
            "delay_seconds": int(delay),
            "episode": episode,
            # False when the coming start resumes the episode that already ran.
            "new_episode": state.get("run_started_episode") != episode,
        })
        await self._sleep(delay)
        if generation != self._cancel_generation:
            return
        while generation == self._cancel_generation:
            outcome = await self._try_start()
            if outcome != "retry":
                return
            delay = min(FIRST_RETRY_SECONDS * (2 ** self._consecutive_restarts), MAX_RETRY_SECONDS)
            self._consecutive_restarts += 1
            await self._sleep(delay)

    def _schedule_start(self, delay: float, *, reason: str) -> Optional[asyncio.Task]:
        generation = self._cancel_generation
        return self._task_replace(self._start_next(delay, generation, reason))

    def _build_episode_request(self) -> Dict[str, Any]:
        from backend.autonomous.prompts.director_prompts import build_episode_prompt

        state = self._ensure_loaded()
        base = dict(state.get("base_request") or {})
        base.pop("director_review_interval_seconds", None)  # saved before scheduled reviews were removed
        request = apply_route_changes(
            base,
            list(state.get("applied_route_changes") or []) + list(state.get("pending_route_changes") or []),
            user_allowed_proofs=bool(state.get("user_allowed_proofs")),
        )
        request["user_research_prompt"] = build_episode_prompt(
            str(state.get("goal") or ""),
            sub_goal=str(state.get("sub_goal") or ""),
            carry_forward=str(state.get("carry_forward") or ""),
            episode=int(state.get("episode") or 1),
        )
        request["autonomous_director_enabled"] = True
        request["direct_answer_enabled"] = False
        request["max_runtime_seconds"] = None
        return request

    async def _try_start(self) -> str:
        """Start the episode run: ``started``, ``abandoned`` or ``retry``."""
        state = self._ensure_loaded()
        request = self._build_episode_request()
        token = _DIRECTOR_START.set(True)
        try:
            await self._start(request)
        except Exception as exc:
            detail = getattr(exc, "detail", None)
            text = detail if isinstance(detail, str) else (detail or {}).get("message", "") if isinstance(detail, dict) else ""
            if getattr(exc, "status_code", None) == START_CONFLICT_STATUS and (
                "already running" in str(text).lower() or "another workflow" in str(text).lower()
                or "stop " in str(text).lower()
            ) and not self._own_run_still_active():
                logger.info("Director paused: another workflow is active")
                self._stop("other_workflow_active")
                return "abandoned"
            await self._broadcast("director_start_failed", {
                "event_id": f"director:{state.get('started_at')}:start_failed:{_now_iso()}",
                "episode": int(state.get("episode") or 1),
                "error_type": type(exc).__name__,
                "error_detail": redact_log_text(str(text) or type(exc).__name__, 300),
            })
            logger.warning("Director could not start the episode: %s", type(exc).__name__)
            return "retry"
        finally:
            _DIRECTOR_START.reset(token)
        # Requested route changes take effect at this start and stay in effect for
        # every later start (resumes included), in the order they were requested.
        state["applied_route_changes"] = (
            list(state.get("applied_route_changes") or []) + list(state.get("pending_route_changes") or [])
        )
        state["pending_route_changes"] = []
        self._save()
        self._release_sleep()
        return "started"

    @staticmethod
    def _own_run_still_active() -> bool:
        """True while the previous Autonomous run is still finishing (retry, don't give up)."""
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

        return bool(autonomous_coordinator.is_active)

    async def _start(self, request: Dict[str, Any]) -> Any:
        if self._start_request is not None:
            return await self._start_request(request)
        from backend.api.routes.autonomous import start_autonomous_research
        from backend.shared.models import AutonomousResearchStartRequest

        return await start_autonomous_research(AutonomousResearchStartRequest(**request))

    async def _advance_to_next_episode(self) -> None:
        """Begin the episode a decision made inside the previous run asked for."""
        pending = self._ensure_loaded().get("next_episode")
        if not isinstance(pending, dict):
            return
        await self._begin_new_episode(
            sub_goal=str(pending.get("sub_goal") or ""),
            carry_forward=str(pending.get("carry_forward") or ""),
        )

    async def _begin_new_episode(self, *, sub_goal: str, carry_forward: str) -> None:
        """Retire the current session and set the next episode's focus."""
        from backend.autonomous.memory.research_metadata import research_metadata
        from backend.autonomous.memory.session_manager import session_manager

        # The carried proofs and the session's place in the episode list are saved before
        # the session is retired, so a crash between the two cannot lose them.
        await self._carry_session_proofs()
        self._record_episode_session(session_manager.session_id if session_manager.is_session_active else None)
        self._save()
        try:
            await research_metadata.clear_workflow_state()
            if session_manager.is_session_active:
                await session_manager.update_metadata({"status": "complete"})
        except Exception:
            logger.exception("Director could not retire the finished session")
        state = self._ensure_loaded()
        state["episode"] = int(state.get("episode") or 1) + 1
        state["sub_goal"] = sub_goal
        state["carry_forward"] = carry_forward
        state["next_episode"] = None
        state["last_review_at"] = None
        self._save()

    def _record_episode_session(self, session_id: Optional[str]) -> None:
        """Remember which session the current episode ran in; it stays readable afterwards."""
        if not session_id:
            return
        state = self._ensure_loaded()
        episode = int(state.get("episode") or 1)
        sessions = [
            item for item in list(state.get("episode_sessions") or [])
            if isinstance(item, dict) and item.get("session_id") != session_id
        ]
        sessions.append({
            "episode": episode,
            "session_id": str(session_id),
            "sub_goal": str(state.get("sub_goal") or ""),
            "started_at": state.get("episode_started_at"),
            "retired_at": _now_iso(),
        })
        sessions.sort(key=lambda item: int(item.get("episode") or 0))
        state["episode_sessions"] = sessions

    def earlier_episode_sessions(self) -> List[Dict[str, Any]]:
        """Sessions of this goal's earlier episodes, oldest first (never the active session)."""
        if not self.available:
            return []
        from backend.autonomous.memory.session_manager import session_manager

        active = session_manager.session_id if session_manager.is_session_active else None
        state = self._ensure_loaded()
        current = int(state.get("episode") or 1)
        return [
            dict(item) for item in list(state.get("episode_sessions") or [])
            if isinstance(item, dict) and item.get("session_id")
            and item.get("session_id") != active
            and int(item.get("episode") or 0) < current
        ]

    async def carry_over_solution_plan(self) -> Any:
        """The newest earlier episode's approved Progressive Solution Path, or None.

        A new episode starts a new session, which owns a new, empty path. The path
        is about the goal, so the newest non-empty one is carried into it.
        """
        from backend.shared.solution_path.models import DurableSolutionPathState

        if not self.owns_run:
            return None
        root = Path(system_config.data_dir) / "solution_paths"

        def read(session_id: str) -> Any:
            if Path(session_id).name != session_id:
                return None
            try:
                text = (root / session_id / "solution_path_state.json").read_text(encoding="utf-8")
                plan = DurableSolutionPathState.model_validate_json(text).plan
            except (OSError, ValueError):
                return None
            return plan if plan is not None and not plan.is_empty else None

        for item in reversed(self.earlier_episode_sessions()):
            plan = await asyncio.to_thread(read, str(item.get("session_id") or ""))
            if plan is not None:
                return plan
        return None

    async def _carry_session_proofs(self) -> None:
        """Keep the retiring session's verified proof statements for later episodes' solved bar."""
        state = self._ensure_loaded()
        if not state.get("user_allowed_proofs"):
            return
        try:
            from backend.autonomous.agents.director_agent import _proof_records
            from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

            from backend.autonomous.memory.session_manager import session_manager

            run_id = str(autonomous_coordinator.director_run_context().get("run_id") or "")
            session_id = str(session_manager.session_id or "") if session_manager.is_session_active else ""
            records = await _proof_records(True, run_id)
        except Exception:
            logger.exception("Director could not read the finished session's proofs")
            return
        carried = list(state.get("earlier_proofs") or [])
        known = {str(item.get("proof_id")) for item in carried if isinstance(item, dict)}
        episode = int(state.get("episode") or 1)
        for record in records:
            # Every session numbers its proofs from proof_001, so a carried proof is
            # named by its episode too.
            qualified = f"ep{episode}_{record.proof_id}"
            if qualified in known:
                continue
            known.add(qualified)
            carried.append({
                "proof_id": qualified,
                "source_proof_id": record.proof_id,
                "run_id": run_id,
                "session_id": session_id,
                "statement": str(record.theorem_statement or ""),
                "novelty_tier": str(getattr(record, "novelty_tier", "") or ""),
                "episode": episode,
            })
        if len(carried) > EARLIER_PROOFS_LIMIT:
            logger.info(
                "Director keeps the newest %d earlier verified proofs (%d older ones dropped)",
                EARLIER_PROOFS_LIMIT, len(carried) - EARLIER_PROOFS_LIMIT,
            )
            carried = carried[-EARLIER_PROOFS_LIMIT:]
        state["earlier_proofs"] = carried

    # -- consultations ------------------------------------------------------------

    def _agent(self, configs: Dict[str, Any]):
        from backend.autonomous.agents.director_agent import (
            DIRECTOR_ADVERSARY_ROLE_ID,
            DIRECTOR_ROLE_ID,
            DIRECTOR_VERIFIER_ROLE_ID,
            DirectorAgent,
            RoleRoute,
        )
        from backend.shared.api_client_manager import api_client_manager

        routes = []
        for key, role_id in (
            ("director", DIRECTOR_ROLE_ID),
            ("verifier", DIRECTOR_VERIFIER_ROLE_ID),
            ("adversary", DIRECTOR_ADVERSARY_ROLE_ID),
        ):
            config = configs[key]
            api_client_manager.configure_role(role_id, config)
            routes.append(RoleRoute(role_id, config.model_id, config.context_window, config.max_output_tokens))
        return DirectorAgent(*routes)

    def _episode_summary(self, context: Dict[str, Any]) -> str:
        state = self._ensure_loaded()
        marker = state.get("progress_marker") or {}
        started = state.get("episode_started_at") or "unknown"
        lines = [
            f"Episode: {int(state.get('episode') or 1)} (started {started})",
            f"Current focus: {state.get('sub_goal') or 'the original goal itself'}",
            f"Current stage: {context.get('current_tier') or 'unknown'}",
            f"Accepted brainstorm ideas: {marker.get('accepted_ideas', 0)}, "
            f"papers: {marker.get('papers', 0)}, verified proofs: {marker.get('proofs', 0)}",
            f"Last measurable progress: {state.get('last_progress_at') or 'unknown'}",
            "Proof work: " + ("allowed" if context.get("allow_mathematical_proofs") else "off"),
            "Research papers: " + ("allowed" if context.get("allow_research_papers") else "off"),
        ]
        if state.get("carry_forward"):
            lines.append("Notes carried into this episode:\n" + str(state["carry_forward"]))
        return "\n".join(lines)

    def _history_text(self) -> str:
        from backend.autonomous.prompts.director_prompts import format_history_lines

        entries = list(self._ensure_loaded().get("history") or [])[-HISTORY_IN_PROMPT:]
        lines = []
        for entry in entries:
            line = f"Episode {entry.get('episode')} ({entry.get('at')}): {entry.get('decision')}"
            if entry.get("next_prompt"):
                line += f" - new focus: {entry['next_prompt']}"
            if entry.get("reasoning"):
                line += f" - {entry['reasoning']}"
            if entry.get("outcome"):
                line += f" [{entry['outcome']}]"
            lines.append(line)
        return format_history_lines(lines) or "(no earlier decisions)"

    async def _consult(self, kind: str, *, in_run: bool, detail: Optional[str] = None) -> Optional[Dict[str, Any]]:
        from backend.autonomous.agents.director_agent import build_research_snapshot
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
        from backend.autonomous.prompts.director_prompts import consultation_reason_text

        configs = autonomous_coordinator.director_role_configs()
        if not configs:
            return None
        state = self._ensure_loaded()
        context = autonomous_coordinator.director_run_context()
        generation = self._cancel_generation
        self._consulting = True
        consultation_id = f"director:{state.get('started_at')}:review:{_now_iso()}"
        try:
            await self._broadcast("director_review_started", {
                "event_id": f"{consultation_id}:started",
                "reason": kind,
                "episode": int(state.get("episode") or 1),
            })
            agent = self._agent(configs)
            stop_event = autonomous_coordinator._stop_event
            agent.should_stop = lambda: generation != self._cancel_generation or (
                in_run and stop_event.is_set()
            )

            async def snapshot_builder(budget: int):
                return await build_research_snapshot(
                    budget_tokens=budget,
                    allow_proofs=bool(context.get("allow_mathematical_proofs"))
                    or bool(state.get("user_allowed_proofs")),
                    run_id=str(context.get("run_id") or ""),
                    current_topic_id=context.get("current_topic_id"),
                    extra_blocks=[
                        *await self._extra_blocks(kind),
                        self._solution_path_block(),
                    ],
                    earlier_proofs=list(state.get("earlier_proofs") or []),
                    earlier_episodes=self.earlier_episode_sessions(),
                )

            decision = await agent.decide(
                goal=str(state.get("goal") or ""),
                consultation_reason=consultation_reason_text(kind, detail),
                episode_summary=self._episode_summary(context),
                history=self._history_text(),
                feedback=list(state.get("feedback") or [])[-FEEDBACK_LIMIT:],
                snapshot_builder=snapshot_builder,
                carry_forward_max_words=CARRY_FORWARD_MAX_WORDS,
            )
            # A Stop, Clear, or new user start while the model answered ends this
            # consultation: its decision must not retire the session or change state.
            if decision is None or generation != self._cancel_generation:
                return None
            if kind == "context_overflow" and decision.decision == "continue_session":
                decision.decision = "new_session"
            entry = {
                "at": _now_iso(),
                "episode": int(state.get("episode") or 1),
                "consulted_for": kind,
                "decision": decision.decision,
                "next_prompt": decision.next_prompt,
                "route_changes": list(decision.route_changes),
                "progress_assessment": decision.progress_assessment,
                "reasoning": decision.reasoning,
                "browsed_items": list(decision.browsed_items),
            }
            state["last_review_at"] = entry["at"]
            await self._apply_route_changes_now(decision.route_changes)
            if decision.solution_path_update is not None:
                entry["solution_path_proposed"] = True
                await self._propose_solution_path(
                    decision.solution_path_update,
                    defer=not in_run or decision.decision in {"rescope_prompt", "new_session"},
                )
            outcome: Dict[str, Any] = {"action": "continue"}
            if decision.decision in {"rescope_prompt", "new_session"}:
                if in_run:
                    state["next_episode"] = {
                        "sub_goal": decision.next_prompt,
                        "carry_forward": decision.carry_forward,
                    }
                else:
                    await self._begin_new_episode(
                        sub_goal=decision.next_prompt, carry_forward=decision.carry_forward
                    )
                outcome = {"action": "new_episode"}
            elif decision.decision == "candidate_solved":
                solved, reasons = await self._check_solved(agent, context, decision.progress_assessment, kind)
                entry["outcome"] = (
                    "verified solved" if solved else "verification failed" if reasons else "verification interrupted"
                )
                outcome = {"action": "solved"} if solved else {"action": "continue"}
                if not solved and reasons:
                    feedback = list(state.get("feedback") or [])
                    feedback.append("Solved claim rejected: " + " | ".join(reasons)[:3000])
                    state["feedback"] = feedback[-FEEDBACK_LIMIT:]
            elif decision.decision == "wait_for_repair":
                outcome = {"action": "wait_for_repair"}
            history = list(state.get("history") or [])
            history.append(entry)
            state["history"] = history[-HISTORY_LIMIT:]
            self._save()
            await self._broadcast("director_decision", {
                "event_id": f"{consultation_id}:decision",
                "reason": kind,
                "decision": decision.decision,
                "episode": entry["episode"],
                "route_changes": list(decision.route_changes),
                "progress_assessment": decision.progress_assessment[:ASSESSMENT_EVENT_CHARS],
                "browsed_items": len(decision.browsed_items),
            })
            return outcome
        finally:
            self._consulting = False

    async def _extra_blocks(self, kind: str) -> List[str]:
        if kind != "final_answer_complete":
            return []
        try:
            from backend.autonomous.memory.final_answer_memory import final_answer_memory

            text = await final_answer_memory.get_short_form_paper() or await final_answer_memory.get_final_volume()
        except Exception:
            return []
        return [f"TIER 3 FINAL ANSWER JUST WRITTEN BY THE SESSION:\n{text}"] if text else []

    @staticmethod
    def _solution_path_block() -> str:
        """The current session's approved Progressive Solution Path, for the decision only.

        Advisory context, never evidence: it is left out of the candidate solution,
        the verifier, and the adversarial check.
        """
        try:
            from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
            from backend.shared.solution_path.integration import advisory_plan_block

            return advisory_plan_block(autonomous_coordinator.solution_path_manager).strip()
        except Exception:
            logger.exception("Director could not read the Progressive Solution Path")
            return ""

    async def _propose_solution_path(self, update: Dict[str, Any], *, defer: bool) -> None:
        """Queue the Director's path proposal for the usual Main Submitter 1 review.

        ``defer`` keeps the proposal for the next run: a new-episode decision
        belongs to that episode's session, and after a run has ended its own
        path manager is already stopped.
        """
        state = self._ensure_loaded()
        if not defer:
            try:
                from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
                from backend.shared.solution_path.integration import enqueue_optional_update

                manager = autonomous_coordinator.solution_path_manager
                if manager is not None:
                    await enqueue_optional_update(
                        {"solution_path_update": update},
                        manager,
                        proposer_role="director",
                        source_phase="director_review",
                    )
                    return
            except Exception:
                logger.exception("Director could not queue its solution path proposal")
                return
        state["pending_solution_path_update"] = update

    def take_pending_solution_path_update(self) -> Optional[Dict[str, Any]]:
        """Hand a waiting Director path proposal to the session that just started."""
        if not self.owns_run:
            return None
        state = self._ensure_loaded()
        update = state.pop("pending_solution_path_update", None)
        if update is None:
            return None
        self._save()
        return update if isinstance(update, dict) else None

    async def _apply_route_changes_now(self, changes: List[str]) -> None:
        state = self._ensure_loaded()
        pending = list(state.get("pending_route_changes") or [])
        for change in changes:
            if change == "reset_provider_exhaustion":
                try:
                    from backend.api.routes.openrouter import reset_credit_exhaustion

                    await reset_credit_exhaustion()
                except Exception:
                    logger.exception("Director could not reset provider exhaustion")
                continue
            if change not in pending:
                pending.append(change)
        state["pending_route_changes"] = pending

    async def _check_solved(self, agent: Any, context: Dict[str, Any], assessment: str, kind: str):
        from backend.autonomous.agents.director_agent import build_research_snapshot, known_proof_ids

        state = self._ensure_loaded()
        goal = str(state.get("goal") or "")
        allow_proofs = bool(context.get("allow_mathematical_proofs"))
        run_id = str(context.get("run_id") or "")
        extra = await self._extra_blocks(kind)
        # The bar follows the user's Allowed Outputs, not this episode's setting: a
        # Director route change that turns proofs off must not waive the Lean requirement.
        proofs_required = allow_proofs or bool(state.get("user_allowed_proofs"))
        earlier = list(state.get("earlier_proofs") or [])

        async def results_builder(budget: int) -> str:
            snapshot = await build_research_snapshot(
                budget_tokens=budget,
                allow_proofs=proofs_required,
                run_id=run_id,
                current_topic_id=context.get("current_topic_id"),
                extra_blocks=extra,
                earlier_proofs=earlier,
            )
            return snapshot.text

        try:
            solution = await agent.write_candidate_solution(
                goal=goal, director_assessment=assessment, results_builder=results_builder
            )
        except ProviderContextLengthError:
            return False, [
                "The research is too large to write the candidate solution within the Director's context "
                "window, even as a map (the Director's model needs a larger window)."
            ]
        if not solution:
            if agent.should_stop():
                return False, []
            return False, ["The candidate solution could not be written."]
        try:
            verification, review = await self._run_checks(agent, goal, solution, proofs_required, run_id, earlier)
        except ProviderContextLengthError:
            return False, [
                "The candidate solution is too long for the verifier's or adversary's context window. "
                "Write a shorter complete solution (or the checking models need larger windows)."
            ]
        known_proofs = await known_proof_ids(proofs_required, run_id, earlier)
        if agent.should_stop():
            # Stopped mid-check: no verdict, so nothing is recorded as a failed claim
            # and no solution is saved.
            return False, []
        return await self._record_verdict(state, goal, solution, verification, review, proofs_required, known_proofs)

    async def _run_checks(
        self, agent: Any, goal: str, solution: str, proofs_required: bool, run_id: str, earlier: List[Any] = ()
    ):
        from backend.autonomous.agents.director_agent import verified_proofs_block

        verification = await agent.verify_goal(
            goal=goal,
            solution=solution,
            proofs_block=await verified_proofs_block(
                proofs_required, run_id, max(0, agent.verifier.max_input // 4), earlier
            ),
        )
        review = await agent.adversarial_check(
            goal=goal,
            solution=solution,
            proofs_block=await verified_proofs_block(
                proofs_required, run_id, max(0, agent.adversary.max_input // 4), earlier
            ),
        )
        return verification, review

    async def _record_verdict(self, state, goal, solution, verification, review, proofs_required, known_proofs):
        from backend.autonomous.agents.director_agent import evaluate_solved_bar

        passed, reasons = evaluate_solved_bar(
            verification,
            review,
            proofs_allowed=proofs_required,
            known_proofs=known_proofs,
        )
        stamp = _now_iso()
        if not passed:
            await self._broadcast("director_verification_failed", {
                "event_id": f"director:{state.get('started_at')}:verification_failed:{stamp}",
                "episode": int(state.get("episode") or 1),
                "reasons": len(reasons),
                "first_reason": reasons[0][:400] if reasons else "",
            })
            return False, reasons
        record = {
            "solved_at": stamp,
            "goal": goal,
            "episode": int(state.get("episode") or 1),
            "solution": solution,
            "verification": verification.to_payload() if verification else None,
            "adversarial_review": review.to_payload() if review else None,
        }
        try:
            atomic_write_json(self._dir() / SOLUTION_FILE_NAME, record)
        except Exception as exc:
            logger.error("Could not save the Director's verified solution: %s", type(exc).__name__)
        state["solution"] = {"solved_at": stamp, "episode": record["episode"]}
        self._save()
        await self._broadcast("director_goal_solved", {
            "event_id": f"director:{state.get('started_at')}:solved",
            "episode": record["episode"],
            "solved_at": stamp,
        })
        return True, []

    # -- helpers ------------------------------------------------------------------

    def _task_replace(self, coro: Any) -> Optional[asyncio.Task]:
        self._cancel_pending()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return None
        task = loop.create_task(coro, name="autonomous-director")
        self._task = task

        def _done(finished: asyncio.Task) -> None:
            if self._task is finished:
                self._task = None
            if not finished.cancelled() and finished.exception() is not None:
                error = finished.exception()
                logger.error("Director task failed: %s", type(error).__name__)
                if self.owns_run:
                    self._stop("director_error")
                    self._spawn(self._broadcast("director_review_failed", {
                        "event_id": f"director:{self._ensure_loaded().get('started_at')}:task_failed:{_now_iso()}",
                        "error_type": type(error).__name__,
                        "error_detail": "The Director stopped after an unexpected error. Start it again to continue.",
                    }))

        task.add_done_callback(_done)
        return task

    def _spawn(self, coro: Any) -> None:
        try:
            asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()

    def _cancel_pending(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
        self._release_sleep()

    def _hold_sleep(self) -> None:
        if self._sleep_held:
            return
        try:
            sleep_inhibitor.acquire(self._sleep_owner)
            self._sleep_held = True
        except Exception:
            logger.debug("Could not hold sleep inhibition for the Director", exc_info=True)

    def _release_sleep(self) -> None:
        if not self._sleep_held:
            return
        self._sleep_held = False
        try:
            sleep_inhibitor.release(self._sleep_owner)
        except Exception:
            logger.debug("Could not release sleep inhibition for the Director", exc_info=True)

    async def _broadcast(self, event: str, data: Dict[str, Any]) -> None:
        try:
            from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

            await autonomous_coordinator._broadcast(event, data)
        except Exception:
            logger.debug("Could not broadcast %s", event, exc_info=True)


autonomous_director = AutonomousDirector()
