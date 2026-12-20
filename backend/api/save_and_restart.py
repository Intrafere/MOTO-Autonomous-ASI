"""Save & Restart: restart MOTO's backend and resume what was running.

Desktop only. A user-confirmed request (the Save & Restart button or
``moto restart --yes``) records a one-shot restart plan under the data root:
the running top-level workflow with the start settings it was started with, and
every active manual proof check with its check request and progress. A detached
launcher helper (``moto_launcher.py --moto-restart-backend``) waits for this
backend to finish MOTO's normal shutdown, which saves every checkpoint, then
opens the backend again in its own window on the same port, with the same
token, so the open browser page and the frontend keep working.

At the next boot the plan is read once and deleted, then:

- an Autonomous run (plain or direct answer) starts again from its saved
  checkpoint with its start settings, its remaining runtime limit re-armed, and
  a direct answer that was being written is written again;
- a run the 24/7 Director owned is continued by the Director, whatever its
  "Resume after MOTO restarts" option says;
- an Aggregator, Single Paper Writer or Proof Solver run starts again with its
  start settings (each Start continues its saved progress);
- each manual proof check is queued again with the same source, mode, models
  and limits, continuing its round numbering and empty-round streak.

Model calls that were in flight when the backend closed are sent again by the
resumed work. Nothing here changes what a plain backend restart or crash does.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.shared.atomic_json import atomic_write_json
from backend.shared.config import system_config

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER_PATH = REPO_ROOT / "moto_launcher.py"
LAUNCHER_STATE_PATH = REPO_ROOT / ".moto_launcher_state.json"

RESTART_DIR_NAME = ".moto_restart"
PLAN_FILE_NAME = "restart_plan.json"
HELPER_REQUEST_FILE_NAME = "restart_request.json"
PENDING_FILE_NAME = "pending.json"
HELPER_RESULT_FILE_NAME = "last_restart.json"
HELPER_LOG_FILE_NAME = "restart_helper.log"

PLAN_SCHEMA = "moto-save-restart-plan-v1"
HELPER_REQUEST_SCHEMA = "moto-save-restart-request-v1"

# A plan left behind by a restart that never came back (for example the helper
# failed and MOTO was launched by hand much later) is not applied.
PLAN_MAX_AGE_SECONDS = 2 * 3600
# How long the helper waits for the old backend before giving up on it.
HELPER_DEADLINE_SECONDS = 20 * 60
# The helper's work after the old backend exits: three 60 s release waits,
# up to 300 s for the new backend to become healthy, plus a margin.
HELPER_AFTER_EXIT_SECONDS = 3 * 60 + 300 + 300
# Lets the restart response reach the caller before shutdown begins.
EXIT_DELAY_SECONDS = 1.0
# Lets the new backend finish starting before work is resumed.
RESTORE_DELAY_SECONDS = 2.0

WORKFLOW_OWNER_MODES = {
    "manual_aggregator": "aggregator",
    "manual_compiler": "compiler",
    "manual_compiler_proof_only": "compiler",
    "autonomous": "autonomous",
    "leanoj": "leanoj",
}
MODE_LABELS = {
    "aggregator": "Aggregator",
    "compiler": "Single Paper Writer",
    "autonomous": "Autonomous Research",
    "think": "Autonomous Research (direct answer)",
    "director": "Autonomous Research with the 24/7 Director",
    "leanoj": "Proof Solver",
}
TEMPLATE_MODES = ("aggregator", "compiler", "autonomous", "think", "leanoj")
RUN_MODE_LABELS = {"one_round": "one round", "loop_with_pruning": "continuous loop"}


RESTARTING_MESSAGE = "MOTO is restarting; start it again once MOTO is back."


class SaveRestartUnavailable(RuntimeError):
    """A restart cannot be requested now; the message says why."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SaveAndRestart:
    """Owns the restart request, its plan, and the resume after the next boot."""

    def __init__(self) -> None:
        # Identifies this backend process, so callers can tell the new one apart.
        self.boot_id = uuid.uuid4().hex
        self._pending_restart_id: Optional[str] = None
        self._restore: Dict[str, Any] = {"state": "none", "restart_id": None, "items": []}
        self._restore_task: Optional[asyncio.Task] = None
        # Tests replace these seams.
        self._launcher_record_reader: Callable[[], Optional[dict]] = self._read_launcher_record
        self._spawn_helper: Callable[[Path], None] = self._spawn_launcher_helper
        self._request_exit: Callable[[], None] = _raise_shutdown_signal
        self._sleep: Callable[[float], Any] = asyncio.sleep

    # -- paths ------------------------------------------------------------

    def _dir(self) -> Path:
        return Path(system_config.data_dir) / RESTART_DIR_NAME

    def _plan_path(self) -> Path:
        return self._dir() / PLAN_FILE_NAME

    def pending_marker_path(self) -> Path:
        return self._dir() / PENDING_FILE_NAME

    # -- availability -----------------------------------------------------

    def _read_launcher_record(self) -> Optional[dict]:
        """The launcher-state record of this exact backend process, if any."""
        try:
            payload = json.loads(LAUNCHER_STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        pid = os.getpid()
        for record in (payload.get("instances") or []) if isinstance(payload, dict) else []:
            if (
                isinstance(record, dict)
                and record.get("backend_window_pid") == pid
                and str(record.get("instance_id")) == str(system_config.instance_id)
            ):
                return record
        return None

    @property
    def restart_pending(self) -> bool:
        return self._pending_restart_id is not None

    def unavailable_reason(self) -> str:
        """Why a restart cannot be requested now; empty when it can."""
        if system_config.generic_mode:
            return "Save & Restart is only available in the desktop app."
        if self._pending_restart_id is not None:
            return "A restart is already under way."
        if self._launcher_record_reader() is None:
            return (
                "This backend was not opened by MOTO's launcher (or runs inside a terminal "
                "window MOTO cannot reopen), so MOTO cannot start it again by itself. "
                "Close MOTO and launch it again instead."
            )
        return ""

    # -- plan -------------------------------------------------------------

    def _load_template(self, mode: str) -> Optional[Dict[str, Any]]:
        from backend.shared.cli_control import START_TEMPLATE_DIR_NAME

        path = Path(system_config.data_dir) / START_TEMPLATE_DIR_NAME / f"{mode}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        request = payload.get("request") if isinstance(payload, dict) else None
        return request if isinstance(request, dict) else None

    def _capture_workflow(self) -> Optional[Dict[str, Any]]:
        from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
        from backend.autonomous.core.autonomous_director import autonomous_director
        from backend.shared.workflow_start_guard import workflow_start_guard

        # The Director owns its run even while it waits between episodes.
        if autonomous_director.owns_run:
            return {"mode": "director", "template": None}
        owner = workflow_start_guard.active_owner
        mode = WORKFLOW_OWNER_MODES.get(owner or "")
        if mode is None:
            return None
        entry: Dict[str, Any] = {"mode": mode}
        if mode == "autonomous":
            if autonomous_coordinator.direct_answer_enabled:
                mode = "think"
                entry["mode"] = mode
            limit = autonomous_coordinator.get_runtime_limit()
            if isinstance(limit, dict) and limit.get("remaining_seconds") is not None:
                entry["remaining_runtime_seconds"] = max(0.0, float(limit["remaining_seconds"]))
            # Set while a direct answer is prepared or written: the reason it was asked for.
            entry["direct_answer_reason"] = str(autonomous_coordinator.direct_answer_reason or "")
        entry["template"] = self._load_template(mode)
        return entry

    async def capture_plan(self) -> Dict[str, Any]:
        """What a restart now would resume (nothing is written)."""
        from backend.autonomous.core.proof_run_manager import proof_run_manager

        return {
            "schema": PLAN_SCHEMA,
            "created_at": _utc_now(),
            "created_at_epoch": time.time(),
            "boot_id": self.boot_id,
            "workflow": self._capture_workflow(),
            "proof_runs": await proof_run_manager.restart_requests(),
            # Usage limits still in force carry over: a restart is not a user retry.
            "provider_cooldowns": self._capture_provider_cooldowns(),
        }

    @staticmethod
    def _capture_provider_cooldowns() -> List[Dict[str, Any]]:
        try:
            from backend.shared.api_client_manager import api_client_manager

            return api_client_manager.active_provider_cooldowns()
        except Exception:
            logger.exception("Save & Restart could not read the provider cooldowns")
            return []

    @staticmethod
    def restore_provider_cooldowns(plan: Optional[Dict[str, Any]]) -> List[str]:
        """Re-apply the plan's unexpired provider cooldowns before anything resumes."""
        if not isinstance(plan, dict):
            return []
        try:
            from backend.shared.api_client_manager import api_client_manager

            restored = api_client_manager.restore_provider_cooldowns(plan.get("provider_cooldowns"))
        except Exception:
            logger.exception("Save & Restart could not restore the provider cooldowns")
            return []
        if restored:
            logger.info("Save & Restart kept provider cooldowns for: %s", ", ".join(restored))
        return restored

    @staticmethod
    def summarize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
        """The user-facing description of a plan (no settings or model details)."""
        workflow = plan.get("workflow") or None
        notes: List[str] = []
        workflow_summary = None
        if workflow:
            mode = workflow.get("mode")
            workflow_summary = {"mode": mode, "label": MODE_LABELS.get(mode, str(mode))}
            if mode != "director" and not workflow.get("template"):
                notes.append(
                    f"MOTO has no saved start settings for {workflow_summary['label']}, so it "
                    "cannot start it again after the restart. Its progress is still saved: "
                    "press Start to continue it."
                )
            if workflow.get("remaining_runtime_seconds") is not None:
                workflow_summary["remaining_runtime_seconds"] = int(workflow["remaining_runtime_seconds"])
        proof_runs = [
            {
                "source_type": run.get("request", {}).get("source_type"),
                "source_id": run.get("request", {}).get("source_id"),
                "source_title": run.get("source_title") or "",
                "run_mode": run.get("request", {}).get("run_mode"),
                "run_mode_label": RUN_MODE_LABELS.get(run.get("request", {}).get("run_mode"), ""),
                "last_completed_round": (run.get("resume_progress") or {}).get("last_completed_round", 0),
            }
            for run in plan.get("proof_runs") or []
        ]
        return {
            "workflow": workflow_summary,
            "proof_runs": proof_runs,
            "nothing_running": workflow_summary is None and not proof_runs,
            "notes": notes,
        }

    # -- status -------------------------------------------------------------

    async def status(self) -> Dict[str, Any]:
        reason = self.unavailable_reason()
        plan = await self.capture_plan() if self._pending_restart_id is None else None
        return {
            "boot_id": self.boot_id,
            "available": not reason,
            "unavailable_reason": reason,
            "restart_pending": self._pending_restart_id is not None,
            "plan": self.summarize_plan(plan) if plan is not None else None,
            "restore": dict(self._restore, items=list(self._restore.get("items") or [])),
            "last_helper_result": self._read_helper_result(),
        }

    def _read_helper_result(self) -> Optional[Dict[str, Any]]:
        try:
            payload = json.loads((self._dir() / HELPER_RESULT_FILE_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        return {key: payload.get(key) for key in ("ok", "restart_id", "finished_at", "error")}

    # -- request ------------------------------------------------------------

    async def request_restart(self) -> Dict[str, Any]:
        """Save the plan, hand the relaunch to the launcher helper, then exit."""
        from backend.shared.workflow_start_guard import workflow_start_guard

        async with workflow_start_guard.reserve():
            reason = self.unavailable_reason()
            if reason:
                raise SaveRestartUnavailable(reason)
            record = self._launcher_record_reader() or {}
            restart_id = uuid.uuid4().hex
            plan = await self.capture_plan()
            plan["restart_id"] = restart_id
            directory = self._dir()
            directory.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self._plan_path(), plan)
            request_path = directory / HELPER_REQUEST_FILE_NAME
            atomic_write_json(request_path, self._helper_request(restart_id, record))
            atomic_write_json(self.pending_marker_path(), {
                "restart_id": restart_id,
                "requested_at": _utc_now(),
                "deadline_epoch": time.time() + HELPER_DEADLINE_SECONDS + HELPER_AFTER_EXIT_SECONDS,
                "backend_pid": os.getpid(),
            })
            try:
                self._spawn_helper(request_path)
            except Exception as exc:
                for path in (self._plan_path(), request_path, self.pending_marker_path()):
                    try:
                        path.unlink()
                    except OSError:
                        pass
                logger.error("Save & Restart could not start the launcher helper: %s", exc)
                raise SaveRestartUnavailable(
                    "MOTO could not start its restart helper, so nothing was restarted."
                ) from exc
            self._pending_restart_id = restart_id
            workflow_start_guard.start_block_reason = RESTARTING_MESSAGE
        logger.info("Save & Restart %s requested; the backend closes now and reopens", restart_id)
        asyncio.get_running_loop().call_later(EXIT_DELAY_SECONDS, self._request_exit)
        return {
            "restart_id": restart_id,
            "boot_id": self.boot_id,
            "plan": self.summarize_plan(plan),
        }

    def _helper_request(self, restart_id: str, record: dict) -> Dict[str, Any]:
        lock_pid = _read_runtime_lock_pid(Path(system_config.data_dir))
        return {
            "schema": HELPER_REQUEST_SCHEMA,
            "restart_id": restart_id,
            "backend_pid": os.getpid(),
            "python_executable": sys.executable,
            "instance_id": str(system_config.instance_id),
            "backend_host": str(system_config.backend_host),
            "backend_port": int(system_config.backend_port),
            "data_root": str(Path(system_config.data_dir).resolve()),
            "log_root": str(Path(system_config.logs_dir or "backend/logs").resolve()),
            # The default instance keeps its advisory runtime lock current.
            "write_runtime_lock": lock_pid == os.getpid(),
            "launcher_record": {
                key: record.get(key)
                for key in ("instance_id", "backend_window_pid", "frontend_window_pid")
            },
            "deadline_seconds": HELPER_DEADLINE_SECONDS,
        }

    def _spawn_launcher_helper(self, request_path: Path) -> None:
        log_path = Path(system_config.logs_dir or "backend/logs") / HELPER_LOG_FILE_NAME
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(LAUNCHER_PATH), "--moto-restart-backend", str(request_path)]
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"\n=== Save & Restart helper ({_utc_now()}) ===\n")
            stream.flush()
            kwargs: Dict[str, Any] = {
                "cwd": str(REPO_ROOT),
                "env": os.environ.copy(),
                "stdin": subprocess.DEVNULL,
                "stdout": stream,
                "stderr": subprocess.STDOUT,
                "close_fds": True,
            }
            if sys.platform == "win32":
                base = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200
                )
                breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
                try:
                    # Leave any job object, so closing the backend never closes the helper.
                    subprocess.Popen(command, creationflags=base | breakaway, **kwargs)
                    return
                except OSError:
                    pass
                subprocess.Popen(command, creationflags=base, **kwargs)
                return
            subprocess.Popen(command, start_new_session=True, **kwargs)

    # -- boot -------------------------------------------------------------

    def take_plan_at_boot(self) -> Optional[Dict[str, Any]]:
        """Read and delete the restart plan; None when there is none to apply."""
        if system_config.generic_mode:
            return None
        path = self._plan_path()
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            path.unlink()
        except OSError:
            logger.warning("Save & Restart could not remove its plan file; it is applied once anyway")
        try:
            plan = json.loads(raw)
        except ValueError:
            logger.warning("Save & Restart plan is unreadable; nothing is resumed")
            return None
        if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
            return None
        workflow = plan.get("workflow")
        proof_runs = plan.get("proof_runs")
        if workflow is not None and not isinstance(workflow, dict):
            logger.warning("Save & Restart plan has an unreadable workflow; nothing is resumed")
            return None
        if proof_runs is not None and not isinstance(proof_runs, list):
            logger.warning("Save & Restart plan has unreadable proof checks; nothing is resumed")
            return None
        plan["proof_runs"] = [run for run in proof_runs or [] if isinstance(run, dict)]
        try:
            age = time.time() - float(plan.get("created_at_epoch") or 0)
        except (TypeError, ValueError):
            logger.warning("Save & Restart plan has no readable time; nothing is resumed")
            return None
        if age > PLAN_MAX_AGE_SECONDS or age < -300:
            logger.info("Save & Restart plan is %.0f s old; it is not applied", age)
            return None
        self._restore = {
            "state": "pending",
            "restart_id": plan.get("restart_id"),
            "items": [],
        }
        return plan

    @staticmethod
    def resumes_autonomous(plan: Optional[Dict[str, Any]]) -> bool:
        workflow = (plan or {}).get("workflow") or {}
        return workflow.get("mode") in {"autonomous", "think", "director"}

    @staticmethod
    def allows_leanoj_boot_start(plan: Optional[Dict[str, Any]]) -> bool:
        """The opt-in Proof Solver boot start may run unless the plan resumes another workflow."""
        workflow = (plan or {}).get("workflow") or {}
        return not workflow or workflow.get("mode") == "leanoj"

    @staticmethod
    def resumes_director(plan: Optional[Dict[str, Any]]) -> bool:
        return ((plan or {}).get("workflow") or {}).get("mode") == "director"

    def schedule_restore(self, plan: Optional[Dict[str, Any]]) -> Optional[asyncio.Task]:
        if plan is None:
            return None
        self._restore_task = asyncio.get_running_loop().create_task(self._restore_after(plan))
        return self._restore_task

    async def _restore_after(self, plan: Dict[str, Any]) -> None:
        try:
            await self._sleep(RESTORE_DELAY_SECONDS)
            self._restore["state"] = "running"
            await self._restore_workflow(plan.get("workflow"))
            for run in plan.get("proof_runs") or []:
                await self._restore_proof_run(run)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Save & Restart resume failed")
            self._add_item("restore", "Resume", "failed", type(exc).__name__)
        finally:
            self._restore["state"] = "done"
            self._restore["finished_at"] = _utc_now()
            self._write_restore_result()

    def _add_item(self, kind: str, label: str, status: str, detail: str = "") -> None:
        self._restore.setdefault("items", []).append({
            "kind": kind,
            "label": label,
            "status": status,
            "detail": detail[:500],
        })
        log = logger.info if status != "failed" else logger.warning
        log("Save & Restart: %s %s%s", label, status, f" ({detail})" if detail else "")

    def _write_restore_result(self) -> None:
        try:
            atomic_write_json(self._dir() / "last_restore.json", dict(self._restore, saved_at=_utc_now()))
        except Exception:
            logger.debug("Could not save the Save & Restart result", exc_info=True)

    async def _restore_workflow(self, workflow: Optional[Dict[str, Any]]) -> None:
        if not workflow:
            return
        from backend.shared.workflow_start_guard import workflow_start_guard

        mode = str(workflow.get("mode") or "")
        label = MODE_LABELS.get(mode, mode)
        if mode == "director":
            # The Director was told at boot to continue (resume_at_boot(force=True)).
            from backend.autonomous.core.autonomous_director import autonomous_director

            if not autonomous_director.owns_run:
                self._add_item("workflow", label, "failed", "The 24/7 Director is no longer directing this run.")
            elif autonomous_director.save_restart_holds_for_repair():
                self._add_item(
                    "workflow", label, "held",
                    "The 24/7 Director still waits for you to fix its settings and press Start.",
                )
            else:
                self._add_item("workflow", label, "resumed", "The 24/7 Director continues its run.")
            return
        owner = workflow_start_guard.active_owner
        if owner is not None:
            if WORKFLOW_OWNER_MODES.get(owner) == ("autonomous" if mode == "think" else mode):
                self._add_item("workflow", label, "resumed", "It was already running again.")
            else:
                self._add_item("workflow", label, "failed", "Another workflow started first.")
            return
        template = workflow.get("template")
        if not isinstance(template, dict):
            self._add_item(
                "workflow", label, "failed",
                "No saved start settings; press Start to continue from the saved progress.",
            )
            self._fall_back_to_auto_resume(mode)
            return
        try:
            await self._start_workflow(mode, template, workflow)
        except Exception as exc:
            self._add_item("workflow", label, "failed", _error_detail(exc))
            self._fall_back_to_auto_resume(mode)
            return
        self._add_item("workflow", label, "resumed")

    @staticmethod
    def _fall_back_to_auto_resume(mode: str) -> None:
        """The plan skipped the opt-in Autonomous boot resume; let it retry when it is on."""
        if mode not in {"autonomous", "think"}:
            return
        from backend.api.autonomous_auto_resume import autonomous_auto_resume

        autonomous_auto_resume.resume_at_boot()

    async def _start_workflow(self, mode: str, template: Dict[str, Any], workflow: Dict[str, Any]) -> None:
        if mode in {"autonomous", "think"}:
            from backend.api.routes.autonomous import (
                finish_autonomous_with_direct_answer,
                start_autonomous_research,
            )
            from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
            from backend.shared.models import AutonomousResearchStartRequest

            remaining = workflow.get("remaining_runtime_seconds")
            answer_reason = str(workflow.get("direct_answer_reason") or "")
            await start_autonomous_research(AutonomousResearchStartRequest(**template))
            if answer_reason:
                # The answer was being written: write it again for the same reason.
                await finish_autonomous_with_direct_answer(answer_reason)
            elif remaining is not None:
                # Rule 1a's limit belongs to the Start being resumed; it keeps what was left.
                autonomous_coordinator.arm_runtime_limit(max(60.0, float(remaining)))
            return
        if mode == "aggregator":
            from backend.api.routes.aggregator import start_aggregator
            from backend.shared.models import AggregatorStartRequest

            await start_aggregator(AggregatorStartRequest(**template))
            return
        if mode == "compiler":
            from backend.api.routes.compiler import start_compiler
            from backend.shared.models import CompilerStartRequest

            await start_compiler(CompilerStartRequest(**template))
            return
        if mode == "leanoj":
            from backend.api.routes.leanoj import start_leanoj
            from backend.shared.models import LeanOJStartRequest

            await start_leanoj(LeanOJStartRequest(**template))
            return
        raise ValueError(f"Unknown workflow mode {mode!r}")

    async def _restore_proof_run(self, run: Dict[str, Any]) -> None:
        from backend.api.routes.proofs import _active_autonomous_session_id, queue_manual_proof_check
        from backend.shared.models import ProofCheckRequest

        raw_request = run.get("request")
        request_payload = dict(raw_request) if isinstance(raw_request, dict) else {}
        title = run.get("source_title") or request_payload.get("source_id") or "source"
        label = f"Proof check of {title}"
        pinned = str(run.get("pinned_session_id") or "")
        source_id = str(request_payload.get("source_id") or "")
        if pinned and ":" not in source_id and _active_autonomous_session_id() != pinned:
            # The source's session is no longer the active one: address it directly.
            request_payload["source_id"] = f"{pinned}:{source_id}"
        try:
            request = ProofCheckRequest(**request_payload)
            await queue_manual_proof_check(request, resume_progress=run.get("resume_progress"))
        except Exception as exc:
            self._add_item("proof_run", label, "failed", _error_detail(exc))
            return
        self._add_item("proof_run", label, "resumed")

    async def shutdown(self) -> None:
        task, self._restore_task = self._restore_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _raise_shutdown_signal() -> None:
    """Ask uvicorn for its normal shutdown, exactly like Ctrl+C in its window."""
    try:
        signal.raise_signal(signal.SIGINT)
    except (OSError, ValueError) as exc:  # pragma: no cover - platform specific
        logger.error("Save & Restart could not ask the backend to close: %s", exc)


def _read_runtime_lock_pid(data_root: Path) -> Optional[int]:
    try:
        payload = json.loads((data_root / ".moto_runtime.lock").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pid = payload.get("backend_pid") if isinstance(payload, dict) else None
    return pid if isinstance(pid, int) else None


def _error_detail(exc: BaseException) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict) and isinstance(detail.get("message"), str):
        return detail["message"]
    return type(exc).__name__


save_and_restart = SaveAndRestart()
