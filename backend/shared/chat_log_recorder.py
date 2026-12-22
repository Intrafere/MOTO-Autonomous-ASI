"""Opt-in, desktop-only record of every model call and Lean check, saved per run.

When ``system_config.chat_log_capture_enabled`` is on (never in generic mode),
each completed or failed model call is appended verbatim to the run's
``events.jsonl``: the exact request messages and settings, the complete
provider reply (including any readable reasoning the provider returned),
timing, route and token usage. Every Lean check is recorded with the exact
source checked and Lean's full output, and the checked sources are kept as
content-addressed artifacts. ``chat_log_export`` turns a run into a
submission package.

Nothing here edits the record: research text is stored exactly as sent and
received. Provider credentials never reach it, because only request bodies and
response bodies are captured, never headers. Writing happens off the event
loop and a failure to write never affects the call being recorded.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import hashlib
import json
import logging
import os
import re
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from backend.shared.config import system_config

logger = logging.getLogger(__name__)

RECORD_FORMAT = "moto-chat-log/v1"
CHAT_LOG_DIRNAME = "chat_logs"
EVENTS_FILENAME = "events.jsonl"
RUN_FILENAME = "run.json"
ARTIFACTS_DIRNAME = "artifacts"
# Top-level response key a provider client fills with reasoning it read but does
# not pass on as answer text (Claude thinking blocks, Responses reasoning items,
# OpenRouter reasoning_details). Only filled while capture is on.
RAW_REASONING_KEY = "_moto_raw_reasoning"

def responses_reasoning_items(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Readable reasoning from a Responses API reply (summaries and reasoning text).

    Encrypted reasoning is recorded only as present, never as text.
    """
    items: List[Dict[str, Any]] = []
    for item in (data or {}).get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            continue
        entry: Dict[str, Any] = {"type": "reasoning", "id": item.get("id")}
        summary = [
            part.get("text")
            for part in item.get("summary") or []
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        text = [
            part.get("text")
            for part in item.get("content") or []
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if summary:
            entry["summary"] = summary
        if text:
            entry["text"] = text
        if item.get("encrypted_content"):
            entry["encrypted"] = True
        items.append(entry)
    return items


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ChatLogRunScope:
    """The run a model call or Lean check belongs to."""

    workflow_mode: str
    run_id: str
    # What the run is, in words (for example the source a proof check ran on).
    label: str = ""


_RUN_SCOPE: ContextVar[Optional[ChatLogRunScope]] = ContextVar("moto_chat_log_run_scope", default=None)
_IN_LEAN_RECORD: ContextVar[bool] = ContextVar("moto_chat_log_in_lean_record", default=False)
# The run of the latest model call in this task, so a Lean check that follows a
# model call lands in the same run folder even when no scope was set explicitly.
_LAST_CALL_SCOPE: ContextVar[Optional[ChatLogRunScope]] = ContextVar("moto_chat_log_last_call_scope", default=None)
BLOBS_DIRNAME = "blobs"
BLOB_KEY = "$moto_blob"
# Request text at least this long is stored once per run and referenced by hash,
# because every call resends the whole conversation so far.
BLOB_MIN_CHARS = 2048
WRITE_FAILURES_FILENAME = "write_failures.log"


def capture_enabled() -> bool:
    """True when calls should be recorded (desktop mode with the setting on)."""
    return bool(getattr(system_config, "chat_log_capture_enabled", False)) and not system_config.generic_mode


def current_run_scope() -> Optional[ChatLogRunScope]:
    return _RUN_SCOPE.get()


def set_task_run_scope(workflow_mode: str, run_id: str, label: str = "") -> None:
    """Attribute the rest of the current task (and tasks it starts) to one run.

    For a background task that is the whole run, such as one proof check.
    """
    _RUN_SCOPE.set(ChatLogRunScope(str(workflow_mode or "unknown"), str(run_id or ""), str(label or "")))


def remember_call_scope(scope: ChatLogRunScope) -> None:
    """Note the run of a model call so later Lean checks in this task follow it."""
    _LAST_CALL_SCOPE.set(scope)


@contextmanager
def chat_log_run_scope(workflow_mode: str, run_id: str, label: str = "") -> Iterator[None]:
    """Attribute every call made inside this block (and tasks it starts) to one run."""
    token = _RUN_SCOPE.set(ChatLogRunScope(str(workflow_mode or "unknown"), str(run_id or ""), str(label or "")))
    try:
        yield
    finally:
        _RUN_SCOPE.reset(token)


@contextmanager
def lean_record_guard() -> Iterator[bool]:
    """Yield True for the outermost Lean check only, so a delegated check is recorded once."""
    if _IN_LEAN_RECORD.get():
        yield False
        return
    token = _IN_LEAN_RECORD.set(True)
    try:
        yield True
    finally:
        _IN_LEAN_RECORD.reset(token)


def safe_component(value: str, fallback: str) -> str:
    cleaned = _SAFE_COMPONENT.sub("_", str(value or "")).strip("._")
    return cleaned[:120] or fallback


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    """Deep-copy into plain JSON values, keeping every field and string exactly."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _jsonable(model_dump(mode="json"))
        except Exception:
            pass
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict) and attributes:
        return {str(key): _jsonable(item) for key, item in attributes.items() if not str(key).startswith("_")}
    return str(value)


def _error_record(error: Optional[BaseException]) -> Optional[Dict[str, Any]]:
    if error is None:
        return None
    try:
        message = str(error)
    except Exception:
        message = "<message unavailable>"
    return {"type": type(error).__name__, "message": message}


def request_snapshot(call_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """The request a model receives: every public argument, unchanged.

    MOTO's private routing switches (``_moto_*``) are kept apart so the record
    still shows them without mixing them into the provider request.
    """
    request: Dict[str, Any] = {}
    routing: Dict[str, Any] = {}
    for key, value in call_kwargs.items():
        if key.startswith("_"):
            if key in {"_moto_reasoning_effort_override", "_moto_force_boost_mode", "_moto_auto_effort_steps"}:
                routing[key] = _jsonable(value)
            continue
        request[key] = _jsonable(value)
    if routing:
        request["moto_routing"] = routing
    return request


def _folder_size(folder: Path) -> int:
    """Total size of the files in a run folder.

    A running run keeps writing (artifact temp files appear and are renamed), so
    a file that disappears between listing and measuring is skipped, never an error.
    """
    total = 0
    for directory, _subfolders, files in os.walk(folder):
        for name in files:
            try:
                total += os.stat(os.path.join(directory, name)).st_size
            except OSError:
                continue
    return total


class ChatLogRecorder:
    """Append-only per-run records under ``<data root>/chat_logs``."""

    def __init__(self) -> None:
        self._locks: Dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # --- paths -----------------------------------------------------------------------
    def root(self) -> Path:
        return Path(system_config.data_dir) / CHAT_LOG_DIRNAME

    def run_dir(self, scope: ChatLogRunScope) -> Path:
        return (
            self.root()
            / safe_component(scope.workflow_mode, "unknown")
            / safe_component(scope.run_id, "unscoped")
        )

    def _lock_for(self, path: Path) -> threading.Lock:
        key = str(path)
        with self._locks_guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    # --- writing ---------------------------------------------------------------------
    def _write_event(self, scope: ChatLogRunScope, event: Dict[str, Any], artifacts: Dict[str, str]) -> None:
        run_dir = self.run_dir(scope)
        with self._lock_for(run_dir):
            run_dir.mkdir(parents=True, exist_ok=True)
            run_file = run_dir / RUN_FILENAME
            if not run_file.exists():
                _atomic_write(run_file, (json.dumps({
                    "format": RECORD_FORMAT,
                    "workflow_mode": scope.workflow_mode,
                    "run_id": scope.run_id,
                    "label": scope.label or None,
                    "created_at": utc_now_iso(),
                }, indent=2) + "\n").encode("utf-8"))
            for relative, data in artifacts.items():
                target = run_dir / relative
                if not target.exists():
                    _atomic_write(target, data.encode("utf-8") if isinstance(data, str) else data)
            line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
            with (run_dir / EVENTS_FILENAME).open("a+b") as handle:
                handle.seek(0, 2)
                if handle.tell():
                    handle.seek(-1, 2)
                    if handle.read(1) != b"\n":
                        # A record was cut short (for example by a crash); end it so
                        # only that record is lost, never this one.
                        handle.write(b"\n")
                handle.write(line)
                handle.flush()

    def _note_write_failure(self, scope: ChatLogRunScope, what: str) -> None:
        """Leave a trace that a record is missing, so an export can say so."""
        try:
            run_dir = self.run_dir(scope)
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / WRITE_FAILURES_FILENAME).open("a", encoding="utf-8") as handle:
                handle.write(f"{utc_now_iso()} {what}\n")
        except Exception:
            logger.debug("Could not note a chat-log write failure", exc_info=True)

    async def record_model_call(self, **fields: Any) -> None:
        """Record one provider attempt exactly as sent and received.

        The event is built and written in a worker thread while the caller waits,
        so the reply is not changed meanwhile. Nothing here can raise into the
        call being recorded.
        """
        try:
            await asyncio.to_thread(self._write_model_call, **fields)
        except Exception:
            logger.warning("Could not save a chat-log event", exc_info=True)
            scope = fields.get("scope")
            if isinstance(scope, ChatLogRunScope):
                await asyncio.to_thread(self._note_write_failure, scope, "model call not saved")

    def _write_model_call(
        self,
        *,
        scope: ChatLogRunScope,
        role_id: str,
        task_id: str,
        call_kwargs: Dict[str, Any],
        started_at: str,
        ended_at: Optional[str] = None,
        response: Optional[Dict[str, Any]] = None,
        error: Optional[BaseException] = None,
        attempt: int = 0,
    ) -> None:
        reply = _jsonable(response) if isinstance(response, dict) else None
        metadata = reply.get("_moto_call_metadata") if isinstance(reply, dict) else None
        request = request_snapshot(call_kwargs)
        blobs: Dict[str, str] = {}
        for message in request.get("messages") or []:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str) and len(content) >= BLOB_MIN_CHARS:
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                blobs[f"{BLOBS_DIRNAME}/{digest}.txt"] = content
                message["content"] = {BLOB_KEY: digest, "chars": len(content)}
        event: Dict[str, Any] = {
            "id": f"call-{uuid.uuid4().hex}",
            "kind": "model_call",
            "started_at": started_at,
            "ended_at": ended_at or utc_now_iso(),
            "workflow_mode": scope.workflow_mode,
            "run_id": scope.run_id,
            "role_id": role_id,
            "task_id": task_id,
            "attempt": attempt,
            "request": request,
            "response": reply,
            "route": metadata if isinstance(metadata, dict) else None,
            "usage": reply.get("usage") if isinstance(reply, dict) else None,
            "error": _error_record(error),
        }
        self._write_event(scope, event, blobs)

    async def record_lean_check(self, **fields: Any) -> None:
        """Record one Lean check: the source Lean ran and its full answer."""
        try:
            await asyncio.to_thread(self._write_lean_check, **fields)
        except Exception:
            logger.warning("Could not save a chat-log Lean check", exc_info=True)
            scope = fields.get("scope")
            if isinstance(scope, ChatLogRunScope):
                await asyncio.to_thread(self._note_write_failure, scope, "Lean check not saved")

    def _write_lean_check(
        self,
        *,
        scope: ChatLogRunScope,
        check: str,
        source: str,
        started_at: str,
        ended_at: Optional[str] = None,
        result: Any = None,
        error: Optional[BaseException] = None,
        options: Optional[Dict[str, Any]] = None,
        source_note: Optional[str] = None,
    ) -> None:
        checked = getattr(result, "checked_source", None) or source
        source_hash = sha256_text(checked)
        source_rel = f"{ARTIFACTS_DIRNAME}/lean/{source_hash.split(':', 1)[1]}.lean"
        artifacts = {source_rel: checked}
        event = {
            "id": f"lean-{uuid.uuid4().hex}",
            "kind": "lean_check",
            "check": check,
            "started_at": started_at,
            "ended_at": ended_at or utc_now_iso(),
            "workflow_mode": scope.workflow_mode,
            "run_id": scope.run_id,
            "options": _jsonable(options or {}),
            "source_sha256": source_hash,
            "source_artifact": source_rel,
            "submitted_source": source if source != checked else None,
            "source_note": source_note,
            "result": _jsonable(result),
            "error": _error_record(error),
        }
        self._write_event(scope, event, artifacts)

    # --- reading ---------------------------------------------------------------------
    def list_runs(self) -> List[Dict[str, Any]]:
        root = self.root()
        runs: List[Dict[str, Any]] = []
        if not root.is_dir():
            return runs
        for mode_dir in sorted(root.iterdir()):
            if not mode_dir.is_dir() or mode_dir.name == "exports":
                continue
            for run_dir in sorted(mode_dir.iterdir()):
                events = run_dir / EVENTS_FILENAME
                if not events.is_file():
                    continue
                info: Dict[str, Any] = {}
                try:
                    info = json.loads((run_dir / RUN_FILENAME).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    info = {}
                model_calls = lean_checks = 0
                first = last = None
                try:
                    with events.open("r", encoding="utf-8", errors="replace") as handle:
                        for line in handle:
                            if '"kind": "model_call"' in line:
                                model_calls += 1
                            elif '"kind": "lean_check"' in line:
                                lean_checks += 1
                            match = re.search(r'"started_at": "([^"]+)"', line)
                            if match:
                                first = first or match.group(1)
                                last = match.group(1)
                except OSError:
                    continue
                size = _folder_size(run_dir)
                runs.append(
                    {
                        "workflow_mode": str(info.get("workflow_mode") or mode_dir.name),
                        "run_id": str(info.get("run_id") or run_dir.name),
                        "folder": f"{mode_dir.name}/{run_dir.name}",
                        "model_calls": model_calls,
                        "lean_checks": lean_checks,
                        "first_event_at": first,
                        "last_event_at": last,
                        "size_bytes": size,
                    }
                )
        runs.sort(key=lambda run: run.get("last_event_at") or "", reverse=True)
        return runs

    def resolve_run_folder(self, folder: str) -> Path:
        """Map a ``mode/run`` folder name from ``list_runs`` back to its directory."""
        parts = [part for part in str(folder or "").replace("\\", "/").split("/") if part]
        if len(parts) != 2 or any(part in {".", ".."} for part in parts):
            raise ValueError("Unknown chat-log run")
        candidate = (self.root() / parts[0] / parts[1]).resolve()
        root = self.root().resolve()
        if root not in candidate.parents or not (candidate / EVENTS_FILENAME).is_file():
            raise ValueError("Unknown chat-log run")
        return candidate


chat_log_recorder = ChatLogRecorder()


async def _scope_for_lean_check() -> Optional[ChatLogRunScope]:
    if not capture_enabled():
        return None
    scope = current_run_scope() or _LAST_CALL_SCOPE.get()
    if scope is not None:
        return scope
    try:
        from backend.shared.api_client_manager import api_client_manager

        return await api_client_manager.chat_log_scope_for_role("")
    except Exception:
        logger.debug("Could not resolve chat-log run for a Lean check", exc_info=True)
        return None


def recorded_lean_check(check: str, source_of):
    """Decorate a Lean client method so its check is saved when Save chat logs is on.

    ``source_of(client, arguments)`` returns ``(source, note)``: the Lean source
    the check runs (as the client prepares it) and an optional note on how it
    differs from the bytes Lean saw. A check that delegates to another decorated
    check (the LSP client falling back to a subprocess) is recorded once, by the
    outer call. Recording never changes the check's result or error.
    """

    def decorate(method):
        signature = inspect.signature(method)

        @functools.wraps(method)
        async def wrapper(self, *args, **kwargs):
            with lean_record_guard() as outermost:
                scope = None
                if outermost and capture_enabled():
                    try:
                        scope = await _scope_for_lean_check()
                    except Exception:
                        scope = None
                if scope is None:
                    return await method(self, *args, **kwargs)
                started_at = utc_now_iso()
                source, note, options = "", None, {}
                try:
                    bound = signature.bind(self, *args, **kwargs)
                    bound.apply_defaults()
                    arguments = dict(bound.arguments)
                    arguments.pop("self", None)
                    source, note = source_of(self, arguments)
                    options = {
                        key: value for key, value in arguments.items()
                        if key not in {"lean_code", "tactic_list", "theorem_header"}
                    }
                except Exception:
                    logger.debug("Could not describe a Lean check for the chat log", exc_info=True)
                try:
                    result = await method(self, *args, **kwargs)
                except BaseException as error:
                    await chat_log_recorder.record_lean_check(
                        scope=scope, check=check, source=str(source or ""), started_at=started_at,
                        ended_at=utc_now_iso(), error=error, options=options, source_note=note,
                    )
                    raise
                await chat_log_recorder.record_lean_check(
                    scope=scope, check=check, source=str(source or ""), started_at=started_at,
                    ended_at=utc_now_iso(), result=result, options=options, source_note=note,
                )
                return result

        return wrapper

    return decorate


def lean_code_argument(client, arguments):
    code = str(arguments.get("lean_code") or "")
    prepare = getattr(client, "_prepare_lean_code", None)
    return (prepare(code) if callable(prepare) else code), None


def axiom_audit_argument(client, arguments):
    source, _ = lean_code_argument(client, arguments)
    return source, (
        "Lean ran an audit copy of this source: `import Lean` first (unless the file starts with "
        "`module`/`prelude`) and Lean's axiom report command appended, with a one-time marker."
    )


def hypothesis_probe_argument(client, arguments):
    source, _ = lean_code_argument(client, arguments)
    return source, (
        "Lean ran a probe copy of this source: `import Lean` first (unless the file starts with "
        "`module`/`prelude`) and a command appended that tries to prove the hypotheses of "
        f"`{arguments.get('theorem_name') or ''}` contradictory, with a one-time marker."
    )


def tactic_script_argument(client, arguments):
    build = getattr(client, "_build_tactic_script", None)
    header = str(arguments.get("theorem_header") or "")
    tactics = list(arguments.get("tactic_list") or [])
    if callable(build):
        source, _ = build(header, tactics)
    else:
        source = header + "\n" + "\n".join(tactics)
    return source, (
        "The first tactic-script attempt. When Lean reports a step past the goal, MOTO retries a "
        "repaired script; a repaired success is saved as the checked source, a repaired failure is not."
    )
