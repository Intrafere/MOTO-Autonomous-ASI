"""Build a chat-log submission package from saved MOTO run records.

The package follows the ``conjectures-chat-log/v2`` layout (packaging guide
revision 2026-10-16): ``README.md``, ``events.jsonl``, ``episodes.jsonl``,
``sample.html``, ``artifact-index.json``, ``artifacts/``, ``manifest.json`` and
``validation.json``, in one top-level folder of one ZIP. Every saved record is
exported unchanged: nothing is summarized, trimmed or redacted. Records are
streamed to disk, so a large run never has to fit in memory. The finished ZIP
is reopened and checked, and the receipt is written beside it.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, IO, List, Optional, Set, Tuple

from backend.shared.chat_log_recorder import (
    ARTIFACTS_DIRNAME,
    EVENTS_FILENAME,
    RAW_REASONING_KEY,
    RUN_FILENAME,
    chat_log_recorder,
    safe_component,
    utc_now_iso,
)

PACKAGE_FORMAT = "conjectures-chat-log/v2"
GUIDE_REVISION = "2026-10-16"
# SHA-256 of the packaging guide text this exporter implements
# (https://conjectures.io/trajectory/agent-instructions.md, revision 2026-10-16).
GUIDE_SHA256 = "sha256:f7f027ce3bac06d19af68d36aded9ca0efbbb93e4b8a92e8b240cd338dd93fde"
PACKAGE_DIRNAME = "chat-log-package"
EXPORTS_DIRNAME = "exports"
MAX_ZIP_ENTRIES = 60_000
MAX_ZIP_BYTES = 10 * 1024 ** 3
READABLE_REASONING_FIELDS = ("reasoning", "reasoning_content", "thinking")
_HANDLED_MESSAGE_FIELDS = {"role", "content", "tool_calls", *READABLE_REASONING_FIELDS}
_REQUIRED_FILES = (
    "README.md", "events.jsonl", "episodes.jsonl", "sample.html",
    "artifact-index.json", "manifest.json", "validation.json",
)
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_CREDENTIAL = re.compile(r"(sk-or-v1-[A-Za-z0-9]{8}|sk-ant-[A-Za-z0-9_-]{8}|Bearer\s+[A-Za-z0-9._-]{20,}|AKIA[0-9A-Z]{16})")


class ChatLogExportError(ValueError):
    """The export request cannot be built (unknown run, bad hash, no records)."""


@dataclass
class ExportRequest:
    run_folders: List[str]
    task_id: str
    task_bundle_sha256: str
    final_proof_sha256: Optional[str] = None
    final_proof_text: Optional[str] = None
    final_proof_filename: str = "Solution.lean"
    submission_id: Optional[str] = None


@dataclass
class _Build:
    events_handle: IO[str]
    final_proof: Optional[str] = None
    event_count: int = 0
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    artifact_files: Dict[str, Path] = field(default_factory=dict)
    artifact_by_hash: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    reasoning: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    gaps: List[str] = field(default_factory=list)
    blocking_gaps: int = 0
    counts_by_type: Dict[str, int] = field(default_factory=dict)
    repeated_context: int = 0
    mirrors: int = 0
    producing: List[str] = field(default_factory=list)
    lean_failed: List[Dict[str, Any]] = field(default_factory=list)
    lean_passed: Optional[Dict[str, Any]] = None
    producing_sample: Optional[Dict[str, Any]] = None
    tool_calls: Dict[str, Set[str]] = field(default_factory=dict)
    tool_results: Dict[str, Set[str]] = field(default_factory=dict)
    flagged: List[str] = field(default_factory=list)

    def gap(self, message: str, *, blocking: bool) -> None:
        self.gaps.append(message)
        if blocking:
            self.blocking_gaps += 1


FINAL_ARTIFACT_ID = "art-final"


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _normalize_sha(value: Optional[str], label: str) -> Optional[str]:
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip().lower()
    if not text.startswith("sha256:"):
        text = "sha256:" + text
    if not _SHA256.match(text):
        raise ChatLogExportError(f"{label} must be a SHA-256 digest")
    return text


def _map_role(role: str) -> Tuple[str, Optional[str]]:
    normalized = str(role or "").lower()
    if normalized in {"user", "assistant", "tool", "system"}:
        return normalized, None
    return "system", role or None


def _readable(text: Any) -> bool:
    return isinstance(text, str) and bool(text.strip())


def _emit(build: _Build, **fields: Any) -> Dict[str, Any]:
    event = {
        "id": f"ev-{build.event_count + 1:07d}",
        "source": None, "thread_id": None, "agent_id": None, "parent_agent_id": None,
        "turn_id": None, "tool_call_id": None, "role": "system", "type": "message",
        "timestamp": None, "content": None, "tool_arguments": None, "tool_result": None,
        "status": None, "artifact_ids": [], "fidelity": "verbatim",
    }
    event.update(fields)
    if (
        build.final_proof
        and event["role"] == "assistant"
        and event.get("canonicality") == "source_event"
        and event["type"] == "message"
        and event["timestamp"]
        and isinstance(event["content"], str)
        and build.final_proof in event["content"]
    ):
        event["artifact_ids"] = list(event["artifact_ids"]) + [FINAL_ARTIFACT_ID]
        build.producing.append(event["id"])
        if build.producing_sample is None:
            build.producing_sample = {"id": event["id"], "role": "assistant",
                                      "timestamp": event["timestamp"], "text": event["content"]}
    line = json.dumps(event, ensure_ascii=False)
    if _CREDENTIAL.search(line):
        build.flagged.append(event["id"])
    build.events_handle.write(line + "\n")
    build.event_count += 1
    build.counts_by_type[event["type"]] = build.counts_by_type.get(event["type"], 0) + 1
    return event


def _reasoning_audit(build: _Build, source_id: str) -> Dict[str, Any]:
    return build.reasoning.setdefault(source_id, {
        "source_id": source_id,
        "readable_text_blocks_found": 0,
        "readable_text_blocks_exported": 0,
        "readable_summary_blocks_found": 0,
        "readable_summary_blocks_exported": 0,
        "omitted": 0,
        "encrypted_or_withheld_blocks": 0,
        "display_mirrors": 0,
        "unknown_availability_records": 0,
    })


def _raw_reasoning_events(build, audit, location, raw_items, ended, common) -> List[str]:
    ids: List[str] = []
    for raw_index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        src = f"{location}#response.{RAW_REASONING_KEY}[{raw_index}]"
        texts = item.get("text")
        texts = [texts] if isinstance(texts, str) or texts is None else list(texts)
        summaries = item.get("summary")
        summaries = [summaries] if isinstance(summaries, str) else list(summaries or [])
        readable_texts = [t for t in texts if _readable(t)]
        readable_summaries = [s for s in summaries if _readable(s)]
        for text in readable_texts:
            audit["readable_text_blocks_found"] += 1
            ids.append(_emit(build, source=src, role="assistant", type="reasoning", timestamp=ended,
                             content=text, canonicality="source_event", **common)["id"])
            audit["readable_text_blocks_exported"] += 1
        for text in readable_summaries:
            audit["readable_summary_blocks_found"] += 1
            ids.append(_emit(build, source=src, role="assistant", type="summary", timestamp=ended,
                             content=text, canonicality="source_event", reasoning_kind="readable_summary",
                             **common)["id"])
            audit["readable_summary_blocks_exported"] += 1
        if not readable_texts and not readable_summaries:
            audit["encrypted_or_withheld_blocks"] += 1
            _emit(build, source=src, role="assistant", type="reasoning", timestamp=ended, content=None,
                  fidelity="redacted", canonicality="source_event",
                  redaction_reason=(
                      "source limitation: the provider returned this reasoning block encrypted or without "
                      "readable text (type " + str(item.get("type")) + ")"
                  ),
                  **common)
    return ids


def _add_model_call(build: _Build, source_id: str, line_no: int, record: Dict[str, Any], seen: Dict[str, str]) -> None:
    thread = str(record.get("role_id") or "unknown-role")
    turn = str(record.get("id") or f"{source_id}:{line_no}")
    location = f"{source_id}:{EVENTS_FILENAME}:{line_no}"
    started = record.get("started_at")
    ended = record.get("ended_at") or started
    request = record.get("request") if isinstance(record.get("request"), dict) else {}
    common = {"thread_id": thread, "agent_id": thread, "turn_id": turn}

    settings = {key: value for key, value in request.items() if key not in {"messages", "tools"}}
    _emit(build, source=f"{location}#request", role="system", type="request_settings", timestamp=started,
          content=json.dumps(settings, ensure_ascii=False), canonicality="runtime_metadata",
          original_task_id=record.get("task_id"), attempt=record.get("attempt"), **common)
    if request.get("tools") is not None:
        _emit(build, source=f"{location}#request.tools", role="system", type="tool_definitions",
              timestamp=started, content=json.dumps(request.get("tools"), ensure_ascii=False),
              canonicality="runtime_metadata", **common)
    for index, message in enumerate(request.get("messages") or []):
        if not isinstance(message, dict):
            continue
        role, original_role = _map_role(str(message.get("role") or ""))
        content = message.get("content")
        digest = hashlib.sha256(json.dumps([thread, role, content], ensure_ascii=False, sort_keys=True,
                                           default=str).encode("utf-8")).hexdigest()
        extra: Dict[str, Any] = {"canonicality": "request_context"}
        if original_role:
            extra["original_role"] = original_role
        if digest in seen:
            extra["duplicate_of"] = seen[digest]
            extra["canonicality"] = "repeated_request_context"
            build.repeated_context += 1
        if role == "tool" and message.get("tool_call_id"):
            build.tool_results.setdefault(thread, set()).add(str(message.get("tool_call_id")))
        event = _emit(build, source=f"{location}#request.messages[{index}]", role=role,
                      type="tool_result" if role == "tool" else "message", timestamp=started,
                      content=content if role != "tool" else None,
                      tool_result=content if role == "tool" else None,
                      tool_call_id=message.get("tool_call_id"), tool_arguments=message.get("tool_calls"),
                      **extra, **common)
        seen.setdefault(digest, event["id"])

    audit = _reasoning_audit(build, source_id)
    response = record.get("response")
    error = record.get("error")
    if isinstance(response, dict):
        route = record.get("route") if isinstance(record.get("route"), dict) else {}
        model = str(response.get("model") or route.get("effective_model") or "")
        stats = build.models.setdefault(f"{route.get('effective_provider') or ''}::{model}", {
            "provider": route.get("effective_provider"), "model": model, "calls": 0,
            "input_tokens": 0, "output_tokens": 0, "calls_without_usage": 0,
        })
        stats["calls"] += 1
        usage = response.get("usage")
        if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
            stats["input_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["output_tokens"] += int(usage.get("completion_tokens") or 0)
        else:
            stats["calls_without_usage"] += 1

        raw_items = response.get(RAW_REASONING_KEY)
        raw_ids = _raw_reasoning_events(build, audit, location, raw_items, ended, common) if isinstance(raw_items, list) else []
        for choice_index, choice in enumerate(response.get("choices") or []):
            choice = choice if isinstance(choice, dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            base = f"{location}#response.choices[{choice_index}].message"
            for field_name in READABLE_REASONING_FIELDS:
                text = message.get(field_name)
                if not _readable(text):
                    continue
                if raw_ids:
                    # The same reasoning, joined into one string by the stream reader.
                    audit["display_mirrors"] += 1
                    build.mirrors += 1
                    _emit(build, source=f"{base}.{field_name}", role="assistant", type="reasoning",
                          timestamp=ended, content=text, canonicality="display_mirror",
                          duplicate_of=raw_ids[0], **common)
                    continue
                audit["readable_text_blocks_found"] += 1
                _emit(build, source=f"{base}.{field_name}", role="assistant", type="reasoning",
                      timestamp=ended, content=text, canonicality="source_event", **common)
                audit["readable_text_blocks_exported"] += 1
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                if call.get("id"):
                    build.tool_calls.setdefault(thread, set()).add(str(call.get("id")))
                _emit(build, source=f"{base}.tool_calls", role="assistant", type="tool_call", timestamp=ended,
                      tool_call_id=call.get("id"), content=function.get("name"),
                      tool_arguments=function.get("arguments"), canonicality="source_event", **common)
            for field_name, value in message.items():
                if field_name in _HANDLED_MESSAGE_FIELDS or value in (None, "", [], {}):
                    continue
                _emit(build, source=f"{base}.{field_name}", role="assistant", type="message", timestamp=ended,
                      content=value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
                      canonicality="source_event", message_field=field_name, **common)
            _emit(build, source=f"{base}.content", role="assistant", type="message", timestamp=ended,
                  content=message.get("content"), status=choice.get("finish_reason"),
                  canonicality="source_event", model=model,
                  usage=usage if choice_index == 0 else None, **common)
    elif error:
        _emit(build, source=f"{location}#error", role="system", type="error", timestamp=ended,
              content=json.dumps(error, ensure_ascii=False), status="failed", canonicality="source_event",
              **common)
    else:
        audit["unknown_availability_records"] += 1
        build.gap(f"{location}: a model call with neither a reply nor an error", blocking=True)


def _add_lean_check(build: _Build, source_id: str, run_dir: Path, line_no: int, record: Dict[str, Any]) -> None:
    location = f"{source_id}:{EVENTS_FILENAME}:{line_no}"
    artifact_ids: List[str] = []
    rel = str(record.get("source_artifact") or "")
    if rel:
        normalized = rel.replace("\\", "/")
        path = (run_dir / normalized).resolve()
        if not normalized.startswith(f"{ARTIFACTS_DIRNAME}/lean/") or run_dir not in path.parents:
            build.gap(f"{location}: Lean source artifact path rejected", blocking=True)
        elif not path.is_file():
            build.gap(f"{location}: Lean source artifact {normalized} is missing", blocking=True)
        else:
            digest = _sha256_file(path)
            artifact = build.artifact_by_hash.get(digest)
            if artifact is None:
                package_path = f"artifacts/lean/{digest.split(':', 1)[1]}.lean"
                artifact = {"id": f"art-{len(build.artifacts) + 1:05d}", "path": package_path, "kind": "code",
                            "sha256": digest, "included": True, "event_ids": []}
                build.artifacts.append(artifact)
                build.artifact_by_hash[digest] = artifact
                build.artifact_files[package_path] = path
            artifact_ids.append(artifact["id"])
            if build.final_proof and build.final_proof in path.read_text(encoding="utf-8", errors="replace"):
                artifact.setdefault("contains_final_proof", True)
    result = record.get("result")
    success = isinstance(result, dict) and result.get("success") is True
    tool_result = json.dumps(result if result is not None else record.get("error"), ensure_ascii=False)
    event = _emit(
        build, source=location, role="tool", type="tool_result" if record.get("error") is None else "error",
        thread_id="lean4", agent_id="lean4", tool_call_id=record.get("id"),
        timestamp=record.get("ended_at") or record.get("started_at"), content=record.get("check"),
        tool_arguments=json.dumps({"options": record.get("options"), "source_sha256": record.get("source_sha256"),
                                   "submitted_source": record.get("submitted_source"),
                                   "source_note": record.get("source_note")}, ensure_ascii=False),
        tool_result=tool_result, status="passed" if success else "failed", artifact_ids=artifact_ids,
        canonicality="source_event", lean_check_started_at=record.get("started_at"),
    )
    for artifact in build.artifacts:
        if artifact["id"] in artifact_ids:
            artifact["event_ids"].append(event["id"])
    summary = {"id": event["id"], "role": "tool", "timestamp": event["timestamp"],
               "artifact_ids": artifact_ids, "text": tool_result}
    if success:
        build.lean_passed = summary
    else:
        build.lean_failed = (build.lean_failed + [summary])[-3:]


def _read_runs(request: ExportRequest, build: _Build) -> None:
    for folder in request.run_folders:
        try:
            run_dir = chat_log_recorder.resolve_run_folder(folder)
        except ValueError as exc:
            raise ChatLogExportError(f"Unknown chat-log run: {folder}") from exc
        events_path = run_dir / EVENTS_FILENAME
        source_id = f"src-{len(build.sources) + 1:03d}"
        info: Dict[str, Any] = {}
        try:
            info = json.loads((run_dir / RUN_FILENAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            build.gap(f"{source_id}: run.json unreadable", blocking=False)
        first = last = None
        seen: Dict[str, str] = {}
        records = 0
        with events_path.open("rb") as handle:
            for line_no, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    build.gap(f"{source_id}:{EVENTS_FILENAME}:{line_no}: unreadable record not exported "
                              "(for example a write cut short)", blocking=True)
                    _reasoning_audit(build, source_id)["unknown_availability_records"] += 1
                    continue
                if not isinstance(record, dict):
                    build.gap(f"{source_id}:{EVENTS_FILENAME}:{line_no}: record is not an object", blocking=True)
                    continue
                records += 1
                first = first or record.get("started_at")
                last = record.get("ended_at") or record.get("started_at") or last
                if record.get("kind") == "model_call":
                    _add_model_call(build, source_id, line_no, record, seen)
                elif record.get("kind") == "lean_check":
                    _add_lean_check(build, source_id, run_dir, line_no, record)
        build.sources.append({
            "source_id": source_id,
            "description": "MOTO saved chat log (moto-chat-log/v1)",
            "folder": folder,
            "workflow_mode": info.get("workflow_mode"),
            "run_id": info.get("run_id"),
            "parent_id": None,
            "original_file_sha256": _sha256_file(events_path),
            "records": records,
            "available_from": first,
            "available_until": last,
            "last_complete_record": last,
        })
    if not build.event_count:
        raise ChatLogExportError("The selected runs have no saved records")


def _final_proof_filename(name: str) -> str:
    cleaned = safe_component(name, "Solution.lean")
    if not cleaned.endswith(".lean"):
        raise ChatLogExportError("The final proof file name must end in .lean")
    return cleaned


def _episodes(build: _Build) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    episodes: List[Dict[str, Any]] = []
    shown: Dict[str, Dict[str, Any]] = {}
    for item in build.lean_failed:
        episodes.append({"title": "Lean check failed",
                         "summary": "Retrospective description (written by the exporter): a Lean check rejected "
                                    "this source; the event's tool_result holds Lean's full output.",
                         "event_ids": [item["id"]], "artifact_ids": item["artifact_ids"]})
        shown[item["id"]] = item
    if build.lean_passed:
        item = build.lean_passed
        episodes.append({"title": "Lean check passed",
                         "summary": "Retrospective description (written by the exporter): the last saved Lean "
                                    "check that passed.",
                         "event_ids": [item["id"]], "artifact_ids": item["artifact_ids"]})
        shown[item["id"]] = item
    if build.producing_sample:
        item = build.producing_sample
        episodes.append({"title": "Final proof produced",
                         "summary": "Retrospective description (written by the exporter): the first model reply "
                                    "whose text contains the exact final proof.",
                         "event_ids": [item["id"]], "artifact_ids": [FINAL_ARTIFACT_ID]})
        shown[item["id"]] = item
    return episodes[:5], shown


def _sample_html(episodes: List[Dict[str, Any]], shown: Dict[str, Dict[str, Any]], title: str) -> str:
    parts = ["<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>", html.escape(title),
             "</title><style>body{font-family:sans-serif;max-width:60em;margin:2em auto}"
             "pre{white-space:pre-wrap;background:#f4f4f4;padding:1em}</style></head><body><h1>",
             html.escape(title), "</h1>"]
    if not episodes:
        parts.append("<p>No episodes were selected.</p>")
    for episode in episodes:
        parts += ["<h2>", html.escape(episode["title"]), "</h2><p>", html.escape(episode["summary"]), "</p>"]
        for event_id in episode["event_ids"]:
            item = shown.get(event_id) or {}
            parts += ["<h3>", html.escape(f"{event_id} ({item.get('role')}, {item.get('timestamp')})"),
                      "</h3><pre>", html.escape(str(item.get("text") or "")), "</pre>"]
    parts.append("</body></html>")
    return "".join(parts)


def _check(name: str, passed: Optional[bool], evidence: Any) -> Dict[str, Any]:
    result = "not checked" if passed is None else ("passed" if passed else "failed")
    return {"name": name, "result": result, "evidence": evidence}


def _package_checks(package: Dict[str, Path], final_sha: Optional[str], include_validation: bool) -> List[Dict[str, Any]]:
    """Structural, hash and linkage checks over the exact files that go into the package."""
    checks: List[Dict[str, Any]] = []
    required = [name for name in _REQUIRED_FILES if include_validation or name != "validation.json"]
    missing = [name for name in required if name not in package]
    checks.append(_check("required_files", not missing, {"missing": missing}))
    unsafe = [name for name in package if name.startswith("/") or ".." in name.split("/") or "\\" in name]
    checks.append(_check("safe_paths", not unsafe, unsafe))
    checks.append(_check("entry_count", len(package) <= MAX_ZIP_ENTRIES, len(package)))
    checks.append(_check("unpacked_size_bytes", True, sum(path.stat().st_size for path in package.values())))
    ids: Set[str] = set()
    duplicates = 0
    parse_errors = 0
    referenced: Set[str] = set()
    for line in package["events.jsonl"].open("r", encoding="utf-8"):
        try:
            event = json.loads(line)
        except ValueError:
            parse_errors += 1
            continue
        duplicates += event["id"] in ids
        ids.add(event["id"])
        referenced.update(event.get("artifact_ids") or [])
    checks.append(_check("events_parse_and_unique_ids", not duplicates and not parse_errors,
                         {"events": len(ids), "duplicate_ids": duplicates, "parse_errors": parse_errors}))
    for name in ("episodes.jsonl",):
        bad = 0
        for line in package[name].open("r", encoding="utf-8"):
            try:
                episode = json.loads(line)
                bad += any(event_id not in ids for event_id in episode.get("event_ids", []))
            except ValueError:
                bad += 1
        checks.append(_check("episodes_parse_and_references", not bad, {"bad_episodes": bad}))
    index = json.loads(package["artifact-index.json"].read_text(encoding="utf-8"))
    index_ids = {artifact["id"] for artifact in index}
    bad_hashes = [a["id"] for a in index if a.get("included")
                  and (a["path"] not in package or _sha256_file(package[a["path"]]) != a["sha256"])]
    checks.append(_check("artifact_hashes", not bad_hashes, bad_hashes))
    bad_refs = sorted({e for a in index for e in a.get("event_ids", []) if e not in ids}
                      | {a for a in referenced if a not in index_ids})
    checks.append(_check("artifact_event_references", not bad_refs, bad_refs[:50]))
    finals = [a for a in index if a.get("kind") == "final_proof"]
    if final_sha:
        ok = len(finals) == 1 and finals[0]["sha256"] == final_sha and bool(finals[0].get("event_ids"))
        checks.append(_check("final_proof_artifact", ok, [a["id"] for a in finals]))
    else:
        checks.append(_check("final_proof_artifact", None, "final_proof_sha256 was not supplied"))
    manifest = json.loads(package["manifest.json"].read_text(encoding="utf-8"))
    fields_ok = all(manifest.get(key) for key in ("task_id", "task_bundle_sha256", "final_proof_sha256"))
    checks.append(_check("manifest_required_fields", fields_ok and manifest.get("format") == PACKAGE_FORMAT,
                         {key: bool(manifest.get(key)) for key in ("task_id", "task_bundle_sha256",
                                                                     "final_proof_sha256")}))
    return checks


def build_export(request: ExportRequest) -> Dict[str, Any]:
    """Write the package ZIP under ``<data root>/chat_logs/exports`` and return its details."""
    if not request.run_folders:
        raise ChatLogExportError("Select at least one saved run")
    if not str(request.task_id or "").strip():
        raise ChatLogExportError("task_id is required")
    bundle_sha = _normalize_sha(request.task_bundle_sha256, "task_bundle_sha256")
    if bundle_sha is None:
        raise ChatLogExportError("task_bundle_sha256 is required")
    final_sha = _normalize_sha(request.final_proof_sha256, "final_proof_sha256")
    final_bytes = request.final_proof_text.encode("utf-8") if request.final_proof_text is not None else None
    if final_bytes is not None and final_sha and _sha256_bytes(final_bytes) != final_sha:
        raise ChatLogExportError(
            "The supplied final proof does not match final_proof_sha256 (its hash is "
            + _sha256_bytes(final_bytes) + ")"
        )
    final_name = _final_proof_filename(request.final_proof_filename) if final_bytes is not None else None

    exports_dir = chat_log_recorder.root() / EXPORTS_DIRNAME
    exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{safe_component(request.task_id, 'task')}_{stamp}_{uuid.uuid4().hex[:8]}"
    work = exports_dir / f".{name}.build"
    work.mkdir()
    try:
        return _build(request, exports_dir, work, name, bundle_sha, final_sha, final_bytes, final_name)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _build(request, exports_dir, work, name, bundle_sha, final_sha, final_bytes, final_name) -> Dict[str, Any]:
    exported_at = utc_now_iso()
    events_path = work / "events.jsonl"
    with events_path.open("w", encoding="utf-8", newline="\n") as handle:
        build = _Build(events_handle=handle,
                       final_proof=(final_bytes.decode("utf-8").rstrip("\n") or None) if final_bytes else None)
        _read_runs(request, build)

    package: Dict[str, Path] = {"events.jsonl": events_path}
    for package_path, path in build.artifact_files.items():
        package[package_path] = path
    final_check = _check("final_proof_linkage", None, "No final proof text was supplied.")
    if final_bytes is not None:
        final_path = work / "final_proof.lean"
        final_path.write_bytes(final_bytes)
        package_path = f"artifacts/final/{final_name}"
        package[package_path] = final_path
        build.artifacts.append({"id": FINAL_ARTIFACT_ID, "path": package_path, "kind": "final_proof",
                                "sha256": _sha256_bytes(final_bytes), "included": True,
                                "event_ids": list(build.producing)})
        lean_with_proof = [a["id"] for a in build.artifacts if a.get("contains_final_proof")]
        final_check = _check(
            "final_proof_linkage", bool(build.producing),
            {"producing_events": build.producing[:20], "lean_artifacts_containing_proof": lean_with_proof,
             "rule": "a timestamped model reply (not replayed request context) contains the exact final proof text"},
        )
        if not build.producing:
            build.gap("no saved model reply contains the exact final proof text", blocking=True)
    else:
        build.gap("final proof not supplied to the exporter", blocking=True)

    episodes, shown = _episodes(build)
    reasoning_capture = list(build.reasoning.values())
    omitted = sum(item["omitted"] for item in reasoning_capture)
    unknown = sum(item["unknown_availability_records"] for item in reasoning_capture)
    tool_unmatched = {thread: sorted(calls - build.tool_results.get(thread, set()))
                      for thread, calls in build.tool_calls.items()
                      if calls - build.tool_results.get(thread, set())}
    outcome = "unknown"
    if final_check["result"] == "passed":
        outcome = "solved (a model reply contains the final proof; the service verdict is not known)"

    manifest = {
        "format": PACKAGE_FORMAT,
        "task_id": str(request.task_id).strip(),
        "task_bundle_sha256": bundle_sha,
        "final_proof_sha256": final_sha,
        "submission_id": request.submission_id or None,
        "exported_at": exported_at,
        "exporter": "MOTO Autonomous ASI chat-log export",
        "packaging_guide": {"revision": GUIDE_REVISION, "sha256": GUIDE_SHA256},
        "sources": build.sources,
        "counts": {
            "events": build.event_count,
            "events_by_type": build.counts_by_type,
            "repeated_request_context_events": build.repeated_context,
            "display_mirror_events": build.mirrors,
            "artifacts_indexed": len(build.artifacts),
            "artifacts_included": sum(1 for a in build.artifacts if a["included"]),
            "count_definitions": (
                "events_by_type counts every exported event. Repeated request context events repeat a message "
                "already sent earlier in the same thread; display mirrors repeat reasoning already exported from "
                "the provider's structured reasoning. Neither is a separate research step."
            ),
        },
        "models": list(build.models.values()),
        "usage_rule": ("Per-call usage as each provider reported it, summed once per saved call; input includes "
                       "repeated context and cached input."),
        "missing_evidence": build.gaps,
        "reasoning_capture": reasoning_capture,
        "tool_calls_without_results": tool_unmatched,
        "outcome": outcome,
        "blockers": ([f"possible credential in events: {', '.join(build.flagged[:20])}"] if build.flagged else []),
    }
    readme = "\n".join([
        f"# Chat-log package for {manifest['task_id']}", "",
        "Exported by MOTO Autonomous ASI from its saved per-run chat logs.", "",
        f"- Outcome: {outcome}",
        f"- Events: {build.event_count}; artifacts: {len(build.artifacts)}",
        f"- Sources: {', '.join(s['folder'] for s in build.sources)}", "",
        "## Contents", "",
        "`events.jsonl` holds every saved model request, reply, readable reasoning, tool call and Lean check in "
        "source order. `artifacts/lean/` holds every Lean source checked; `artifacts/final/` holds the final proof.",
        "", "## Key episodes", "",
        *(f"- {episode['title']}: {', '.join(episode['event_ids'])}" for episode in episodes),
        "", "## Evidence limits", "",
        *(f"- {gap}" for gap in build.gaps or ["None recorded by the exporter."]),
        "- Reasoning a provider kept encrypted or withheld is recorded only as present.",
        "- Model calls made while Save chat logs was off were not recorded.",
        "",
    ])

    def put(file_name: str, text: str) -> None:
        path = work / file_name
        path.write_text(text, encoding="utf-8", newline="\n")
        package[file_name] = path

    put("episodes.jsonl", "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes))
    put("sample.html", _sample_html(episodes, shown, f"Chat-log sample for {manifest['task_id']}"))
    put("artifact-index.json", json.dumps(
        [{k: v for k, v in a.items() if k != "contains_final_proof"} for a in build.artifacts],
        indent=2, ensure_ascii=False))
    put("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    put("README.md", readme)

    content_checks = [
        final_check,
        _check("reasoning_omissions", omitted == 0, {"omitted": omitted}),
        _check("reasoning_availability_known", unknown == 0, {"unknown_availability_records": unknown}),
        _check("tool_call_result_matching", not tool_unmatched,
               {"threads_with_unmatched_calls": len(tool_unmatched),
                "note": "a call's result appears in the next request of the same thread; a call made last before "
                        "the run stopped has none"}),
        _check("credential_scan", not build.flagged, {"flagged_event_ids": build.flagged[:50]}),
        _check("recorded_gaps", build.blocking_gaps == 0, {"blocking": build.blocking_gaps}),
    ]
    put("validation.json", json.dumps({"checks": content_checks + _package_checks(package, final_sha, False),
                                       "scope": "the exact files packaged, checked before zipping; post-build "
                                                "checks on the ZIP bytes are in the receipt beside the ZIP"},
                                      indent=2, ensure_ascii=False))

    zip_path = exports_dir / f"{name}.zip"
    with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for file_name in sorted(package):
            archive.write(package[file_name], f"{PACKAGE_DIRNAME}/{file_name}")
    zip_sha = _sha256_file(zip_path)
    size = zip_path.stat().st_size
    post_checks = _verify_zip(zip_path, final_sha) + [_check("zip_size", size <= MAX_ZIP_BYTES,
                                                             {"size_bytes": size, "limit": MAX_ZIP_BYTES})]
    checks = content_checks + post_checks
    ready = (all(check["result"] == "passed" for check in checks)
             and final_sha is not None and not build.flagged)
    receipt = {"zip": zip_path.name, "sha256": zip_sha, "size_bytes": size, "checked_at": utc_now_iso(),
               "ready_for_submission": ready, "checks": checks}
    (exports_dir / f"{name}.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return {
        "file_name": zip_path.name,
        "sha256": zip_sha,
        "size_bytes": size,
        "events": build.event_count,
        "artifacts": len(build.artifacts),
        "ready_for_submission": ready,
        "missing_evidence": build.gaps,
        "checks": checks,
    }


def _verify_zip(zip_path: Path, final_sha: Optional[str]) -> List[Dict[str, Any]]:
    """Reopen the finished ZIP and repeat the structural, hash and linkage checks on its bytes."""
    prefix = PACKAGE_DIRNAME + "/"
    checks: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        checks.append(_check("zip_single_top_folder", all(n.startswith(prefix) for n in names), len(names)))
        checks.append(_check("zip_single_manifest", names.count(prefix + "manifest.json") == 1
                             and sum(n.rsplit("/", 1)[-1] == "manifest.json" and n.count("/") <= 1 for n in names) == 1,
                             [n for n in names if n.endswith("/manifest.json")]))
        checks.append(_check("zip_entry_count", len(names) <= MAX_ZIP_ENTRIES, len(names)))
        unsafe = [n for n in names if ".." in n.split("/") or n.startswith("/") or "\\" in n]
        checks.append(_check("zip_safe_paths", not unsafe, unsafe))
        missing = [f for f in _REQUIRED_FILES if prefix + f not in names]
        checks.append(_check("zip_required_files", not missing, {"missing": missing}))
        ids: Set[str] = set()
        with archive.open(prefix + "events.jsonl") as handle:
            for raw in handle:
                ids.add(json.loads(raw)["id"])
        index = json.loads(archive.read(prefix + "artifact-index.json"))
        bad = []
        for artifact in index:
            entry = prefix + artifact["path"]
            if artifact.get("included"):
                digest = hashlib.sha256()
                try:
                    with archive.open(entry) as handle:
                        for chunk in iter(lambda: handle.read(1 << 20), b""):
                            digest.update(chunk)
                except KeyError:
                    bad.append(artifact["id"])
                    continue
                if "sha256:" + digest.hexdigest() != artifact["sha256"]:
                    bad.append(artifact["id"])
        checks.append(_check("zip_artifact_hashes", not bad, bad))
        refs = [e for a in index for e in a.get("event_ids", []) if e not in ids]
        checks.append(_check("zip_artifact_event_references", not refs, refs[:50]))
        finals = [a for a in index if a.get("kind") == "final_proof"]
        if final_sha:
            checks.append(_check("zip_final_proof", len(finals) == 1 and finals[0]["sha256"] == final_sha
                                 and bool(finals[0].get("event_ids")), [a["id"] for a in finals]))
        else:
            checks.append(_check("zip_final_proof", None, "final_proof_sha256 was not supplied"))
    return checks


def export_path(file_name: str) -> Path:
    """Resolve a previously built export by its file name."""
    exports_dir = (chat_log_recorder.root() / EXPORTS_DIRNAME).resolve()
    # Pick the matching entry from the folder's own listing: the returned path is built
    # from a name MOTO wrote, never from the request, so it cannot leave the folder.
    if exports_dir.is_dir():
        for entry in exports_dir.iterdir():
            if entry.name == file_name and entry.suffix == ".zip" and entry.is_file():
                return entry
    raise ChatLogExportError("Unknown export")
