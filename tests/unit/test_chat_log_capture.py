"""Save chat logs: per-run capture of model calls and Lean checks, and package export."""
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from backend.shared import chat_log_recorder as chat_logs
from backend.shared.api_client_manager import APIClientManager
from backend.shared.chat_completion_stream import ChatCompletionStreamAccumulator
from backend.shared.chat_log_export import ChatLogExportError, ExportRequest, build_export, export_path
from backend.shared.config import system_config

PROOF = "theorem t : 1 + 1 = 2 := by norm_num\n"


@pytest.fixture
def capture_root(monkeypatch, tmp_path):
    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "chat_log_capture_enabled", True)
    return tmp_path


def _events(root: Path):
    files = list((root / chat_logs.CHAT_LOG_DIRNAME).rglob(chat_logs.EVENTS_FILENAME))
    assert len(files) == 1
    return files[0].parent, [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]


def _manager(monkeypatch, response):
    manager = APIClientManager.__new__(APIClientManager)

    async def routed(*, task_id, role_id, **kwargs):
        return response

    async def no_consume(*args, **kwargs):
        return None

    monkeypatch.setattr(manager, "_generate_completion_once_routed", routed, raising=False)
    monkeypatch.setattr(manager, "_determine_boost_mode", lambda task_id: None, raising=False)
    monkeypatch.setattr(manager, "_remembered_auto_effort_steps", lambda role_id: {}, raising=False)
    monkeypatch.setattr(manager, "_consume_boost_next_for_reply", no_consume, raising=False)
    return manager


@pytest.mark.asyncio
async def test_model_call_saved_verbatim_with_reasoning(capture_root, monkeypatch):
    response = {
        "choices": [{"message": {"role": "assistant", "content": PROOF, "reasoning_content": "think"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        chat_logs.RAW_REASONING_KEY: [{"type": "thinking", "text": "claude thought"}],
    }
    manager = _manager(monkeypatch, response)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "prove it"}]
    with chat_logs.chat_log_run_scope("autonomous", "session-1"):
        returned = await manager._complete_with_auto_effort_step_down(
            task_id="t1", role_id="autonomous_proof_form", call_kwargs={"messages": messages, "max_tokens": 99},
        )
    # Callers never see the side-channel reasoning key.
    assert chat_logs.RAW_REASONING_KEY not in returned
    run_dir, events = _events(capture_root)
    assert run_dir.name == "session-1" and run_dir.parent.name == "autonomous"
    (event,) = events
    assert event["request"]["messages"] == messages
    assert event["request"]["max_tokens"] == 99
    assert event["response"]["choices"][0]["message"]["reasoning_content"] == "think"
    assert event["response"][chat_logs.RAW_REASONING_KEY][0]["text"] == "claude thought"


@pytest.mark.asyncio
async def test_nothing_saved_when_off_or_hosted(capture_root, monkeypatch):
    response = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}
    manager = _manager(monkeypatch, response)
    for generic, enabled in ((False, False), (True, True)):
        monkeypatch.setattr(system_config, "generic_mode", generic)
        monkeypatch.setattr(system_config, "chat_log_capture_enabled", enabled)
        await manager._complete_with_auto_effort_step_down(
            task_id="t", role_id="r", call_kwargs={"messages": []})
    assert not (capture_root / chat_logs.CHAT_LOG_DIRNAME).exists()


@pytest.mark.asyncio
async def test_failed_call_is_saved_and_reraised(capture_root, monkeypatch):
    manager = _manager(monkeypatch, None)

    async def boom(**kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(manager, "_generate_completion_once_routed", boom, raising=False)
    with chat_logs.chat_log_run_scope("leanoj", "s"), pytest.raises(RuntimeError):
        await manager._complete_with_auto_effort_step_down(task_id="t", role_id="r", call_kwargs={"messages": []})
    _, events = _events(capture_root)
    assert events[0]["error"] == {"type": "RuntimeError", "message": "provider down"}


class _Result:
    def __init__(self, success, checked_source):
        self.success = success
        self.checked_source = checked_source
        self.error_output = "" if success else "error: bad"


class _Client:
    @chat_logs.recorded_lean_check("check_proof", chat_logs.lean_code_argument)
    async def check_proof(self, lean_code, timeout=600, *, allow_placeholders=False):
        return await self.inner(lean_code)

    @chat_logs.recorded_lean_check("check_proof", chat_logs.lean_code_argument)
    async def inner(self, lean_code):
        return _Result(True, "import Mathlib\n" + lean_code)


@pytest.mark.asyncio
async def test_lean_check_recorded_once_with_source_artifact(capture_root):
    with chat_logs.chat_log_run_scope("manual_proof_check", "proof-run-1"):
        await _Client().check_proof(PROOF, allow_placeholders=True)
    run_dir, events = _events(capture_root)
    (event,) = events
    assert event["kind"] == "lean_check" and event["result"]["success"] is True
    assert event["options"] == {"timeout": 600, "allow_placeholders": True}
    assert (run_dir / event["source_artifact"]).read_text(encoding="utf-8") == "import Mathlib\n" + PROOF


def _stream(chunks):
    acc = ChatCompletionStreamAccumulator()
    for chunk in chunks:
        acc.feed(json.dumps(chunk))
    return acc.result()


_REASONING_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "wh"}]}}]},
    {"choices": [{"index": 0, "delta": {"content": "hi", "reasoning_details": [
        {"type": "reasoning.text", "index": 0, "text": "y"}]}, "finish_reason": "stop"}]},
]


def test_stream_merges_reasoning_details_into_side_channel_when_capturing(capture_root):
    data = _stream(_REASONING_CHUNKS)
    assert data[chat_logs.RAW_REASONING_KEY] == [{"choice_index": 0, "type": "reasoning.text", "index": 0, "text": "why"}]
    assert "reasoning_details" not in data["choices"][0]["message"]


def test_stream_adds_nothing_when_capture_is_off(monkeypatch):
    monkeypatch.setattr(system_config, "chat_log_capture_enabled", False)
    assert chat_logs.RAW_REASONING_KEY not in _stream(_REASONING_CHUNKS)


@pytest.mark.asyncio
async def test_recording_failure_never_replaces_the_provider_error(capture_root, monkeypatch):
    manager = _manager(monkeypatch, None)

    async def boom(**kwargs):
        raise ValueError("real provider error")

    def broken(**kwargs):
        raise RecursionError("cannot serialize")

    monkeypatch.setattr(manager, "_generate_completion_once_routed", boom, raising=False)
    monkeypatch.setattr(chat_logs.chat_log_recorder, "_write_model_call", broken)
    with pytest.raises(ValueError, match="real provider error"):
        await manager._complete_with_auto_effort_step_down(task_id="t", role_id="r", call_kwargs={"messages": []})


def test_responses_reasoning_items_keep_summaries_and_flag_encryption():
    items = chat_logs.responses_reasoning_items({"output": [
        {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "s"}],
         "encrypted_content": "xxx"},
        {"type": "message", "content": [{"type": "output_text", "text": "answer"}]},
    ]})
    assert items == [{"type": "reasoning", "id": "r1", "summary": ["s"], "encrypted": True}]


@pytest.mark.asyncio
async def test_export_builds_checked_package(capture_root, monkeypatch):
    response = {"choices": [{"message": {"content": "Here:\n" + PROOF}, "finish_reason": "stop"}]}
    manager = _manager(monkeypatch, response)
    with chat_logs.chat_log_run_scope("autonomous", "s1"):
        await manager._complete_with_auto_effort_step_down(
            task_id="t", role_id="r", call_kwargs={"messages": [{"role": "user", "content": "go"}]})
        await _Client().check_proof(PROOF)
    folder = chat_logs.chat_log_recorder.list_runs()[0]["folder"]
    proof_sha = "sha256:" + hashlib.sha256(PROOF.encode()).hexdigest()
    result = build_export(ExportRequest(
        run_folders=[folder], task_id="task-1", task_bundle_sha256="ab" * 32,
        final_proof_sha256=proof_sha, final_proof_text=PROOF))
    assert result["ready_for_submission"], [c for c in result["checks"] if c["result"] != "passed"]
    zip_path = capture_root / chat_logs.CHAT_LOG_DIRNAME / "exports" / result["file_name"]
    with zipfile.ZipFile(zip_path) as archive:
        manifest = json.loads(archive.read("chat-log-package/manifest.json"))
        index = json.loads(archive.read("chat-log-package/artifact-index.json"))
    assert manifest["format"] == "conjectures-chat-log/v2"
    assert manifest["final_proof_sha256"] == proof_sha
    finals = [a for a in index if a["kind"] == "final_proof"]
    assert len(finals) == 1 and finals[0]["event_ids"]

    with pytest.raises(ChatLogExportError):
        build_export(ExportRequest(run_folders=[folder], task_id="t", task_bundle_sha256="ab" * 32,
                                   final_proof_sha256="cd" * 32, final_proof_text=PROOF))
    with pytest.raises(ChatLogExportError):
        build_export(ExportRequest(run_folders=["../x"], task_id="t", task_bundle_sha256="ab" * 32))
    with pytest.raises(ChatLogExportError):
        build_export(ExportRequest(run_folders=[folder], task_id="t", task_bundle_sha256="ab" * 32,
                                   final_proof_text=PROOF, final_proof_filename="manifest.json"))


@pytest.mark.asyncio
async def test_export_not_ready_when_proof_only_in_request_or_record_unreadable(capture_root, monkeypatch):
    # The proof appears only in the prompt, never in a model reply.
    response = {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
    manager = _manager(monkeypatch, response)
    with chat_logs.chat_log_run_scope("autonomous", "s2"):
        await manager._complete_with_auto_effort_step_down(
            task_id="t", role_id="r", call_kwargs={"messages": [{"role": "assistant", "content": PROOF}]})
    run = chat_logs.chat_log_recorder.list_runs()[0]
    events_file = capture_root / chat_logs.CHAT_LOG_DIRNAME / run["folder"] / chat_logs.EVENTS_FILENAME
    with events_file.open("ab") as handle:
        handle.write(b'{"kind": "model_call", "cut sh')
    proof_sha = "sha256:" + hashlib.sha256(PROOF.encode()).hexdigest()
    result = build_export(ExportRequest(run_folders=[run["folder"]], task_id="task-2",
                                        task_bundle_sha256="ab" * 32, final_proof_sha256=proof_sha,
                                        final_proof_text=PROOF))
    failed = {c["name"] for c in result["checks"] if c["result"] == "failed"}
    assert not result["ready_for_submission"]
    assert {"final_proof_linkage", "recorded_gaps"} <= failed


def test_claude_thinking_without_text_is_recorded_as_withheld(monkeypatch):
    from types import SimpleNamespace
    from backend.shared.subscription_providers.claude_messages import message_to_chat_completion

    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "chat_log_capture_enabled", True)
    message = SimpleNamespace(
        id="m", model="claude", stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0),
        content=[SimpleNamespace(type="thinking", thinking="", signature="sig"),
                 SimpleNamespace(type="text", text="answer")],
    )
    data = message_to_chat_completion(message, "claude")
    assert data[chat_logs.RAW_REASONING_KEY] == [{"type": "thinking", "summary": None, "signature_present": True}]

    # Claude's readable thinking is a summary of its reasoning, recorded as one.
    message.content[0].thinking = "Checked the base case."
    data = message_to_chat_completion(message, "claude")
    assert data[chat_logs.RAW_REASONING_KEY] == [
        {"type": "thinking", "summary": "Checked the base case.", "signature_present": True}
    ]


def test_setting_persists_and_is_forced_off_in_generic_mode(capture_root, monkeypatch):
    from backend.shared import runtime_settings

    runtime_settings.save_chat_log_runtime_settings()
    saved = json.loads((capture_root / runtime_settings.RUNTIME_SETTINGS_FILENAME).read_text())
    assert saved["chat_log_settings"] == {"capture_enabled": True}
    monkeypatch.setattr(system_config, "chat_log_capture_enabled", False)
    runtime_settings.apply_persisted_runtime_settings()
    assert system_config.chat_log_capture_enabled is True
    monkeypatch.setattr(system_config, "generic_mode", True)
    runtime_settings.apply_persisted_runtime_settings()
    assert system_config.chat_log_capture_enabled is False


def test_other_settings_saves_keep_the_chat_log_choice(capture_root):
    import threading
    from backend.shared import runtime_settings

    runtime_settings.save_chat_log_runtime_settings()
    errors = []

    def save_many(saver):
        try:
            for _ in range(25):
                saver()
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=save_many, args=(saver,))
        for saver in (
            runtime_settings.save_chat_log_runtime_settings,
            runtime_settings.save_connectivity_runtime_settings,
            runtime_settings.save_free_model_runtime_settings,
        )
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    saved = json.loads((capture_root / runtime_settings.RUNTIME_SETTINGS_FILENAME).read_text())
    assert saved["chat_log_settings"] == {"capture_enabled": True}
    assert "connectivity_toggles" in saved and "free_model_settings" in saved


def test_unreadable_settings_file_is_never_overwritten(capture_root, monkeypatch):
    from pathlib import Path
    from backend.shared import runtime_settings

    runtime_settings.save_chat_log_runtime_settings()
    path = capture_root / runtime_settings.RUNTIME_SETTINGS_FILENAME
    before = path.read_text()
    real_read_text = Path.read_text

    def locked(self, *args, **kwargs):
        if self.name == runtime_settings.RUNTIME_SETTINGS_FILENAME:
            raise PermissionError("locked")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(runtime_settings.RuntimeSettingsError):
        runtime_settings.save_connectivity_runtime_settings()
    monkeypatch.setattr(Path, "read_text", real_read_text)
    assert path.read_text() == before


@pytest.mark.asyncio
async def test_failed_save_reverts_the_choice(capture_root, monkeypatch):
    from fastapi import HTTPException
    from backend.api.routes import chat_logs as routes
    from backend.shared.runtime_settings import RuntimeSettingsError

    monkeypatch.setattr(system_config, "chat_log_capture_enabled", True)

    def fail():
        raise RuntimeSettingsError("Failed to persist runtime settings")

    monkeypatch.setattr(routes, "save_chat_log_runtime_settings", fail)
    with pytest.raises(HTTPException) as caught:
        await routes.update_settings(routes.ChatLogSettingsUpdate(capture_enabled=False))
    assert caught.value.status_code == 500
    assert system_config.chat_log_capture_enabled is True


def test_run_listing_skips_files_that_vanish(capture_root, monkeypatch):
    import os

    run_dir = capture_root / chat_logs.CHAT_LOG_DIRNAME / "autonomous" / "run-1"
    run_dir.mkdir(parents=True)
    (run_dir / chat_logs.EVENTS_FILENAME).write_text('{"kind": "model_call"}\n', encoding="utf-8")
    (run_dir / ".artifact.tmp").write_text("x", encoding="utf-8")
    real_stat = os.stat

    def vanishing(path, *args, **kwargs):
        if str(path).endswith(".tmp"):
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(chat_logs.os, "stat", vanishing)
    runs = chat_logs.chat_log_recorder.list_runs()
    assert [run["model_calls"] for run in runs] == [1]


@pytest.mark.asyncio
async def test_routes_unavailable_in_generic_mode(capture_root, monkeypatch):
    from fastapi import HTTPException
    from backend.api.routes import chat_logs as routes

    monkeypatch.setattr(system_config, "generic_mode", True)
    with pytest.raises(HTTPException) as caught:
        await routes.update_settings(routes.ChatLogSettingsUpdate(capture_enabled=True))
    assert caught.value.status_code == 501


def test_export_path_only_returns_zips_inside_the_exports_folder(capture_root):
    exports = capture_root / chat_logs.CHAT_LOG_DIRNAME / "exports"
    exports.mkdir(parents=True)
    (exports / "run_1.zip").write_bytes(b"zip")
    (exports / "notes.txt").write_text("x", encoding="utf-8")
    (capture_root / chat_logs.CHAT_LOG_DIRNAME / "outside.zip").write_bytes(b"zip")
    assert export_path("run_1.zip") == (exports / "run_1.zip").resolve()
    for name in ("notes.txt", "missing.zip", "../outside.zip", "..\\outside.zip", "", "."):
        with pytest.raises(ChatLogExportError):
            export_path(name)
