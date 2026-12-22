"""Save & Restart helper in moto_launcher.py: restarts only the backend, with faked processes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import moto_launcher
import moto_updater


class _Fakes:
    """Scripted processes: each predicate pops answers until one is left, then repeats it."""

    def __init__(self, *, old_alive=(False,), lease=(False,), port=(False,), healthy=True,
                 record_found=True, launch_error=None):
        self.old_alive = list(old_alive)
        self.lease = list(lease)
        self.port = list(port)
        self.healthy = healthy
        self.record_found = record_found
        self.launch_error = launch_error
        self.clock = 0.0
        self.calls: list[tuple] = []

    @staticmethod
    def _next(values: list):
        return values.pop(0) if len(values) > 1 else values[0]

    def _sleep(self, seconds: float) -> None:
        self.clock += seconds

    def _launch(self, **kwargs):
        self.calls.append(("launch", kwargs))
        if self.launch_error:
            raise self.launch_error
        return moto_launcher.LaunchedService(title=kwargs["title"], pid=5555, mode="direct")

    def _wait_healthy(self, url, service):
        self.calls.append(("health", url, service.pid))
        if not self.healthy:
            raise RuntimeError("backend exited before becoming healthy")
        return {}

    def _replace(self, instance_id, old_pid, new_pid):
        self.calls.append(("record", instance_id, old_pid, new_pid))
        return self.record_found

    def hooks(self) -> moto_launcher.RestartHelperHooks:
        return moto_launcher.RestartHelperHooks(
            pid_running=lambda pid: self._next(self.old_alive),
            terminate_old_backend=lambda pid: self.calls.append(("terminate_old", pid)),
            terminate=lambda pid: self.calls.append(("terminate", pid)),
            lease_held=lambda root: self._next(self.lease),
            port_busy=lambda port: self._next(self.port),
            launch=self._launch,
            wait_healthy=self._wait_healthy,
            write_lock=lambda *args: self.calls.append(("lock", *args)),
            replace_record=self._replace,
            environ=lambda: {"MOTO_DESKTOP_API_TOKEN": "tok"},
            sleep=self._sleep,
            monotonic=lambda: self.clock,
        )

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]


def _request(tmp_path: Path, **overrides) -> Path:
    restart_dir = tmp_path / "data" / ".moto_restart"
    restart_dir.mkdir(parents=True)
    payload = {
        "schema": "moto-save-restart-request-v1",
        "restart_id": "r-123",
        "backend_pid": 4242,
        "python_executable": sys.executable,
        "instance_id": "default",
        "backend_host": "127.0.0.1",
        "backend_port": 8000,
        "data_root": str(tmp_path / "data"),
        "log_root": str(tmp_path / "logs"),
        "write_runtime_lock": True,
        "launcher_record": {"instance_id": "default", "backend_window_pid": 4242, "frontend_window_pid": 77},
        "deadline_seconds": 30,
    }
    payload.update(overrides)
    (restart_dir / "pending.json").write_text(json.dumps({"restart_id": "r-123"}), encoding="utf-8")
    request = restart_dir / "restart_request.json"
    request.write_text(json.dumps(payload), encoding="utf-8")
    return request


def _result(request: Path) -> dict:
    return json.loads((request.parent / "last_restart.json").read_text(encoding="utf-8"))


def test_successful_restart_launches_backend_like_the_launcher(tmp_path):
    request = _request(tmp_path)
    fakes = _Fakes(old_alive=[True, True, False], lease=[True, False], port=[True, False])
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 0

    assert fakes.names() == ["launch", "health", "lock", "record"]
    launch = fakes.calls[0][1]
    assert launch["title"] == "MOTO Backend [default]"
    assert launch["service_slug"] == "backend"
    assert launch["args"] == [
        sys.executable, "-m", "uvicorn", "backend.api.main:app",
        "--host", "127.0.0.1", "--port", "8000", "--no-access-log",
    ]
    assert launch["cwd"] == str(moto_launcher.SCRIPT_DIR)
    assert launch["env"] == {"MOTO_DESKTOP_API_TOKEN": "tok"}
    assert launch["log_root"] == str(tmp_path / "logs")
    assert fakes.calls[1] == ("health", "http://localhost:8000", 5555)
    assert fakes.calls[2] == ("lock", str(tmp_path / "data"), 5555, "default", 8000)
    assert fakes.calls[3] == ("record", "default", 4242, 5555)

    result = _result(request)
    assert result["ok"] is True
    assert result["restart_id"] == "r-123"
    assert result["error"] is None
    assert result["new_backend_pid"] == 5555
    assert result["finished_at"].endswith("+00:00")
    assert not (request.parent / "pending.json").exists()


def test_runtime_lock_is_left_alone_when_not_requested(tmp_path):
    request = _request(tmp_path, write_runtime_lock=False)
    fakes = _Fakes()
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 0
    assert "lock" not in fakes.names()


def test_missing_launcher_record_still_counts_as_restarted(tmp_path):
    request = _request(tmp_path)
    fakes = _Fakes(record_found=False)
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 0
    assert _result(request)["ok"] is True


def test_old_backend_past_its_deadline_is_ended(tmp_path):
    request = _request(tmp_path, deadline_seconds=5)
    alive = [True] * 15 + [False]  # still alive after 5 s, gone after the forced end
    fakes = _Fakes(old_alive=alive)
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 0
    # Only the old backend is ended, never its process tree, which holds this helper.
    assert fakes.names()[0] == "terminate_old"
    assert fakes.calls[0] == ("terminate_old", 4242)


def test_old_backend_that_cannot_be_closed_fails_without_launching(tmp_path):
    request = _request(tmp_path, deadline_seconds=1)
    fakes = _Fakes(old_alive=[True])
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 1
    assert "launch" not in fakes.names()
    result = _result(request)
    assert result["ok"] is False
    assert "could not be closed" in result["error"]
    assert result["new_backend_pid"] is None
    assert not (request.parent / "pending.json").exists()


@pytest.mark.parametrize("lease, port, message", [
    ([True], [False], "data folder is still in use"),
    ([False], [True], "Port 8000 is still in use"),
])
def test_held_lease_or_busy_port_fails(tmp_path, lease, port, message):
    request = _request(tmp_path)
    fakes = _Fakes(lease=lease, port=port)
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 1
    assert "launch" not in fakes.names()
    assert message in _result(request)["error"]


def test_unhealthy_new_backend_is_ended_and_reported(tmp_path):
    request = _request(tmp_path)
    fakes = _Fakes(healthy=False)
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 1
    assert fakes.names() == ["launch", "health", "terminate"]
    assert fakes.calls[2] == ("terminate", 5555)
    result = _result(request)
    assert result["ok"] is False
    assert "healthy" in result["error"]
    assert not (request.parent / "pending.json").exists()


def test_launch_failure_is_reported(tmp_path):
    request = _request(tmp_path)
    fakes = _Fakes(launch_error=OSError("no console"))
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 1
    assert _result(request)["error"] == "no console"


@pytest.mark.parametrize("overrides", [
    {"schema": "other"},
    {"restart_id": ""},
    {"backend_pid": 0},
    {"backend_pid": True},
    {"backend_port": 70000},
    {"backend_port": "8000"},
    {"data_root": None},
    {"write_runtime_lock": "yes"},
    {"deadline_seconds": -1},
    {"python_executable": "Z:/no/such/python.exe"},
])
def test_invalid_requests_are_rejected_before_any_action(tmp_path, overrides):
    request = _request(tmp_path, **overrides)
    fakes = _Fakes()
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 1
    assert fakes.calls == []
    assert _result(request)["ok"] is False
    assert not (request.parent / "pending.json").exists()


def test_unreadable_request_still_removes_the_pending_marker(tmp_path):
    request = _request(tmp_path)
    request.write_text("{broken", encoding="utf-8")
    fakes = _Fakes()
    assert moto_launcher.run_restart_helper(request, fakes.hooks()) == 1
    result = _result(request)
    assert result["restart_id"] is None
    assert "Could not read" in result["error"]
    assert not (request.parent / "pending.json").exists()


def test_main_runs_the_helper_before_any_launcher_step(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(moto_launcher, "run_restart_helper", lambda path: seen.append(path) or 0)
    monkeypatch.setattr(moto_launcher, "clear_console", lambda: pytest.fail("console cleared"))
    monkeypatch.setattr(moto_launcher, "print_banner", lambda: pytest.fail("banner printed"))
    monkeypatch.setattr(sys, "argv", ["moto_launcher.py", "--moto-restart-backend", str(tmp_path / "r.json")])
    assert moto_launcher.main() == 0
    assert seen == [tmp_path / "r.json"]
    monkeypatch.setattr(sys, "argv", ["moto_launcher.py", "--moto-restart-backend"])
    assert moto_launcher.main() == 1


def _state_file(tmp_path: Path, monkeypatch, instances: list[dict]) -> Path:
    state = tmp_path / ".moto_launcher_state.json"
    state.write_text(json.dumps({"instances": instances}), encoding="utf-8")
    monkeypatch.setattr(moto_updater, "LAUNCHER_STATE_PATH", state)
    monkeypatch.setattr(moto_updater, "_process_start_marker", lambda pid: f"marker-{pid}")
    return state


def test_launcher_record_is_pointed_at_the_new_backend(tmp_path, monkeypatch):
    state = _state_file(tmp_path, monkeypatch, [
        {"instance_id": "other", "backend_window_pid": 4242, "frontend_window_pid": 1},
        {"instance_id": "default", "backend_window_pid": 4242, "frontend_window_pid": 77,
         "backend_window_started": "old", "frontend_window_started": "front",
         "backend_port": 8000, "frontend_port": 5173},
    ])
    assert moto_updater.replace_active_instance_backend("default", 4242, 5555) is True
    instances = json.loads(state.read_text(encoding="utf-8"))["instances"]
    assert instances[0]["backend_window_pid"] == 4242  # other instance untouched
    assert instances[1]["backend_window_pid"] == 5555
    assert instances[1]["backend_window_started"] == "marker-5555"
    assert instances[1]["frontend_window_pid"] == 77
    assert instances[1]["frontend_window_started"] == "front"
    assert instances[1]["frontend_port"] == 5173


def test_launcher_record_is_left_alone_when_the_old_backend_differs(tmp_path, monkeypatch):
    original = [{"instance_id": "default", "backend_window_pid": 9, "frontend_window_pid": 77}]
    state = _state_file(tmp_path, monkeypatch, original)
    before = state.read_text(encoding="utf-8")
    assert moto_updater.replace_active_instance_backend("default", 4242, 5555) is False
    assert state.read_text(encoding="utf-8") == before


def test_default_hooks_end_only_the_old_backend_process():
    hooks = moto_launcher.RestartHelperHooks()
    assert hooks.terminate_old_backend is moto_launcher.terminate_single_process
    assert hooks.terminate is moto_launcher.terminate_process_tree


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_terminate_single_process_never_ends_the_process_tree(monkeypatch, platform):
    commands: list[list[str]] = []
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(moto_launcher.sys, "platform", platform)
    monkeypatch.setattr(moto_launcher, "is_pid_running", lambda pid: True)
    monkeypatch.setattr(moto_launcher.subprocess, "run", lambda command, **_kwargs: commands.append(command))
    monkeypatch.setattr(moto_launcher.os, "kill", lambda pid, sig: signals.append((pid, sig)))
    moto_launcher.terminate_single_process(4242)
    if platform == "win32":
        assert commands == [["taskkill", "/PID", "4242", "/F"]]
        assert signals == []
    else:
        assert commands == []
        assert signals == [(4242, 9)]


def test_terminate_single_process_skips_a_process_that_is_gone(monkeypatch):
    monkeypatch.setattr(moto_launcher, "is_pid_running", lambda pid: False)
    monkeypatch.setattr(moto_launcher.subprocess, "run", lambda *_a, **_k: pytest.fail("ran taskkill"))
    monkeypatch.setattr(moto_launcher.os, "kill", lambda *_a: pytest.fail("sent a signal"))
    moto_launcher.terminate_single_process(4242)
    moto_launcher.terminate_single_process(0)
