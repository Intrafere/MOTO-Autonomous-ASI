"""`moto supervise`: keeps the backend process alive and never starts workflows itself."""
from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

import moto_cli


class _World:
    """A scripted backend: each health check pops the next answer."""

    def __init__(self, health: list, pid_alive: bool = True, orphans=None, is_backend: bool = True,
                 graceful_exits: bool = False):
        self.health = list(health)
        self.alive = pid_alive
        self.backend = is_backend
        self.graceful_exits = graceful_exits
        self.graceful_requests: list[int] = []
        self.orphans = list(orphans or [])
        self.clock = 0.0
        self.sleeps: list[float] = []
        self.launch_envs: list[dict] = []
        self.terminated: list[int] = []
        self.reports: list[tuple[str, dict]] = []
        self.instance = moto_cli.Instance(instance_id="default", backend_url="http://127.0.0.1:8000", token="t", pid=4242)

    def hooks(self) -> moto_cli.SupervisorHooks:
        return moto_cli.SupervisorHooks(
            read_instance=lambda root: self.instance,
            healthy=lambda instance: self.health.pop(0) if self.health else True,
            pid_alive=lambda pid: self.alive,
            is_backend=lambda pid: self.backend,
            graceful_exit=self._graceful,
            terminate=self.terminated.append,
            orphan_frontends=lambda instance_id: self.orphans,
            launch=self._launch,
            sleep=self._sleep,
            now=lambda: self.clock,
        )

    def _graceful(self, pid: int) -> bool:
        self.graceful_requests.append(pid)
        if self.graceful_exits:
            self.alive = False
        return True

    def _launch(self, env: dict) -> int:
        self.launch_envs.append(env)
        self.alive = True
        return 0

    def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock += seconds

    def run(self, cycles: int, data_root: Path = Path("data"), **kwargs) -> None:
        options = {"interval": 60.0, "failures_before_restart": 3, "auto_resume": True}
        options.update(kwargs)
        moto_cli.supervise(
            data_root,
            report=lambda event, data: self.reports.append((event, data)),
            hooks=self.hooks(),
            max_cycles=cycles,
            **options,
        )

    def events(self) -> list[str]:
        return [event for event, _ in self.reports]


def test_healthy_backend_is_left_alone():
    world = _World([True, True, True])
    world.run(3)
    assert world.launch_envs == []
    assert world.terminated == []
    assert world.sleeps == [60.0, 60.0, 60.0]


def test_dead_backend_is_relaunched_with_auto_resume_and_no_prompts():
    world = _World([False], pid_alive=False)
    world.run(1)
    assert len(world.launch_envs) == 1
    env = world.launch_envs[0]
    assert env["MOTO_AUTONOMOUS_AUTO_RESUME_ENABLED"] == "1"
    assert env["MOTO_LAUNCHER_NONINTERACTIVE"] == "1"
    assert env["MOTO_LAUNCHER_NO_BROWSER"] == "1"
    assert world.terminated == []


def test_no_auto_resume_leaves_the_flag_out():
    world = _World([False], pid_alive=False)
    world.run(1, auto_resume=False)
    assert "MOTO_AUTONOMOUS_AUTO_RESUME_ENABLED" not in world.launch_envs[0]


def test_hung_backend_is_restarted_only_after_repeated_failures():
    world = _World([False, False, False])
    world.run(2)
    assert world.launch_envs == []  # two failures are not enough
    world = _World([False, False, False])
    world.run(3)
    assert world.terminated == [4242]
    assert world.events()[:2] == ["backend_unresponsive", "relaunching"]
    assert len(world.launch_envs) == 1


def test_leftover_frontend_is_closed_before_relaunch():
    world = _World([False], pid_alive=False, orphans=[777])
    world.run(1)
    assert world.terminated == [777]
    assert world.events()[0] == "closing_leftover_frontend"


def test_starting_backend_gets_a_grace_period():
    # After a relaunch the backend may take minutes to answer; it is not killed meanwhile.
    world = _World([False] + [False] * 5, pid_alive=False)
    world.run(6, interval=60.0)
    assert len(world.launch_envs) == 1
    assert world.terminated == []


def test_repeated_relaunches_wait_longer_and_reset_after_a_healthy_spell():
    world = _World([False, False, False], pid_alive=False)
    world._launch = lambda env: (world.launch_envs.append(env), 0)[1]  # backend never comes up
    world.run(3)
    waits = [data["seconds"] for event, data in world.reports if event == "relaunch_wait"]
    assert waits == [60, 120]

    world = _World([False, True] + [True] * 40 + [False], pid_alive=False)
    world.run(43, interval=60.0)
    assert [event for event in world.events() if event == "relaunch_wait"] == []


def test_supervise_requires_confirmation_and_prints_services(capsys):
    assert moto_cli.main(["supervise"]) == moto_cli.EXIT_USAGE
    assert moto_cli.main(["supervise", "--print-service"]) == moto_cli.EXIT_OK
    assert "supervise --yes" in capsys.readouterr().out
    assert "systemd" in moto_cli.service_definition("linux", True)
    assert "--no-auto-resume" in moto_cli.service_definition("linux", False)
    assert "Register-ScheduledTask" in moto_cli.service_definition("win32", True)


@pytest.mark.parametrize("backend_alive", [True, False])
def test_orphan_frontends_skip_records_whose_backend_lives(tmp_path, monkeypatch, backend_alive):
    state = tmp_path / "state.json"
    state.write_text(
        '{"instances": [{"instance_id": "default", "backend_window_pid": 10, '
        '"frontend_window_pid": 20, "frontend_window_started": "x"}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(moto_cli, "LAUNCHER_STATE_PATH", state)
    monkeypatch.setattr(moto_cli, "_pid_alive", lambda pid: pid == 20 or (pid == 10 and backend_alive))
    monkeypatch.setattr(moto_cli, "_frontend_window_confirmed", lambda pid, marker: True)
    assert moto_cli.orphan_frontend_pids("default") == ([] if backend_alive else [20])


def test_unresponsive_backend_is_asked_to_exit_before_any_force():
    world = _World([False, False, False], graceful_exits=True)
    world.run(3)
    assert world.graceful_requests == [4242]
    assert world.terminated == []
    assert len(world.launch_envs) == 1


def test_a_pid_that_is_not_motos_backend_is_never_closed():
    # A crash left the control file; its PID now belongs to another program.
    world = _World([False], is_backend=False)
    world.run(1)
    assert world.graceful_requests == []
    assert world.terminated == []
    assert len(world.launch_envs) == 1


def test_custom_data_root_reaches_the_launcher_and_service(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTO_DATA_ROOT", raising=False)
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert moto_cli.supervised_data_root(None) == moto_cli.DEFAULT_DATA_ROOT
    assert "MOTO_DATA_ROOT" not in moto_cli.supervisor_launch_env(True, moto_cli.DEFAULT_DATA_ROOT)
    monkeypatch.setenv("MOTO_DATA_ROOT", str(tmp_path))
    root = moto_cli.supervised_data_root(None)
    assert root == tmp_path.resolve()
    assert moto_cli.supervisor_launch_env(True, root)["MOTO_DATA_ROOT"] == str(root)
    assert f'--data-root "{root}"' in moto_cli.service_definition("linux", True, root)


def test_health_needs_the_current_launch_token(monkeypatch):
    instance = moto_cli.Instance(instance_id="default", backend_url="http://127.0.0.1:1", token="old")
    monkeypatch.setattr(moto_cli, "probe_health", lambda url, timeout=2.0: {"instance_id": "default"})
    monkeypatch.setattr(moto_cli, "token_is_current", lambda inst, timeout=3.0: False)
    assert not moto_cli._instance_is_healthy(instance)
    monkeypatch.setattr(moto_cli, "token_is_current", lambda inst, timeout=3.0: True)
    assert moto_cli._instance_is_healthy(instance)


def test_systemd_unit_is_a_quoted_user_service():
    unit = moto_cli.service_definition("linux", True)
    assert "systemctl --user" in unit
    assert "WantedBy=default.target" in unit
    assert "User=" not in unit
    assert 'ExecStart="' in unit


def _write_pending(data_root: Path, deadline_epoch) -> Path:
    marker = data_root / ".moto_restart" / "pending.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"restart_id": "r1", "deadline_epoch": deadline_epoch}), encoding="utf-8")
    return marker


def test_save_restart_in_progress_leaves_the_backend_alone(tmp_path):
    _write_pending(tmp_path, time.time() + 600)
    world = _World([False, False, False, False], pid_alive=False)
    world.run(4, data_root=tmp_path)
    assert world.launch_envs == []
    assert world.terminated == []
    assert world.graceful_requests == []
    assert world.events() == ["restart_in_progress"]  # noted once, not every check


def test_supervision_resumes_once_the_restart_marker_is_gone(tmp_path):
    marker = _write_pending(tmp_path, time.time() + 600)
    world = _World([False, False], pid_alive=False)
    world.run(1, data_root=tmp_path)
    marker.unlink()
    world.run(1, data_root=tmp_path)
    assert len(world.launch_envs) == 1


@pytest.mark.parametrize("deadline", [0, "soon", None])
def test_expired_or_malformed_restart_marker_does_not_block_relaunch(tmp_path, deadline):
    _write_pending(tmp_path, deadline)
    world = _World([False], pid_alive=False)
    world.run(1, data_root=tmp_path)
    assert len(world.launch_envs) == 1


def test_unreadable_restart_marker_does_not_block_relaunch(tmp_path):
    marker = tmp_path / ".moto_restart" / "pending.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{not json", encoding="utf-8")
    assert not moto_cli.save_restart_in_progress(tmp_path)
