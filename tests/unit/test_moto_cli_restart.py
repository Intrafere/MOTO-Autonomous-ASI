"""`moto restart`: Save & Restart from the command line (confirm, plan display, wait for resume)."""
from __future__ import annotations

import json

import pytest

import moto_cli

PLAN = {
    "workflow": {"mode": "autonomous", "label": "Autonomous Research"},
    "proof_runs": [{
        "source_type": "brainstorm", "source_id": "t1", "source_title": "Topic One",
        "run_mode": "loop_with_pruning", "run_mode_label": "Continuous", "last_completed_round": 3,
    }],
    "nothing_running": False,
    "notes": ["Proof checks continue their round numbering."],
}


def _status(boot_id="boot-old", **overrides):
    payload = {
        "boot_id": boot_id,
        "available": True,
        "unavailable_reason": None,
        "restart_pending": False,
        "plan": PLAN,
        "restore": {"state": "none", "restart_id": None, "items": []},
        "last_helper_result": None,
    }
    payload.update(overrides)
    return payload


class _FakeMoto:
    """Scripted backend: GET answers come from ``gets`` in order (the last repeats)."""

    def __init__(self):
        self.gets: list = [_status()]
        self.post_result = {"restart_id": "r1", "boot_id": "boot-old", "plan": PLAN}
        self.calls: list = []

    def client(self, instance, timeout=60):
        fake = self

        class _Client:
            def get(self, path, **_):
                fake.calls.append(("GET", path, None))
                answer = fake.gets.pop(0) if len(fake.gets) > 1 else fake.gets[0]
                if isinstance(answer, Exception):
                    raise answer
                return answer

            def post(self, path, body=None, **_):
                fake.calls.append(("POST", path, body))
                if isinstance(fake.post_result, Exception):
                    raise fake.post_result
                return fake.post_result

        return _Client()


@pytest.fixture
def moto(monkeypatch, tmp_path):
    fake = _FakeMoto()
    monkeypatch.setattr(moto_cli, "MotoClient", fake.client)
    monkeypatch.setattr(moto_cli, "resolve_instance",
                        lambda args: moto_cli.Instance("default", "http://127.0.0.1:1", "tok", data_root=tmp_path))
    monkeypatch.setattr(moto_cli, "RESTART_POLL_SECONDS", 0)
    return fake


def _run(argv):
    return moto_cli.main(argv)


def _down():
    return moto_cli.CliError("Could not reach MOTO", moto_cli.EXIT_NOT_RUNNING)


def test_without_yes_shows_the_plan_and_asks_for_confirmation(moto, capsys):
    assert _run(["restart"]) == moto_cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "Resume Autonomous Research" in err and "Topic One" in err and "after round 3" in err
    assert "--yes" in err
    assert all(method == "GET" for method, _, _ in moto.calls)


def test_without_yes_json_is_one_document_with_the_plan(moto, capsys):
    assert _run(["restart", "--json"]) == moto_cli.EXIT_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == moto_cli.EXIT_USAGE and payload["detail"]["plan"] == PLAN


def test_dry_run_prints_plan_and_never_posts(moto, capsys):
    moto.gets = [_status(plan={"workflow": None, "proof_runs": [], "nothing_running": True, "notes": []})]
    assert _run(["restart", "--dry-run"]) == moto_cli.EXIT_OK
    assert "Nothing is running" in capsys.readouterr().out
    assert [method for method, _, _ in moto.calls] == ["GET"]


def test_yes_restarts_waits_for_new_boot_and_reports_resumed_items(moto, capsys):
    done = {"state": "done", "restart_id": "r1", "items": [
        {"kind": "workflow", "label": "Autonomous Research", "status": "resumed", "detail": ""},
        {"kind": "proof_run", "label": "Proof check on Topic One", "status": "resumed", "detail": ""},
    ]}
    moto.gets = [
        _status(),
        _status(restart_pending=True, plan=None),  # old backend still closing
        _down(),  # backend gone
        _status(boot_id="boot-new", restore={"state": "running", "restart_id": "r1", "items": []}),
        _status(boot_id="boot-new", restore=done),
    ]
    assert _run(["restart", "--yes", "--json"]) == moto_cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["boot_id"] == "boot-new" and payload["restart_id"] == "r1"
    assert len(payload["restore"]["items"]) == 2
    assert ("POST", "/api/system/restart", {"confirm": True}) in moto.calls


def test_dropped_connection_after_post_still_waits(moto, capsys):
    moto.post_result = _down()
    moto.gets = [_status(), _down(), _status(boot_id="boot-new", restore={"state": "done", "items": [
        {"kind": "workflow", "label": "Autonomous Research", "status": "resumed", "detail": ""}]})]
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_OK
    assert "resumed" in capsys.readouterr().out


def test_failed_item_exits_with_error(moto, capsys):
    moto.gets = [_status(), _status(boot_id="boot-new", restore={"state": "done", "items": [
        {"kind": "workflow", "label": "Autonomous Research", "status": "failed", "detail": "Lean unavailable"}]})]
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_ERROR
    assert "Lean unavailable" in capsys.readouterr().err


def test_plan_not_applied_after_restart_is_an_error(moto, capsys):
    moto.gets = [_status(), _status(boot_id="boot-new")]
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_ERROR
    assert "did not resume" in capsys.readouterr().err


def test_conflict_is_rejected_with_reason(moto, capsys):
    moto.post_result = moto_cli.CliError("MOTO was not started by its launcher", moto_cli.EXIT_REJECTED,
                                         {"status": 409, "detail": "MOTO was not started by its launcher"})
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_REJECTED
    assert "launcher" in capsys.readouterr().err


def test_unavailable_is_rejected_before_posting(moto, capsys):
    moto.gets = [_status(available=False, unavailable_reason="Start MOTO with its launcher to use this.")]
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_REJECTED
    assert "launcher" in capsys.readouterr().err
    assert all(method == "GET" for method, _, _ in moto.calls)


def test_timeout_names_helper_error_and_log(moto, tmp_path, capsys):
    restart_dir = tmp_path / moto_cli.RESTART_DIR_NAME
    restart_dir.mkdir()
    logs = tmp_path / "logs"
    (restart_dir / "restart_request.json").write_text(json.dumps({"log_root": str(logs)}), encoding="utf-8")
    (restart_dir / "last_restart.json").write_text(
        json.dumps({"ok": False, "restart_id": "r1", "error": "port 8000 stayed busy"}), encoding="utf-8")
    moto.gets = [_status(), _down()]
    assert _run(["restart", "--yes", "--timeout", "0"]) == moto_cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert "port 8000 stayed busy" in err and "restart_helper.log" in err


def test_no_wait_returns_after_post(moto, capsys):
    assert _run(["restart", "--yes", "--no-wait", "--json"]) == moto_cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["waited"] is False
    assert [method for method, _, _ in moto.calls] == ["GET", "POST"]


def test_restart_is_discoverable_for_agents():
    parser = moto_cli.build_parser()
    assert "moto restart --yes" in parser.epilog
    assert "moto restart" in (moto_cli.__doc__ or "")
    skill = moto_cli.SKILL_SOURCE.read_text(encoding="utf-8")
    assert "moto restart --yes" in skill and "moto restart --dry-run" in skill


def test_dry_run_still_works_while_a_restart_is_pending(moto, capsys):
    moto.gets = [_status(restart_pending=True, plan=None, available=False,
                         unavailable_reason="A restart is already under way.")]
    assert _run(["restart", "--dry-run"]) == moto_cli.EXIT_OK
    assert "A restart is already in progress." in capsys.readouterr().out
    assert [method for method, _, _ in moto.calls] == ["GET"]


def test_dry_run_json_while_pending_reports_the_status(moto, capsys):
    moto.gets = [_status(restart_pending=True, plan=None)]
    assert _run(["restart", "--dry-run", "--json"]) == moto_cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["restart_pending"] is True


def test_a_restart_while_one_is_pending_is_rejected(moto, capsys):
    moto.gets = [_status(restart_pending=True, plan=None)]
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_REJECTED
    assert "already in progress" in capsys.readouterr().err
    assert [method for method, _, _ in moto.calls] == ["GET"]


def test_a_held_director_is_reported_as_waiting_not_failed(moto, capsys):
    moto.gets = [_status(), _status(boot_id="boot-new", restore={"state": "done", "items": [
        {"kind": "workflow", "label": "Autonomous Research with the 24/7 Director", "status": "held",
         "detail": "The 24/7 Director still waits for you to fix its settings and press Start."},
        {"kind": "proof_run", "label": "Proof check of Topic One", "status": "resumed", "detail": ""},
    ]})]
    assert _run(["restart", "--yes"]) == moto_cli.EXIT_OK
    out = capsys.readouterr().out
    assert "resumed:" in out and "Proof check of Topic One" in out
    assert "Still waiting for you" in out and "fix its settings" in out
