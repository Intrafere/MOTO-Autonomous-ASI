"""`moto endpoints`: saving OpenAI-compatible endpoints with keys from the environment only."""
from __future__ import annotations

import json

import pytest

import moto_cli


class _FakeClient:
    calls: list = []

    def __init__(self, instance, timeout=60):
        self.instance = instance

    def request(self, method, path, body=None, **_):
        _FakeClient.calls.append((method, path, body))
        return {"endpoints": body["endpoints"] if body else []}

    def get(self, path, **_):
        _FakeClient.calls.append(("GET", path, None))
        return {"endpoints": []}

    def delete(self, path, **_):
        _FakeClient.calls.append(("DELETE", path, None))
        return {"success": True}


@pytest.fixture(autouse=True)
def fake_client(monkeypatch):
    _FakeClient.calls = []
    monkeypatch.setattr(moto_cli, "MotoClient", _FakeClient)
    monkeypatch.setattr(moto_cli, "resolve_instance", lambda args: moto_cli.Instance("x", "", ""))


def _run(argv):
    args = moto_cli.build_parser().parse_args(argv)
    return moto_cli.cmd_endpoints(args)


def test_set_reads_keys_only_from_named_environment_variables(tmp_path, monkeypatch):
    spec = tmp_path / "endpoints.json"
    spec.write_text(json.dumps({"endpoints": [{"name": "Lab", "base_url": "https://x.test/v1"}]}), encoding="utf-8")
    monkeypatch.setenv("LAB_KEY", "secret-value")
    assert _run(["endpoints", "set", str(spec), "--key-from-env", "lab=LAB_KEY", "--clear-key", "old", "--json"]) == 0
    method, path, body = _FakeClient.calls[-1]
    assert (method, path) == ("PUT", f"{moto_cli.OPENAI_COMPATIBLE_ROUTE}/config")
    assert body["keys"] == {"lab": "secret-value"} and body["clear_keys"] == ["old"]
    assert body["endpoints"][0]["name"] == "Lab"


def test_set_rejects_a_missing_variable_and_a_bad_pair(tmp_path, monkeypatch):
    spec = tmp_path / "endpoints.json"
    spec.write_text("[]", encoding="utf-8")
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(moto_cli.CliError):
        _run(["endpoints", "set", str(spec), "--key-from-env", "lab=NOPE_KEY"])
    with pytest.raises(moto_cli.CliError):
        _run(["endpoints", "set", str(spec), "--key-from-env", "lab"])
    assert _FakeClient.calls == []


def test_clear_needs_yes(tmp_path):
    with pytest.raises(moto_cli.CliError):
        _run(["endpoints", "clear"])
    assert _run(["endpoints", "clear", "--yes", "--json"]) == 0
    assert _FakeClient.calls[-1][0] == "DELETE"
