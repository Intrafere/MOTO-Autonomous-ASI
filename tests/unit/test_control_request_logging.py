"""Start, stop, clear and restart requests are logged with the client that sent them."""
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import middleware
from backend.api.middleware import (
    CLIENT_PROCESS_HEADER,
    DESKTOP_API_TOKEN_HEADER,
    describe_request_client,
    setup_middleware,
)

TOKEN = "test-desktop-token"


def _app() -> FastAPI:
    app = FastAPI()
    setup_middleware(app)

    @app.post("/api/proofs/runs/{run_id}/stop")
    async def stop_run(run_id: str):
        return {"ok": run_id}

    @app.post("/api/auto-research/start")
    async def start():
        return {"ok": True}

    @app.post("/api/proofs/settings")
    async def settings():
        return {"ok": True}

    return app


def _client(monkeypatch) -> TestClient:
    monkeypatch.setattr(middleware.system_config, "generic_mode", False)
    monkeypatch.setattr(middleware.system_config, "desktop_api_token", TOKEN)
    return TestClient(_app())


def _control_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Control request")]


def test_cli_stop_is_logged_with_its_process(monkeypatch, caplog):
    client = _client(monkeypatch)
    with caplog.at_level(logging.INFO, logger=middleware.logger.name):
        response = client.post(
            "/api/proofs/runs/proof-run-abc/stop",
            headers={
                DESKTOP_API_TOKEN_HEADER: TOKEN,
                "User-Agent": "moto-cli",
                CLIENT_PROCESS_HEADER: "pid 41, parent pid 7",
            },
        )
    assert response.status_code == 200
    (line,) = _control_lines(caplog)
    assert "POST /api/proofs/runs/proof-run-abc/stop" in line
    assert "moto CLI, pid 41, parent pid 7" in line
    assert line.endswith("answered 200")
    assert TOKEN not in line


def test_browser_start_names_the_page(monkeypatch, caplog):
    client = _client(monkeypatch)
    with caplog.at_level(logging.INFO, logger=middleware.logger.name):
        client.post(
            "/api/auto-research/start",
            headers={
                DESKTOP_API_TOKEN_HEADER: TOKEN,
                "User-Agent": "Mozilla/5.0 Test",
                "Referer": "http://localhost:5173/some/page?x=1",
            },
        )
    (line,) = _control_lines(caplog)
    assert "browser tab" in line and "page localhost:5173/some/page" in line
    assert "x=1" not in line


def test_other_requests_are_not_logged(monkeypatch, caplog):
    client = _client(monkeypatch)
    with caplog.at_level(logging.INFO, logger=middleware.logger.name):
        client.post("/api/proofs/settings", headers={DESKTOP_API_TOKEN_HEADER: TOKEN})
    assert _control_lines(caplog) == []


def test_rejected_request_is_not_logged_as_control(monkeypatch, caplog):
    client = _client(monkeypatch)
    with caplog.at_level(logging.INFO, logger=middleware.logger.name):
        assert client.post("/api/auto-research/start").status_code == 401
    assert _control_lines(caplog) == []


def test_client_text_is_bounded_and_printable():
    described = describe_request_client(
        {"user-agent": "curl\r\nInjected: yes" + "x" * 500},
        "127.0.0.1",
    )
    assert "\n" not in described and "\r" not in described
    assert described.startswith("other program, from 127.0.0.1, user agent curl??Injected")
    assert len(described) < 260
