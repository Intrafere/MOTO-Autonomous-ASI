"""Provider HTTP clients use TCP keepalive so a silently dead connection fails."""

from __future__ import annotations

import asyncio
import socket
from typing import Any, Dict, List

import httpx
import pytest

from backend.shared import provider_http
from backend.shared.lm_studio_client import LMStudioClient
from backend.shared.model_error_utils import is_transient_model_call_error
from backend.shared.openai_codex_client import OpenAICodexClient
from backend.shared.openrouter_client import OpenRouterClient
from backend.shared.provider_http import (
    PROVIDER_KEEPALIVE_SOCKET_OPTIONS,
    build_provider_async_client,
)
from backend.shared.subscription_providers.registry import (
    api_key_subscription_clients,
    vllm_client,
)
from backend.shared.xai_grok_client import (
    XAIGrokAuthError,
    XAIGrokClient,
    XAIGrokError,
    XAIGrokRequestError,
)

_LIMITS = httpx.Limits(max_keepalive_connections=20, max_connections=50, keepalive_expiry=30.0)
_PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy")


def _pool(transport: Any) -> Any:
    return transport._pool


def _assert_keepalive_pool(client: httpx.AsyncClient) -> None:
    pool = _pool(client._transport)
    options = tuple(pool._socket_options)
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
    assert options == PROVIDER_KEEPALIVE_SOCKET_OPTIONS
    assert pool._max_connections == 50
    assert pool._max_keepalive_connections == 20
    assert pool._keepalive_expiry == 30.0
    assert client.timeout == httpx.Timeout(None)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture
def clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_keepalive_options_include_idle_interval_and_count_when_supported() -> None:
    options = PROVIDER_KEEPALIVE_SOCKET_OPTIONS
    assert options[0] == (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    by_option = {option: value for level, option, value in options if level == socket.IPPROTO_TCP}
    idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None)
    if idle is not None:
        assert by_option.get(idle) == 60
    if hasattr(socket, "TCP_KEEPINTVL"):
        assert by_option.get(socket.TCP_KEEPINTVL) == 15
    if hasattr(socket, "TCP_KEEPCNT"):
        assert by_option.get(socket.TCP_KEEPCNT) == 4


def test_unsupported_socket_options_are_filtered(monkeypatch: pytest.MonkeyPatch) -> None:
    rejected = (socket.IPPROTO_TCP, 987654, 1)

    class FakeSocket:
        def __init__(self, *args: Any) -> None:
            pass

        def __enter__(self) -> "FakeSocket":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def setsockopt(self, level: int, option: int, value: int) -> None:
            if (level, option, value) == rejected:
                raise OSError("unsupported")

    monkeypatch.setattr(provider_http.socket, "socket", FakeSocket)
    accepted = (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    assert provider_http._supported_socket_options([accepted, rejected]) == (accepted,)


def test_every_provider_client_uses_keepalive_transport() -> None:
    clients: List[httpx.AsyncClient] = [
        XAIGrokClient().client,
        OpenRouterClient("sk-or-test").client,
        OpenAICodexClient().client,
        LMStudioClient("http://127.0.0.1:1234").client,
        vllm_client.client,
        *(client.client for client in api_key_subscription_clients()),
    ]
    for client in clients:
        _assert_keepalive_pool(client)


def test_environment_proxies_keep_socket_options_and_no_proxy(clear_proxy_env: pytest.MonkeyPatch) -> None:
    clear_proxy_env.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    clear_proxy_env.setenv("NO_PROXY", "localhost,internal.example")

    client = build_provider_async_client(limits=_LIMITS)
    try:
        mounts = {pattern.pattern: transport for pattern, transport in client._mounts.items()}
        proxy_transport = mounts["https://"]
        assert proxy_transport is not None
        proxy_pool = _pool(proxy_transport)
        assert type(proxy_pool).__name__ == "AsyncHTTPProxy"
        assert tuple(proxy_pool._socket_options) == PROVIDER_KEEPALIVE_SOCKET_OPTIONS
        assert proxy_pool._max_connections == 50
        assert mounts["all://localhost"] is None
        assert mounts["all://*internal.example"] is None

        assert client._transport_for_url(httpx.URL("https://api.x.ai/v1")) is proxy_transport
        direct = client._transport_for_url(httpx.URL("https://internal.example/v1"))
        assert direct is client._transport
    finally:
        _run(client.aclose())


def test_trust_env_false_skips_environment_proxies(clear_proxy_env: pytest.MonkeyPatch) -> None:
    clear_proxy_env.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    client = build_provider_async_client(limits=_LIMITS, trust_env=False)
    try:
        assert client._mounts == {}
        _assert_keepalive_pool(client)
    finally:
        _run(client.aclose())


def _xai_client_with_handler(handler: Any) -> XAIGrokClient:
    client = XAIGrokClient()
    _run(client.client.aclose())
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=None)
    return client


def test_xai_completion_read_error_retries_then_raises_transient_request_error() -> None:
    attempts: List[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ReadError("connection reset", request=request)

    client = _xai_client_with_handler(handler)
    retry_events: List[Dict[str, Any]] = []

    async def record_retry(event: Dict[str, Any]) -> None:
        retry_events.append(event)

    async def tokens() -> Dict[str, Any]:
        return {"access_token": "access"}

    client.get_valid_tokens = tokens  # type: ignore[method-assign]

    async def run() -> None:
        try:
            await client.generate_completion(
                model="grok-4.3",
                messages=[{"role": "user", "content": "hi"}],
                retry_callback=record_retry,
            )
        finally:
            await client.client.aclose()

    with pytest.raises(XAIGrokRequestError) as caught:
        _run(run())

    assert len(attempts) == XAIGrokClient.MAX_RETRIES + 1
    assert len(retry_events) == XAIGrokClient.MAX_RETRIES
    assert all(event["reason"] == "connection_error" for event in retry_events)
    assert "[ReadError]" in retry_events[0]["error_summary"]
    assert is_transient_model_call_error(caught.value)


def test_xai_refresh_transport_error_becomes_transient_request_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("name resolution failed", request=request)

    client = _xai_client_with_handler(handler)

    async def run() -> None:
        try:
            await client.refresh_tokens({"access_token": "old", "refresh_token": "secret-refresh-token"})
        finally:
            await client.client.aclose()

    with pytest.raises(XAIGrokRequestError) as caught:
        _run(run())

    message = str(caught.value)
    assert "OAuth token refresh" in message
    assert "[ConnectError]" in message
    assert "secret-refresh-token" not in message
    assert is_transient_model_call_error(caught.value)
    assert isinstance(caught.value.__cause__, httpx.ConnectError)


@pytest.mark.parametrize(
    ("status", "expected"),
    [(503, XAIGrokRequestError), (429, XAIGrokRequestError), (400, XAIGrokAuthError)],
)
def test_xai_refresh_transient_status_is_transient_but_rejection_stays_auth(status: int, expected: type) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "upstream"})

    client = _xai_client_with_handler(handler)

    async def run() -> None:
        try:
            await client.refresh_tokens({"access_token": "old", "refresh_token": "secret-refresh-token"})
        finally:
            await client.client.aclose()

    with pytest.raises(XAIGrokError) as caught:
        _run(run())

    assert type(caught.value) is expected
    assert is_transient_model_call_error(caught.value) is (expected is XAIGrokRequestError)


def test_xai_model_listing_transport_error_becomes_transient_request_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("", request=request)

    client = _xai_client_with_handler(handler)

    async def tokens() -> Dict[str, Any]:
        return {"access_token": "access"}

    client.get_valid_tokens = tokens  # type: ignore[method-assign]

    async def run() -> None:
        try:
            await client.list_models()
        finally:
            await client.client.aclose()

    with pytest.raises(XAIGrokRequestError) as caught:
        _run(run())

    assert "model listing" in str(caught.value)
    assert is_transient_model_call_error(caught.value)
