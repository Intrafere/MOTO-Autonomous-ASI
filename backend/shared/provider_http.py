"""Shared HTTP client construction for model-provider connections.

Provider calls deliberately have no read or total timeout: a reasoning model may
think silently for a long time, and MOTO never cuts a legitimately long call.
Without one, a connection whose peer silently vanished (sleep, NAT expiry,
dropped route) would wait forever. TCP keepalive closes that gap at the socket
level: the kernel probes an idle connection, a dead peer turns into a transport
error that each client's existing retry path already handles, and the periodic
probes keep NAT/firewall entries alive during silent reasoning. A live peer
answers the probes, so long calls are never cut.
"""

from __future__ import annotations

import socket
import sys
from typing import Any, Dict, List, Optional, Tuple

import httpx
from httpx._utils import get_environment_proxies

SocketOption = Tuple[int, int, int]

KEEPALIVE_IDLE_SECONDS = 60
KEEPALIVE_INTERVAL_SECONDS = 15
KEEPALIVE_PROBE_COUNT = 4


def _candidate_keepalive_options() -> List[SocketOption]:
    options: List[SocketOption] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    idle_option = "TCP_KEEPALIVE" if sys.platform == "darwin" else "TCP_KEEPIDLE"
    for name, value in (
        (idle_option, KEEPALIVE_IDLE_SECONDS),
        ("TCP_KEEPINTVL", KEEPALIVE_INTERVAL_SECONDS),
        ("TCP_KEEPCNT", KEEPALIVE_PROBE_COUNT),
    ):
        option = getattr(socket, name, None)
        if option is not None:
            options.append((socket.IPPROTO_TCP, option, value))
    return options


def _supported_socket_options(candidates: List[SocketOption]) -> Tuple[SocketOption, ...]:
    """Keep only the options this platform's sockets accept."""
    supported: List[SocketOption] = []
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return ()
    with probe:
        for level, option, value in candidates:
            try:
                probe.setsockopt(level, option, value)
            except OSError:
                continue
            supported.append((level, option, value))
    return tuple(supported)


PROVIDER_KEEPALIVE_SOCKET_OPTIONS: Tuple[SocketOption, ...] = _supported_socket_options(
    _candidate_keepalive_options()
)


def _environment_proxy_mounts(
    transport_kwargs: Dict[str, Any],
) -> Dict[str, Optional[httpx.AsyncHTTPTransport]]:
    """Rebuild httpx's environment proxy routing with the same transport settings.

    httpx ignores environment proxies once a custom transport is passed, so the
    mounts it would have created are recreated here; NO_PROXY hosts map to None
    (direct connection through the default transport).
    """
    return {
        pattern: None
        if proxy_url is None
        else httpx.AsyncHTTPTransport(proxy=httpx.Proxy(url=proxy_url), **transport_kwargs)
        for pattern, proxy_url in get_environment_proxies().items()
    }


def build_provider_async_client(
    *,
    limits: httpx.Limits,
    trust_env: bool = True,
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Return an untimed ``httpx.AsyncClient`` whose connections use TCP keepalive."""
    transport_kwargs: Dict[str, Any] = {
        "socket_options": PROVIDER_KEEPALIVE_SOCKET_OPTIONS,
        "limits": limits,
        "trust_env": trust_env,
    }
    mounts = _environment_proxy_mounts(transport_kwargs) if trust_env else {}
    return httpx.AsyncClient(
        timeout=None,
        transport=httpx.AsyncHTTPTransport(**transport_kwargs),
        mounts=mounts,
        trust_env=trust_env,
        **kwargs,
    )
