"""Tell a user's own HTTP request apart from MOTO's automatic in-process actions.

The HTTP middleware marks each request while its handler runs. Start/Stop/Clear
routes are also called directly by automatic paths (auto-resume, the Director,
Save & Restart at boot, the runtime limit's Stop); those calls carry no active
mark. Tasks spawned during a request copy the mark, so it is a shared object
switched off when the request ends: a background task that later reuses a route
is never mistaken for the user.
"""
from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Optional


class _UserRequestMark:
    __slots__ = ("active", "after_success")

    def __init__(self) -> None:
        self.active = True
        # Actions to run once the route has finished and answered with success.
        self.after_success: list[str] = []


_USER_REQUEST: ContextVar[Optional[_UserRequestMark]] = ContextVar(
    "moto_user_request", default=None
)


def begin_user_request() -> tuple[_UserRequestMark, Token]:
    mark = _UserRequestMark()
    return mark, _USER_REQUEST.set(mark)


def end_user_request(handle: tuple[_UserRequestMark, Token]) -> None:
    mark, token = handle
    mark.active = False
    try:
        _USER_REQUEST.reset(token)
    except ValueError:
        # Reset from another context (streamed responses); the mark is already off.
        pass


def current_user_request() -> Optional[_UserRequestMark]:
    """The active request mark, or None outside a user's HTTP request."""
    mark = _USER_REQUEST.get()
    return mark if mark is not None and mark.active else None


def in_user_request() -> bool:
    """True while a user's HTTP request (browser, ``moto`` CLI, script) is being handled."""
    mark = _USER_REQUEST.get()
    return bool(mark is not None and mark.active)
