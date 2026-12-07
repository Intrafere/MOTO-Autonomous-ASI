"""Compiler routes read the coordinator's prompt before the compiler has ever started."""
import asyncio
from unittest import mock

from backend.api.routes import compiler as compiler_route
from backend.compiler.core.compiler_coordinator import CompilerCoordinator


def test_fresh_coordinator_has_an_empty_user_prompt() -> None:
    assert CompilerCoordinator().user_prompt == ""


def test_critiques_route_works_before_the_compiler_starts() -> None:
    with mock.patch.object(compiler_route, "compiler_coordinator", CompilerCoordinator()), mock.patch(
        "backend.shared.critique_memory.get_critiques",
        mock.AsyncMock(return_value=[]),
    ):
        response = asyncio.run(compiler_route.get_compiler_critiques())

    assert response == {
        "success": True,
        "paper_title": "Compiler Paper",
        "critiques": [],
        "count": 0,
    }
