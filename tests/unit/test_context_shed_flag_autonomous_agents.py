"""Autonomous agents tell the router whether a context rejection can still shed.

While older feedback entries remain, a provider context rejection is handed back
so the agent drops one entry and retries; only the final (newest-only)
projection lets the router use the role's local fallback.
"""

import json

import pytest

from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator  # noqa: F401
from backend.autonomous.agents.final_answer.answer_format_selector import (
    AnswerFormatSelector,
)
from backend.autonomous.agents.topic_selector import TopicSelectorAgent
from backend.autonomous.memory.autonomous_rejection_logs import (
    autonomous_rejection_logs,
)
from backend.shared.api_client_manager import api_client_manager
from backend.shared.models import CertaintyAssessment
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRouteIdentity,
)


def _context_error() -> ProviderContextLengthError:
    return ProviderContextLengthError(
        "provider context limit",
        route=ProviderRouteIdentity(provider="test", model="model"),
    )


def _install_completion(monkeypatch, payload: dict, rejections_before_success: int):
    calls = []

    async def fake_generate_completion(**kwargs):
        calls.append(kwargs)
        if len(calls) <= rejections_before_success:
            raise _context_error()
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    async def fake_prewarm(**_kwargs):
        return None

    monkeypatch.setattr(
        api_client_manager, "generate_completion", fake_generate_completion
    )
    monkeypatch.setattr(
        api_client_manager, "prewarm_assistant_memory_context", fake_prewarm
    )
    return calls


def _topic_rejections(count: int):
    return [
        {
            "timestamp": f"t{i}",
            "action": "new_topic",
            "proposed_topic": f"proposal-{i}",
            "reasoning": f"reason-{i}",
        }
        for i in range(count)
    ]


_TOPIC_PAYLOAD = {
    "action": "new_topic",
    "topic_prompt": "Direct route",
    "reasoning": "Attacks the whole question.",
}


@pytest.mark.asyncio
async def test_topic_selector_flags_shed_pending_until_newest_only(monkeypatch):
    rejections = _topic_rejections(3)

    async def fake_rejections():
        return list(rejections)

    monkeypatch.setattr(
        autonomous_rejection_logs, "get_topic_selection_rejections", fake_rejections
    )
    calls = _install_completion(monkeypatch, _TOPIC_PAYLOAD, 2)

    result = await TopicSelectorAgent("model", 8192, 1024).select_topic(
        "Exact objective", [], [], "Candidate"
    )

    assert result is not None
    assert [c["_moto_context_shed_pending"] for c in calls] == [True, True, False]


@pytest.mark.asyncio
async def test_topic_selector_last_projection_is_not_shed_pending(monkeypatch):
    rejections = _topic_rejections(1)

    async def fake_rejections():
        return list(rejections)

    monkeypatch.setattr(
        autonomous_rejection_logs, "get_topic_selection_rejections", fake_rejections
    )
    calls = _install_completion(monkeypatch, _TOPIC_PAYLOAD, 1)

    with pytest.raises(ProviderContextLengthError):
        await TopicSelectorAgent("model", 8192, 1024).select_topic(
            "Exact objective", [], [], "Candidate"
        )

    assert [c["_moto_context_shed_pending"] for c in calls] == [False]


@pytest.mark.asyncio
async def test_answer_format_selector_flags_shed_pending(monkeypatch):
    calls = _install_completion(
        monkeypatch,
        {"answer_format": "short_form", "reasoning": "One narrative fits."},
        1,
    )
    rejections = (
        {"summary": "oldest-feedback", "submission_preview": "old"},
        {"summary": "newest-feedback", "submission_preview": "new"},
    )

    result = await AnswerFormatSelector(
        "submitter", "validator", 8192, 1024
    )._generate_selection(
        "Exact objective",
        CertaintyAssessment(
            certainty_level="partial_answer",
            known_certainties_summary="Some support",
            reasoning="Evidence is incomplete",
        ),
        [{"paper_id": "p1", "title": "Paper"}],
        rejections,
    )

    assert result is not None
    assert [c["_moto_context_shed_pending"] for c in calls] == [True, False]
