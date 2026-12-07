"""Private reasoning never becomes reusable answer text for later prompts.

Covers open-weight reasoning formats (including a lone closer whose opener the
chat template already sent), text taken from provider reasoning fields, the
Responses-wire reasoning items, and pydantic errors in reviewer retry prompts.
"""

import pytest
from pydantic import BaseModel, ValidationError

from backend.shared.json_parser import (
    RETRY_CONTEXT_EMPTY_PLACEHOLDER,
    parse_json,
    sanitize_model_output_for_retry_context,
)
from backend.shared.response_extraction import ReasoningFieldText, extract_message_text
from backend.shared.solution_path.reviewer import _retry_safe_error
from backend.shared.subscription_providers.api_key_client import SubscriptionApiKeyClient

ANSWER = '{"submission": "FINAL"}'
DRAFT = 'SECRET plan, draft {"submission": "DRAFT"}'

REASONING_FORMATS = {
    "lone_think_close": f"{DRAFT}\n</think>\n{ANSWER}",
    "lone_close_with_stray_quote": f'SECRET "unbalanced {DRAFT}\n</think>\n{ANSWER}',
    "think_pair": f"<think>{DRAFT}</think>{ANSWER}",
    "think_with_attribute": f'<think mode="deep">{DRAFT}</think>{ANSWER}',
    "thinking": f"<thinking>{DRAFT}</thinking>\n{ANSWER}",
    "reasoning": f"<reasoning>{DRAFT}</reasoning>\n{ANSWER}",
    "seed_think": f"<seed:think>{DRAFT}</seed:think>{ANSWER}",
    "kimi": f"◁think▷{DRAFT}◁/think▷{ANSWER}",
    "mistral": f"[THINK]{DRAFT}[/THINK]{ANSWER}",
    "mistral_lone_close": f"{DRAFT}[/THINK]\n{ANSWER}",
}


@pytest.mark.parametrize("raw", REASONING_FORMATS.values(), ids=REASONING_FORMATS.keys())
def test_retry_context_drops_reasoning(raw):
    cleaned = sanitize_model_output_for_retry_context(raw)
    assert "SECRET" not in cleaned
    assert parse_json(cleaned) == {"submission": "FINAL"}


@pytest.mark.parametrize("raw", REASONING_FORMATS.values(), ids=REASONING_FORMATS.keys())
def test_parser_never_takes_draft_from_reasoning(raw):
    assert parse_json(raw) == {"submission": "FINAL"}


@pytest.mark.parametrize(
    "raw",
    [
        '{"submission": "the tag </think> is literal"}',
        '{"submission": "x </think>\\n{y}"}',
        '{"submission": "use [THINK] blocks"}',
        '{"submission": "ok"} </think>',
    ],
)
def test_visible_answer_with_literal_tags_is_kept(raw):
    assert sanitize_model_output_for_retry_context(raw) == raw


def test_reasoning_ending_in_lone_close_with_no_answer_is_placeholder():
    assert (
        sanitize_model_output_for_retry_context("SECRET thinking only\n</think>")
        == RETRY_CONTEXT_EMPTY_PLACEHOLDER
    )


def test_plain_text_answer_after_lone_close_keeps_only_answer():
    assert (
        sanitize_model_output_for_retry_context("SECRET reasoning</think>\nThe answer is 4.")
        == "The answer is 4."
    )


def test_reasoning_field_text_parses_but_is_never_replayed():
    reasoning_only = extract_message_text({"content": "", "reasoning": "SECRET step by step"})
    assert isinstance(reasoning_only, ReasoningFieldText)
    assert sanitize_model_output_for_retry_context(reasoning_only) == RETRY_CONTEXT_EMPTY_PLACEHOLDER

    answer_in_field = extract_message_text({"content": "", "reasoning_content": ANSWER})
    assert parse_json(answer_in_field) == {"submission": "FINAL"}
    assert sanitize_model_output_for_retry_context(answer_in_field) == RETRY_CONTEXT_EMPTY_PLACEHOLDER


def test_content_text_is_not_marked_as_reasoning():
    text = extract_message_text({"content": ANSWER, "reasoning": "SECRET"})
    assert type(text) is str
    assert text == ANSWER


def test_responses_wire_skips_reasoning_items():
    body = {
        "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "SECRET"}],
             "summary": [{"type": "summary_text", "text": "SECRET summary"}]},
            {"type": "message", "content": [{"type": "output_text", "text": ANSWER}]},
        ]
    }
    assert SubscriptionApiKeyClient._extract_responses_text(body) == ANSWER


def test_reviewer_retry_error_omits_model_field_values():
    class Decision(BaseModel):
        decision: int

    with pytest.raises(ValidationError) as excinfo:
        Decision.model_validate({"decision": "SECRET reasoning value"})
    message = _retry_safe_error(excinfo.value)
    assert "SECRET" not in message
    assert "decision" in message
