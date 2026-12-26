"""xAI reset times may arrive as fractional seconds."""
import httpx
import pytest

from backend.shared.xai_grok_client import XAIGrokClient


@pytest.mark.parametrize("value, parsed", [("30", 30), ("30.5", 30), (12.7, 12), ("x", None), ("", None), (0, None)])
def test_positive_int_accepts_fractional_values(value, parsed):
    assert XAIGrokClient._positive_int(value) == parsed
    assert XAIGrokClient._positive_int(None, "", value) == parsed


def test_fractional_retry_after_is_a_throttle_window():
    response = httpx.Response(429, headers={"retry-after": "30.5"})
    _reset_at, wait_seconds = XAIGrokClient._header_reset_metadata(response)
    assert wait_seconds == 30
