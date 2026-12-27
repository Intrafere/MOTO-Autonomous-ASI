"""Shared Wolfram Alpha tool: availability, guidance, and the bounded tool loop.

The compiler writer runs the loop itself; every other role opts in per call
(``_moto_wolfram_use``) and the API router runs it below Supercharge and proof
expansion, so callers only ever see the final answer. Nothing here is shown to a
model unless Wolfram Alpha is enabled and its client is live.

Raw queries and results are visible to the calling model only; logs, events and
audit entries carry counts, lengths and hashes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from backend.shared.config import system_config

logger = logging.getLogger(__name__)

WOLFRAM_TOOL_NAME = "wolfram_alpha_query"
WOLFRAM_MAX_CALLS_PER_SUBMISSION = 20
WOLFRAM_TOOL_USED_EVENT = "wolfram_tool_used"
WOLFRAM_NO_RESULT_REPLY = (
    "Wolfram Alpha returned no result. This says nothing about whether the claim is true. "
    "Try once more as one shorter, simpler question, or continue without it."
)

# How a role uses the tool: ordinary research, or work that may write Lean 4 code.
WOLFRAM_USE_RESEARCH = "research"
WOLFRAM_USE_LEAN = "lean"
WOLFRAM_USES = frozenset({WOLFRAM_USE_RESEARCH, WOLFRAM_USE_LEAN})


class WolframFinalizationError(RuntimeError):
    """Raised when a tool-using model will not produce a final answer after the cap."""


class WolframContextFull(RuntimeError):
    """The next turn of the tool loop would not fit the role's input budget."""


def wolfram_conversation_text(messages: List[Dict[str, Any]], tools: Optional[List[Any]]) -> str:
    """Everything a tool turn sends, for token counting."""
    parts = [str(message.get("content") or "") for message in messages]
    parts.extend(json.dumps(message["tool_calls"], default=str) for message in messages if message.get("tool_calls"))
    if tools:
        parts.append(json.dumps(tools))
    return "\n".join(parts)


def wolfram_tool_available() -> bool:
    """Return True iff Wolfram Alpha is enabled AND its client is live.

    Every mention of the tool (schema and prompt text) is gated on this, so a
    model never hears of a tool the backend cannot service.
    """
    if not system_config.wolfram_alpha_enabled:
        return False
    try:
        from backend.shared.wolfram_alpha_client import get_wolfram_client

        return get_wolfram_client() is not None
    except Exception:
        return False


def wolfram_use_for_brainstorm() -> str:
    """Brainstorm submitters may submit Lean proofs only while Lean 4 is enabled."""
    return WOLFRAM_USE_LEAN if system_config.lean4_enabled else WOLFRAM_USE_RESEARCH


def build_wolfram_tool_schema(*, description: str, purpose_description: str) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": WOLFRAM_TOOL_NAME,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "One short natural-language question per call, e.g. 'Is pi "
                            "algebraic?', 'integral of x^2 from 0 to 1', 'sum of i^3 "
                            "from i=0 to n-1', 'is 1000003 prime'. Factoring an integer "
                            "returns the list of ALL its divisors."
                        ),
                    },
                    "purpose": {"type": "string", "description": purpose_description},
                },
                "required": ["query", "purpose"],
            },
        },
    }


WOLFRAM_ROLE_TOOL_SCHEMA: Dict[str, Any] = build_wolfram_tool_schema(
    description=(
        "Query Wolfram Alpha to check a calculation or an established computational "
        "fact before relying on it. Use for: numerical checks, symbolic computations, "
        "factorizations, closed forms, small-case and counterexample checks, constants. "
        "Do NOT use for open research questions or narrative prose. You may call this "
        f"tool up to {WOLFRAM_MAX_CALLS_PER_SUBMISSION} times per answer."
    ),
    purpose_description="Brief note on how the result will be used (for audit trail).",
)

_ROLE_GUIDANCE = f"""WOLFRAM ALPHA TOOL AVAILABLE:
You may call the `{WOLFRAM_TOOL_NAME}` tool to check a concrete calculation, identity, numeric value, factorization, closed form, or small case before relying on it. Do not use it for open research questions, literature claims, or prose. Budget: up to {WOLFRAM_MAX_CALLS_PER_SUBMISSION} calls for this answer. If you do not need a computational check, skip the tool. After any tool calls, give your final answer in exactly the response format required below."""

_LEAN_GUIDANCE = """WOLFRAM ALPHA AND LEAN 4 ARE DIFFERENT LANGUAGES - TRANSLATE BOTH WAYS:
- Query in ordinary mathematical language, never Lean syntax. For example, ask about `∑ i ∈ Finset.range n, i^2` as "sum of i^2 for i from 0 to n-1".
- Translate a result back into Lean 4 / Mathlib yourself, with the right types and coercions. Lean may mean something else than Wolfram: natural-number subtraction stops at 0, natural-number and integer division round, division by zero is 0, and Wolfram may assume real or complex variables or answer with a rounded decimal.
- A Wolfram result is not a proof and Lean cannot cite it. Use it to find or test a value, witness, closed form, factorization, or counterexample, then prove what you use in Lean. Never add it as an axiom or an unproved assumption."""


def wolfram_role_guidance(use: str) -> str:
    """Prompt text for an opted-in role; callers gate it on availability."""
    if use == WOLFRAM_USE_LEAN:
        return f"{_ROLE_GUIDANCE}\n\n{_LEAN_GUIDANCE}"
    return _ROLE_GUIDANCE


def with_wolfram_guidance(messages: List[Dict[str, Any]], use: str) -> List[Dict[str, Any]]:
    """Put the guidance before the role's own prompt, whose response format stays last."""
    guidance = wolfram_role_guidance(use)
    first = messages[0] if messages else None
    if not isinstance(first, dict) or not isinstance(first.get("content"), str):
        return [{"role": "user", "content": guidance}, *messages]
    return [{**first, "content": f"{guidance}\n\n---\n\n{first['content']}"}, *messages[1:]]


def explain_divisor_list(result: str) -> str:
    """Label an integer-factoring reply, which Wolfram's short answers give as all divisors.

    Models misread that list as a prime factorization or as "prime", so the reply
    states what it is and the factorization it implies. Any other text is unchanged.
    """
    text = str(result or "").strip()
    if not re.fullmatch(r"\d+(?:, \d+)*,? and \d+", text):
        return result
    divisors = [int(part) for part in re.findall(r"\d+", text)]
    number = divisors[-1]
    if divisors[0] != 1 or divisors != sorted(set(divisors)) or any(number % d for d in divisors):
        return result
    remaining, factors = number, []
    for divisor in divisors[1:]:
        # In ascending order, a divisor still dividing what remains is the next prime factor.
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
    if len(factors) == 1:
        meaning = f"{number} has no other divisor, so it is prime"
    else:
        meaning = f"{number} is not prime; its prime factorization is {' * '.join(map(str, factors))}"
    return f"{text}\n(This is the list of all divisors of {number}, not its prime factorization. From it: {meaning}.)"


def _hash_text_for_audit(value: str) -> str:
    text = value or ""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest() if text else ""


def redacted_wolfram_audit_entry(query: str, purpose: str, result: str) -> Dict[str, Any]:
    """Store non-sensitive Wolfram audit metadata while preserving call counts."""
    return {
        "query": "[redacted]",
        "purpose": "[redacted]" if purpose else "",
        "result": "[redacted]",
        "query_redacted": True,
        "purpose_redacted": True,
        "result_redacted": True,
        "query_length": len(query or ""),
        "purpose_length": len(purpose or ""),
        "result_length": len(result or ""),
        "query_sha256": _hash_text_for_audit(query),
        "purpose_sha256": _hash_text_for_audit(purpose),
        "result_sha256": _hash_text_for_audit(result),
    }


GenerateTurn = Callable[
    [List[Dict[str, Any]], Optional[List[Dict[str, Any]]]], Awaitable[Dict[str, Any]]
]
OnQuery = Callable[[str, str, str, int], Awaitable[None]]


async def run_wolfram_tool_loop(
    *,
    messages: List[Dict[str, Any]],
    generate: GenerateTurn,
    tool_schema: Dict[str, Any],
    client: Any,
    max_calls: int,
    answer_noun: str = "answer",
    final_noun: str = "final answer",
    on_query: Optional[OnQuery] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run one role answer with the Wolfram tool attached.

    ``client`` None means the tool is unavailable and gives one plain call.
    Returns the final provider response and the redacted audit entries. After
    ``max_calls`` queries the tool is withdrawn and the model is asked to finish.
    """
    messages = list(messages)
    calls: List[Dict[str, Any]] = []

    # Each tool round is one model turn; a few more cover malformed calls and the
    # finishing turn, so a model that only ever calls tools cannot run on.
    for _ in range(max_calls + 3):
        offered = [tool_schema] if client is not None and len(calls) < max_calls else None
        response = await generate(messages, offered)
        if not response.get("choices") or not response["choices"][0].get("message"):
            raise ValueError("LLM returned empty response")
        message = response["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return response, calls

        # The assistant turn goes back verbatim so tool replies pair by id.
        messages.append({
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": tool_calls,
        })
        for tool_call in tool_calls:
            reply = await _serve_tool_call(
                tool_call,
                client=client,
                calls=calls,
                max_calls=max_calls,
                on_query=on_query,
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.get("id", ""),
                "content": reply,
            })

        if client is not None and len(calls) >= max_calls:
            messages.append({
                "role": "user",
                "content": (
                    f"You have used all {max_calls} Wolfram Alpha calls for this "
                    f"{answer_noun}. Finalize your {final_noun} now using the information "
                    "you have gathered. Do not attempt further tool calls."
                ),
            })

    raise WolframFinalizationError(
        f"The model continued requesting tools and did not produce {final_noun} "
        "after the Wolfram Alpha call budget was exhausted."
    )


async def _serve_tool_call(
    tool_call: Dict[str, Any],
    *,
    client: Any,
    calls: List[Dict[str, Any]],
    max_calls: int,
    on_query: Optional[OnQuery],
) -> str:
    """Execute one tool call; every problem is an instructive reply, never an error."""
    function = tool_call.get("function") or {}
    name = function.get("name", "")
    if name != WOLFRAM_TOOL_NAME:
        return f"Tool '{name}' is not available; ignore."
    if client is None:
        return "Wolfram Alpha is not enabled; continue without external verification."
    if len(calls) >= max_calls:
        return (
            f"Wolfram Alpha call budget exhausted ({max_calls} calls used). "
            "Do not call this tool again; finalize your response."
        )
    arguments = function.get("arguments") or "{}"
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except Exception as exc:
        return f"Tool call arguments were not valid JSON ({exc}); re-issue the call with valid JSON."
    query = str(args.get("query", "") or "").strip()
    purpose = str(args.get("purpose", "") or "").strip()
    if not query:
        return "Tool call missing 'query'; re-issue with a concrete query."

    try:
        result = await client.query(query)
    except Exception as exc:
        logger.warning("Wolfram query raised: %s", type(exc).__name__)
        result = None
    result = result or WOLFRAM_NO_RESULT_REPLY
    calls.append(redacted_wolfram_audit_entry(query, purpose, result))
    logger.info(
        "Wolfram Alpha call %d/%d completed (query_len=%d, purpose_len=%d, result_len=%d)",
        len(calls), max_calls, len(query), len(purpose), len(result),
    )
    if on_query is not None:
        try:
            await on_query(query, purpose, result, len(calls))
        except Exception as exc:
            logger.debug("Wolfram activity broadcast failed (non-fatal): %s", exc)
    return explain_divisor_list(result)
